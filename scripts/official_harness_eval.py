r"""Run checkpoints through the OFFICIAL harness agent loop (model_library Agent + the real run.py hooks,
Tinker's OpenAI-compatible endpoint), with code execution sent to scripts/judge_server.py.

Runs in .venv-ml (model_library installed); start the judge server in .venv first:
    .venv\Scripts\python scripts\judge_server.py --data data\val40.jsonl data\val40b.jsonl
    .venv-ml\Scripts\python scripts\official_harness_eval.py --checkpoint tinker://... --data data\val40.jsonl --n 10 --name x

Writes runs/oh_<name>.jsonl (one line per task) and runs/oh_<name>/<task>.json (full AgentResult).
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
# src/ of a clone of github.com/vals-ai/hackathon-post-training-agent (default: next to this repo)
HARNESS = Path(os.environ.get("VALS_HARNESS_SRC", ROOT.parent / "hackathon-post-training-agent" / "src"))
sys.path.insert(0, str(HARNESS))
sys.modules.setdefault("pwd", types.ModuleType("pwd"))  # tools.py imports pwd (Linux only); unused here

from model_library.agent import Agent, AgentConfig, AgentHooks, ToolOutput, TurnLimit  # noqa: E402
from model_library.base.input import TextInput  # noqa: E402

from post_training_agent import run as official  # noqa: E402
from post_training_agent.tools import CppExecutor, Submission  # noqa: E402
from post_training_agent.utils import INSTRUCTIONS_PROMPT  # noqa: E402

_orig_build_log_dir = Agent._build_log_dir
Agent._build_log_dir = staticmethod(  # Windows: no ':' in paths (model name is a tinker:// URL)
    lambda base, name, model_name: _orig_build_log_dir(base, name, model_name.replace(":", "_")))

JUDGE = "http://127.0.0.1:8765"
http = httpx.AsyncClient(timeout=900)


class RemoteExecutor(CppExecutor):
    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        r = (await http.post(f"{JUDGE}/exec", json={"cpp_code": args.get("cpp_code", ""), "stdin": args.get("stdin", "")})).raise_for_status()
        return ToolOutput(output=r.json()["text"])


class RemoteSubmission(Submission):
    def __init__(self, task_id: str):
        super().__init__(problem_path=".")
        self.task_id = task_id
        self.last_code: str | None = None

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        if self.submission_count >= self.max_submissions:
            error = f"Submission limit of {self.max_submissions} reached; your last accepted submission stands."
            return ToolOutput(output=error, error=error, done=True)
        remaining = self.max_submissions - self.submission_count - 1
        r = (await http.post(f"{JUDGE}/submit", json={"task_id": self.task_id, "cpp_code": args.get("cpp_code", ""),
                                                      "remaining": remaining})).raise_for_status().json()
        if r.get("counted"):
            self.submission_count += 1
        if r.get("saved"):
            self.last_code = r["code"]
            state["has_submissions"] = True
            state["samples_passed"] = r["samples_passed"]
        return ToolOutput(output=r["text"], done=bool(r.get("counted")) and remaining == 0)


async def one(task: dict, args, sem: asyncio.Semaphore, out_dir: Path) -> dict:
    async with sem:
        t0 = time.time()
        ns = argparse.Namespace(checkpoint=args.checkpoint, model=None, reasoning_effort="none",
                                temperature=args.temperature, top_p=args.top_p,
                                max_output_tokens=args.max_output_tokens)
        llm = official.build_llm(ns)
        sub = RemoteSubmission(task["id"])
        agent = Agent(
            llm=llm, tools=[RemoteExecutor(), sub], name="post_training", log_dir=out_dir / "logs",
            config=AgentConfig(turn_limit=TurnLimit(max_turns=args.max_turns), time_limit=None),
            hooks=AgentHooks(should_stop=official._post_training_should_stop,
                             determine_answer=official._post_training_determine_answer,
                             before_query=official.QueryErrorRecovery(args.max_output_tokens)),
        )
        err = None
        try:
            result = await agent.run([TextInput(text=INSTRUCTIONS_PROMPT.format(question=task["statement"]))],
                                     question_id=task["id"].replace("/", "_"))
            (out_dir / f"{task['id'].replace('/', '_')}.json").write_text(result.model_dump_json(indent=1),
                                                                          encoding="utf-8")
            stop = result.stop_reason.value
            final_error = result.final_error.type if result.final_error else None
            n_turns = len(result.turns)
            n_err = sum(1 for t in result.turns if type(t).__name__ == "ErrorTurn")
            err_types: dict[str, int] = {}
            for t in result.turns:
                if type(t).__name__ == "ErrorTurn":
                    k = str(getattr(t, "error", ""))[:120]
                    err_types[k] = err_types.get(k, 0) + 1
        except Exception as e:  # noqa: BLE001
            stop, final_error, n_turns, n_err, err_types, err = "crash", type(e).__name__, -1, -1, {}, str(e)[:500]
        g = (await http.post(f"{JUDGE}/grade", json={"task_id": task["id"], "code": sub.last_code})).raise_for_status().json()
        row = {"id": task["id"], "score": g["score"], "tests": g["tests"], "stop": stop, "final_error": final_error,
               "turns": n_turns, "error_turns": n_err, "error_kinds": err_types, "submissions": sub.submission_count,
               "secs": round(time.time() - t0), "crash": err}
        print(json.dumps(row), flush=True)
        return row


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "val40.jsonl"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="default: unset (endpoint default)")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    tasks = [json.loads(line) for line in open(args.data, encoding="utf-8")][args.skip: args.skip + args.n]
    out_dir = ROOT / "runs" / f"oh_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    rows = await asyncio.gather(*(one(t, args, sem, out_dir) for t in tasks))
    with open(ROOT / "runs" / f"oh_{args.name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    solved = sum(r["score"] for r in rows)
    print(f"SUMMARY {args.name}: solved {solved:.0f}/{len(rows)}, mean tests {sum(r['tests'] for r in rows)/len(rows):.3f}, "
          f"error turns {sum(max(r['error_turns'],0) for r in rows)}, stops {[r['stop'] for r in rows]}")


if __name__ == "__main__":
    asyncio.run(main())
