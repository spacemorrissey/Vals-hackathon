r"""Local HTTP judge for scripts/official_harness_eval.py (which runs in .venv-ml and cannot import Modal).

    .venv\Scripts\python scripts\judge_server.py --data data\val40.jsonl data\val40b.jsonl --port 8765

POST /exec   {"cpp_code", "stdin"}             -> {"text"}   (cpp_executor output, same format as cp_env)
POST /submit {"task_id", "cpp_code", "remaining"} -> {"text", "saved", "code", "samples_passed"}
POST /grade  {"task_id", "code"}                -> {"score", "small", "large", "tests"}
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cp_env import (  # noqa: E402
    RUN_TIMEOUT, compile_error_text, executor_output, extract_code, grade, sample_verdict,
    submission_ce_output, submission_output,
)
from cpp_judge import JudgePool  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data" / "val40.jsonl")])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sandboxes", type=int, default=12)
    args = ap.parse_args()
    tasks = {}
    for path in args.data:
        for line in open(path, encoding="utf-8"):
            t = json.loads(line)
            tasks[t["id"]] = t
    state: dict = {}

    async def startup(app):
        state["pool"] = await JudgePool.create(n=args.sandboxes)
        print(f"judge ready: {len(tasks)} tasks, {args.sandboxes} sandboxes", flush=True)

    async def cleanup(app):
        await state["pool"].close()

    async def exec_(req):
        body = await req.json()
        code = extract_code(str(body.get("cpp_code", "")))
        if not code.strip():
            return web.json_response({"text": "No C++ code found in the input"})
        r = await state["pool"].get().run(code, str(body.get("stdin", "")), RUN_TIMEOUT)
        if r.verdict == "CE":
            return web.json_response({"text": compile_error_text(r.detail)})
        t = (r.per_test or [{}])[0]
        if t.get("v") == "TLE":
            return web.json_response({"text": f"Execution timed out after {int(RUN_TIMEOUT)} seconds"})
        rc = t.get("rc", 0) if t.get("v") == "RE" else 0
        return web.json_response({"text": executor_output(rc, t.get("out", ""), t.get("err", ""))})

    async def submit(req):
        body = await req.json()
        task = tasks[body["task_id"]]
        left = int(body["remaining"])
        code = extract_code(str(body.get("cpp_code", "")))
        if not code.strip():
            return web.json_response({"text": "No C++ code found in the input", "saved": False})
        r = await state["pool"].get().judge(code, task["samples"], float(task.get("time_limit", 2.0)))
        if r.verdict == "CE":
            return web.json_response({"text": submission_ce_output(r.detail, left), "saved": False, "counted": True})
        samples = {str(i): sample_verdict(t) for i, t in enumerate(r.per_test or [], 1)}
        return web.json_response({"text": submission_output(samples, left), "saved": True, "counted": True,
                                  "code": code, "samples_passed": sum(v == "passed" for v in samples.values())})

    async def grade_(req):
        body = await req.json()
        s, sf, lf, tf = await grade(tasks[body["task_id"]], state["pool"], body.get("code"))
        return web.json_response({"score": s, "small": sf, "large": lf, "tests": tf})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.add_routes([web.post("/exec", exec_), web.post("/submit", submit), web.post("/grade", grade_)])
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
