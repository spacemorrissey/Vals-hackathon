r"""Convert transcripts recorded with the official-format env (cpp_executor/submission, JSON tool outputs)
back to the old guessed-harness format (run/submit, text outputs) that sft-v1 was trained on.

Why: sft-v4a (sft-v1's own base-model successes, converted to the official format) scored 11/40 vs
sft-v1 18/40 under the official loop, so new data goes through sft-v1's original pipeline (commit bcda478).

    .venv\Scripts\python scripts\to_old_format.py runs\transcripts_collect5-base runs\transcripts_collect5-base-old
"""

import glob
import json
import re
import sys
from pathlib import Path

NAME = {"cpp_executor": "run", "submission": "submit"}
ARG = {"cpp_code": "code", "stdin": "input"}
VERDICT = [("passed", "AC"), ("time limit exceeded", "TLE"), ("runtime error", "RE"), ("wrong answer", "WA")]
_TIMEOUT = re.compile(r"^Execution timed out after")
_SUB_CE = re.compile(r"^Compilation failed:\n(.*)\nNot saved; your previous submission stands\. Submissions remaining: (-?\d+)$", re.S)


def tool_text(name: str, content: str, tl: float) -> str:
    if name == "cpp_executor":
        if content.startswith("Compilation failed:\n"):
            return "Compilation error:\n" + content[len("Compilation failed:\n"):]
        if _TIMEOUT.match(content):
            return f"Status: Time limit exceeded ({tl}s)\nTime: {tl}s\nStdout:\n"
        try:
            j = json.loads(content)
        except json.JSONDecodeError:
            return content
        status = "OK" if j.get("exit_code", 0) == 0 else "Runtime error (nonzero exit)"
        msg = f"Status: {status}\nTime: ?s\nStdout:\n{j.get('stdout', '')}"
        if j.get("stderr"):
            msg += f"\nStderr:\n{j['stderr']}"
        return msg
    if name == "submission":
        m = _SUB_CE.match(content)
        if m:
            return f"Compilation error (this submission will not be graded):\n{m.group(1)}\nSubmissions left: {m.group(2)}"
        try:
            j = json.loads(content)
        except json.JSONDecodeError:
            return content
        verdicts = []
        for v in j.get("samples", {}).values():
            verdicts.append(next((old for new, old in VERDICT if v.startswith(new)), "WA"))
        lines = [f"Sample {i}: {v} (?s)" for i, v in enumerate(verdicts, 1)]
        passed = sum(v == "AC" for v in verdicts)
        return (f"Passed {passed}/{len(verdicts)} sample tests.\n" + "\n".join(lines)
                + f"\nSubmissions left: {j.get('submissions_remaining', '?')}")
    return content


def convert(msgs: list[dict], tl: float) -> list[dict]:
    out = []
    for m in msgs:
        m = json.loads(json.dumps(m))
        if m.get("role") == "assistant":
            if isinstance(m.get("content"), list):  # we train with thinking off
                m["content"] = [p for p in m["content"] if p.get("type") != "thinking"]
            for tc in m.get("tool_calls") or []:
                f = tc["function"]
                f["name"] = NAME.get(f["name"], f["name"])
                try:
                    a = json.loads(f["arguments"])
                    f["arguments"] = json.dumps({ARG.get(k, k): v for k, v in a.items()})
                except (json.JSONDecodeError, AttributeError):
                    pass
        elif m.get("role") == "tool":
            m["content"] = tool_text(m.get("name", ""), m.get("content") or "", tl)
            m["name"] = NAME.get(m.get("name"), m.get("name"))
        out.append(m)
    return out


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    tl = {}
    for line in open(Path(__file__).resolve().parents[1] / "data" / "train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        tl[r["id"]] = float(r.get("time_limit", 2.0))
    dst.mkdir(parents=True, exist_ok=True)
    n = ok = 0
    for f in glob.glob(str(src / "*.json")):
        t = json.load(open(f, encoding="utf-8"))
        n += 1
        if t.get("score") != 1.0 or "raw_messages" not in t:
            continue
        t["raw_messages"] = convert(t["raw_messages"], tl.get(t["id"], 2.0))
        t.pop("messages", None)
        json.dump(t, open(dst / Path(f).name, "w", encoding="utf-8"))
        ok += 1
    print(f"converted {ok} successful transcripts of {n} -> {dst}")


if __name__ == "__main__":
    main()
