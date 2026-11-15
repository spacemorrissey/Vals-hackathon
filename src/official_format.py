"""Convert transcripts recorded with our old guessed harness (tools run/submit) into the
official harness format (tools cpp_executor/submission, JSON tool outputs).

Assistant turns keep their text and code exactly; only tool names, argument names and
tool-result text change. Thinking parts are dropped (we train with thinking off).
Turns whose tool calls only hit infrastructure/validation errors are removed.
"""

from __future__ import annotations

import json
import re

from cp_env import (
    MAX_SUBMISSIONS,
    RUN_TIMEOUT,
    compile_error_text,
    executor_output,
    submission_ce_output,
    submission_output,
)

NAME_MAP = {"run": "cpp_executor", "submit": "submission"}
ARG_MAP = {"code": "cpp_code", "input": "stdin"}

_STATUS = re.compile(r"^Status: (.*?)\nTime: .*?\nStdout:\n(.*?)(?:\nStderr:\n(.*))?$", re.S)
_SAMPLE = re.compile(r"^Sample (\d+): (\w+)", re.M)
_LEFT = re.compile(r"Submissions left: (-?\d+)")


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return c or ""


def _is_error(content: str) -> bool:
    return content.startswith('{"error":')


def _guess_exit_code(stderr: str) -> int:
    # The official sandbox re-raises the child's signal, so crashes show as negative codes.
    if "terminate called" in stderr or "Assertion" in stderr or "abort" in stderr.lower():
        return -6
    if not stderr.strip():
        return -11
    return 1


def convert_run_result(content: str) -> str:
    if content.startswith("Compilation error:\n"):
        return compile_error_text(content[len("Compilation error:\n"):])
    m = _STATUS.match(content)
    if not m:
        return content
    status, out, err = m.group(1), m.group(2), m.group(3) or ""
    if out and not out.endswith("\n"):
        out += "\n"  # our old output was stripped; real programs almost always end with a newline
    if status.startswith("Time limit"):
        return f"Execution timed out after {int(RUN_TIMEOUT)} seconds"
    if status.startswith("Runtime error"):
        return executor_output(_guess_exit_code(err), out, err)
    return executor_output(0, out, err)


def convert_submit_result(content: str) -> str:
    left_m = _LEFT.search(content)
    left = int(left_m.group(1)) if left_m else MAX_SUBMISSIONS - 1
    if content.startswith("Compilation error"):
        detail = content.split("\n", 1)[1] if "\n" in content else ""
        detail = _LEFT.sub("", detail).rstrip()
        return submission_ce_output(detail, left)
    samples = {}
    for idx, v in _SAMPLE.findall(content):
        samples[idx] = {"AC": "passed", "TLE": "time limit exceeded",
                        "RE": "runtime error (exit code -6): ", "WA": "wrong answer, got:\n"}.get(v, v)
    return submission_output(samples, left)


def _convert_call(tc: dict) -> dict:
    tc = json.loads(json.dumps(tc))
    fn = tc.get("function", tc)
    fn["name"] = NAME_MAP.get(fn.get("name"), fn.get("name"))
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        args = {}
    fn["arguments"] = json.dumps({ARG_MAP.get(k, k): v for k, v in args.items()})
    return tc


def convert_messages(msgs: list[dict]) -> list[dict]:
    # 1) drop assistant turns whose every tool result is an infra/validation error
    keep = [True] * len(msgs)
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1
            results = msgs[i + 1: j]
            if results and all(_is_error(_text(r)) for r in results):
                for k in range(i, j):
                    keep[k] = False
            i = j
        else:
            i += 1
    out = []
    for m, k in zip(msgs, keep):
        if not k:
            continue
        role = m.get("role")
        if role == "assistant":
            nm = {"role": "assistant", "content": _text(m)}
            if m.get("tool_calls"):
                nm["tool_calls"] = [_convert_call(tc) for tc in m["tool_calls"]]
            out.append(nm)
        elif role == "tool":
            name = m.get("name")
            content = _text(m)
            if name == "run":
                content = convert_run_result(content)
            elif name == "submit":
                content = convert_submit_result(content)
            out.append({"role": "tool", "content": content, "tool_call_id": m.get("tool_call_id", ""),
                        "name": NAME_MAP.get(name, name)})
        else:
            out.append(dict(m))
    return out


def has_leftover_errors(msgs: list[dict]) -> bool:
    return any(m.get("role") == "tool" and _is_error(_text(m)) for m in msgs)
