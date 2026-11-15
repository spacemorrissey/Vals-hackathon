"""Turn an episode's message history into readable Markdown (and plain JSON)."""

from __future__ import annotations

import json
from typing import Any


def _part_text(p: Any) -> tuple[str, str]:
    """Return (kind, text) for one content part."""
    if isinstance(p, dict):
        if p.get("type") == "thinking":
            return "thinking", p.get("thinking", "")
        return p.get("type", "text"), p.get("text", "") or ""
    return "text", str(p)


def _tool_calls(m: dict) -> list[dict]:
    out = []
    for tc in m.get("tool_calls") or []:
        d = tc.model_dump(mode="json") if hasattr(tc, "model_dump") else dict(tc)
        fn = d.get("function", d)
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        out.append({"name": fn.get("name"), "arguments": args})
    for tc in m.get("unparsed_tool_calls") or []:
        d = tc.model_dump(mode="json") if hasattr(tc, "model_dump") else dict(tc)
        out.append({"name": "<MALFORMED>", "raw": d.get("raw_text"), "error": d.get("error")})
    return out


def raw_messages(history: list[dict]) -> list[dict]:
    """Lossless JSON form of renderer messages (ToolCall objects dumped), for SFT."""
    out = []
    for m in history:
        d = {}
        for k, v in m.items():
            if k in ("tool_calls", "unparsed_tool_calls"):
                d[k] = [tc.model_dump(mode="json") if hasattr(tc, "model_dump") else tc for tc in v]
            else:
                d[k] = v
        out.append(d)
    return out


def to_jsonable(history: list[dict]) -> list[dict]:
    rows = []
    for m in history:
        c = m.get("content")
        parts = [_part_text(p) for p in c] if isinstance(c, list) else [("text", c or "")]
        rows.append({"role": m.get("role"), "parts": [{"kind": k, "text": t} for k, t in parts],
                     "tool_calls": _tool_calls(m)})
    return rows


def to_markdown(header: dict, history: list[dict], statement: str) -> str:
    lines = [f"# {header['id']} (rating {header.get('rating')})", ""]
    lines += [f"- **score:** {100 * header['score']:.0f}/100 (small {header['small']:.0%}, large {header['large']:.0%})",
              f"- **turns:** {header['turns']} | **runs:** {header['runs']} | **submissions:** {header['submissions']}",
              f"- **stop reason:** {header['stop']}", ""]
    lines += ["<details><summary>Problem statement</summary>", "", "```", statement, "```", "", "</details>", ""]
    turn = 0
    for m in to_jsonable(history):
        role = m["role"]
        if role == "assistant":
            turn += 1
            lines.append(f"## Turn {turn}: model")
        elif role == "tool":
            lines.append("### Tool result")
        else:
            lines.append(f"## {role}")
        for p in m["parts"]:
            if not p["text"].strip():
                continue
            if p["kind"] == "thinking":
                words = len(p["text"].split())
                lines += [f"<details><summary>Thinking ({words} words)</summary>", "", p["text"], "", "</details>"]
            elif role == "tool":
                lines += ["```", p["text"], "```"]
            else:
                lines.append(p["text"])
        for tc in m["tool_calls"]:
            args = tc.get("arguments") or {}
            lines.append(f"**→ tool call: `{tc['name']}`**")
            if isinstance(args, dict):
                if "code" in args:
                    lines += ["```cpp", str(args["code"]), "```"]
                if args.get("input"):
                    lines += ["stdin:", "```", str(args["input"])[:3000], "```"]
            elif tc.get("raw"):
                lines += ["```", str(tc["raw"])[:3000], "```", f"parse error: {tc.get('error')}"]
        lines.append("")
    return "\n".join(lines)
