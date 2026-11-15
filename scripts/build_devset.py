"""Build a local dev set of hard Codeforces problems in the event's format.

Source: open-r1/codeforces (config "verifiable"). Keeps stdin/stdout problems with
no special checker and no interaction, rating >= --min-rating, at least
--min-tests official tests. Hidden tests are split into "small" (40 pts) and
"large" (60 pts) by input size, mirroring the event's scoring.

    python -I scripts/build_devset.py --split test --min-rating 1900 --n 60 --out data/dev.jsonl
"""

import argparse
import ast
import json
import random
import re
from pathlib import Path

from datasets import load_dataset


def _parse_list(x):
    if isinstance(x, list):
        return x
    if not x or x == "None":
        return []
    try:
        return ast.literal_eval(x)
    except Exception:
        return json.loads(x)


def _clean(s: str) -> str:
    s = (s or "").replace("\r\n", "\n")
    return re.sub(r"\$\$\$(.*?)\$\$\$", r"\1", s)  # CF uses $$$..$$$ for math


def format_statement(ex, samples) -> str:
    parts = [ex["title"].upper(), "", _clean(ex["description"]), "", "Input", _clean(ex["input_format"]),
             "", "Output", _clean(ex["output_format"])]
    for i, s in enumerate(samples, 1):
        sfx = f" {i}" if len(samples) > 1 else ""
        parts += ["", f"Sample input{sfx}", s["input"].strip(), "", f"Sample output{sfx}", s["output"].strip()]
    if ex.get("note") and ex["note"] != "None":
        parts += ["", "Note", _clean(ex["note"])]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--min-rating", type=int, default=1900)
    ap.add_argument("--max-rating", type=int, default=3500)
    ap.add_argument("--min-tests", type=int, default=4)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/dev.jsonl")
    args = ap.parse_args()

    ds = load_dataset("open-r1/codeforces", "verifiable", split=args.split)
    rows = []
    for ex in ds:
        try:
            rating = int(float(ex["rating"])) if ex["rating"] not in (None, "None") else 0
        except ValueError:
            continue
        if not (args.min_rating <= rating <= args.max_rating):
            continue
        if ex["input_mode"] != "stdio" or ex["generated_checker"] not in (None, "None"):
            continue
        if ex["interaction_format"] not in (None, "None"):
            continue
        tests = [{"input": t["input"].replace("\r\n", "\n"), "output": t["output"].replace("\r\n", "\n")}
                 for t in _parse_list(ex["official_tests"])
                 # Codeforces truncates big tests with "..." on display; those are unusable
                 if not t["input"].rstrip().endswith("...") and not t["output"].rstrip().endswith("...")]
        samples = [{"input": t["input"], "output": t["output"]} for t in _parse_list(ex["examples"])]
        if len(tests) < args.min_tests or not samples:
            continue
        tests.sort(key=lambda t: len(t["input"]))
        cut = len(tests) // 2
        rows.append({
            "id": ex["id"],
            "rating": rating,
            "statement": format_statement(ex, samples),
            "samples": samples,
            "small": tests[:cut],
            "large": tests[cut:],
            "time_limit": min(float(ex["time_limit"] or 2.0), 4.0),
            "complete": str(ex["official_tests_complete"]) == "True",
        })
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    rs = sorted(r["rating"] for r in rows)
    print(f"wrote {len(rows)} problems to {args.out}; rating min/median/max = {rs[0]}/{rs[len(rs)//2]}/{rs[-1]}")


if __name__ == "__main__":
    main()
