"""Export every clean, successful training-split transcript to one JSONL file for sharing.

    python scripts/export_sft_data.py            # writes sft_data/successes.jsonl + sft_data/summary.md

Each line: {"id", "rating", "source", "turns", "statement", "time_limit", "messages"} where
"messages" are already trimmed (cut after the first full sample pass, ending in EXIT) and
comment-stripped. Train on it with:

    python scripts/sft_train.py --transcripts sft_data/successes.jsonl --renderer qwen3_5_disable_thinking --name my-run

Only training-split runs are exported (never dev/val evals), so the eval sets stay clean.
"""

import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from sft_train import load_kept  # noqa: E402

# Runs on TRAINING problems only. Never add dev*/val* runs here.
TRAIN_RUNS = ["sweep-nothink-8k", "collect1-nothink", "collect2-sft-v1", "collect3-sft-v1"]


def main() -> None:
    tasks = {}
    for line in open(ROOT / "data" / "train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        tasks[r["id"]] = r
    out_dir = ROOT / "sft_data"
    out_dir.mkdir(exist_ok=True)
    rows, seen = [], set()
    for run in TRAIN_RUNS:
        d = ROOT / "runs" / f"transcripts_{run}"
        if not d.exists():
            continue
        for t in load_kept([str(d)], max_turns=15, trim=True):
            key = (t["id"], run)
            if key in seen or t["id"] not in tasks:
                continue
            seen.add(key)
            task = tasks[t["id"]]
            rows.append({"id": t["id"], "rating": t["rating"], "source": run, "turns": t["turns"],
                         "statement": task["statement"], "time_limit": task["time_limit"],
                         "samples": task["samples"], "messages": t["raw_messages"]})
    with open(out_dir / "successes.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by_src = Counter(r["source"] for r in rows)
    lines = ["# Exported SFT data", "",
             f"{len(rows)} clean successful transcripts ({len({r['id'] for r in rows})} distinct problems).", "",
             "| Source run | Transcripts |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in by_src.items()]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    size = (out_dir / "successes.jsonl").stat().st_size / 1e6
    print(f"exported {len(rows)} transcripts ({size:.1f} MB) by source {dict(by_src)}")


if __name__ == "__main__":
    main()
