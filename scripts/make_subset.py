"""Rebuild a problem subset (e.g. val40) from data/train.jsonl using a committed ID list.

    python scripts/make_subset.py eval_sets/val40_ids.txt data/val40.jsonl
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ids_file, out = sys.argv[1], sys.argv[2]
    src = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "data" / "train.jsonl")
    ids = [x.strip() for x in open(ids_file, encoding="utf-8") if x.strip()]
    rows = {}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in set(ids):
            rows[r["id"]] = r
    missing = [i for i in ids if i not in rows]
    with open(out, "w", encoding="utf-8") as f:
        for i in ids:
            if i in rows:
                f.write(json.dumps(rows[i]) + "\n")
    print(f"wrote {len(ids) - len(missing)} problems to {out}" + (f"; MISSING {missing}" if missing else ""))


if __name__ == "__main__":
    main()
