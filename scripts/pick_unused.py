"""Pick training problems not used by any run listed in eval_sets/*_ids.txt.

    python scripts/pick_unused.py --min 2000 --max 2400 --n 20 --out data/teacher_hard.jsonl

After running on a new set, save its IDs too so nobody reuses them:
    python scripts/pick_unused.py ... --save-ids eval_sets/teacher_hard_ids.txt
"""

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=1500)
    ap.add_argument("--max", type=int, default=2400)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-ids", help="also write the chosen IDs here (commit it)")
    ap.add_argument("--src", default=str(ROOT / "data" / "train.jsonl"))
    args = ap.parse_args()

    used = set()
    for f in glob.glob(str(ROOT / "eval_sets" / "*_ids.txt")):
        used |= {x.strip() for x in open(f, encoding="utf-8") if x.strip()}
    rows = [json.loads(line) for line in open(args.src, encoding="utf-8")]
    used |= {r["id"] for r in rows[:20]}  # the first 20 were the teacher pilot
    pick = [r for r in rows if r["id"] not in used and args.min <= r["rating"] <= args.max][: args.n]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in pick:
            f.write(json.dumps(r) + "\n")
    if args.save_ids:
        Path(args.save_ids).write_text("".join(r["id"] + "\n" for r in pick), encoding="utf-8")
    print(f"picked {len(pick)} unused problems rated {args.min}-{args.max} -> {args.out}")


if __name__ == "__main__":
    main()
