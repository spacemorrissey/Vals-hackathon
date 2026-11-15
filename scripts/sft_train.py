"""SFT the student on filtered teacher transcripts (rejection-sampled distillation).

    python scripts/sft_train.py --model Qwen/Qwen3.5-9B \
        --transcripts runs/transcripts_teacher-pilot runs/transcripts_teacher-run2 \
        --data data/train.jsonl --name sft-v1 --epochs 3

Keeps only transcripts that (a) scored 100 on hidden tests, (b) ended by the model
stopping (EXIT) rather than max turns / token cutoff, (c) used <= --max-turns turns.
Trains on every assistant turn (thinking + tool calls); prompts and tool outputs are
context only. Saves a sampler checkpoint (no expiry) and logs it to checkpoints.log.
"""

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tinker  # noqa: E402
from tinker_cookbook import model_info, renderers  # noqa: E402
from tinker_cookbook.hyperparam_utils import get_lr  # noqa: E402
from tinker_cookbook.renderers.base import ToolCall, TrainOnWhat  # noqa: E402
from tinker_cookbook.supervised.common import datum_from_model_input_weights  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from cp_env import initial_messages  # noqa: E402
from official_format import convert_messages  # noqa: E402


_PASS = re.compile(r"Passed (\d+)/(\d+) sample tests")


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def _all_samples_passed(content: str) -> bool:
    mt = _PASS.search(content)
    if mt:
        return mt.group(1) == mt.group(2)
    try:
        r = json.loads(content)
    except Exception:
        return False
    s = r.get("samples") if isinstance(r, dict) else None
    return bool(s) and all(v == "passed" for v in s.values())


def trim_after_first_pass(msgs: list[dict]) -> list[dict] | None:
    """Cut right after the first submit that passed all sample tests, then add an EXIT turn.

    Returns None if no such submit exists. Assumes the final graded code equals that
    submission's code (we only keep transcripts whose final score is 100, and check
    the code matches below)."""
    for i, m in enumerate(msgs):
        if m.get("role") == "tool":
            if _all_samples_passed(_text(m)):
                # include any further tool results answering the same assistant turn
                j = i + 1
                while j < len(msgs) and msgs[j].get("role") == "tool":
                    j += 1
                return msgs[:j] + [{"role": "assistant", "content": "EXIT"}]
    return None


def _submitted_codes(msgs: list[dict]) -> list[str]:
    out = []
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            if fn.get("name") in ("submit", "submission"):
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                    out.append(a.get("cpp_code", a.get("code", "")))
                except Exception:
                    out.append("")
    return out


_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)


def strip_long_comments(code: str, max_run: int = 2, max_block_words: int = 25) -> str:
    """Remove comment essays from C++ code without changing what it does.

    - drops runs of more than `max_run` consecutive comment-only lines (// ...)
    - drops /* ... */ blocks longer than `max_block_words` words
    Short inline comments are kept. Comments never affect compiled behavior, so
    tool results in the transcript stay valid.
    """
    code = _BLOCK_COMMENT.sub(lambda m: "" if len(m.group(0).split()) > max_block_words else m.group(0), code)
    out, run = [], []
    for line in code.split("\n"):
        if line.strip().startswith("//"):
            run.append(line)
            continue
        if run:
            if len(run) <= max_run:
                out.extend(run)
            run = []
        out.append(line)
    if run and len(run) <= max_run:
        out.extend(run)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def clean_comments(msgs: list[dict]) -> list[dict]:
    """Apply strip_long_comments to the `code` argument of every tool call."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            new_tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", tc)
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = None
                for key in ("code", "cpp_code"):
                    if isinstance(args, dict) and isinstance(args.get(key), str):
                        args[key] = strip_long_comments(args[key])
                    fn["arguments"] = json.dumps(args)
                new_tcs.append(tc)
            m["tool_calls"] = new_tcs
        out.append(m)
    return out


def longest_turn_words(msgs: list[dict]) -> int:
    best = 0
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        words = len(_text(m).split())
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            words += len(str(fn.get("arguments") or "").split())
        best = max(best, words)
    return best


def load_kept(dirs: list[str], max_turns: int, trim: bool, strip: bool = True,
              max_turn_words: int = 2500) -> list[dict]:
    kept, seen, trimmed, too_long = [], 0, 0, 0
    for d in dirs:
        for f in glob.glob(str(Path(d) / "*.json")):
            seen += 1
            t = json.load(open(f, encoding="utf-8"))
            if t.get("score") != 1.0 or "raw_messages" not in t:
                continue
            # drop turns cut off at the token cap (official-rules runs keep them in history)
            msgs = t["raw_messages"] = [m for m in t["raw_messages"] if not m.get("truncated")]
            if trim:
                cut = trim_after_first_pass(msgs)
                # only trust the cut if the graded (last) submission is the same code
                subs_all, subs_cut = _submitted_codes(msgs), _submitted_codes(cut or [])
                if cut is not None and subs_cut and subs_cut[-1] == subs_all[-1]:
                    if len(cut) < len(msgs) + 1:
                        trimmed += 1
                    t["raw_messages"] = cut
                    t["turns"] = sum(1 for m in cut if m.get("role") == "assistant")
                    t["stop"] = "trimmed"
            if str(t.get("stop")) in ("max_turns", "max_tokens", "error") or t["turns"] > max_turns:
                continue
            if strip:
                t["raw_messages"] = clean_comments(t["raw_messages"])
            if longest_turn_words(t["raw_messages"]) > max_turn_words:
                too_long += 1
                continue
            kept.append(t)
    print(f"kept {len(kept)}/{seen} transcripts ({trimmed} trimmed after first full sample pass, "
          f"{too_long} dropped for a turn over {max_turn_words} words)")
    return kept


def restore(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [ToolCall.model_validate(tc) for tc in m["tool_calls"]]
        m.pop("unparsed_tool_calls", None)
        m.pop("truncated", None)
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--transcripts", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "train.jsonl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="default: cookbook's recommended LoRA LR")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-length", type=int, default=65536)
    ap.add_argument("--dry-run", action="store_true", help="build data, report sizes, don't train")
    ap.add_argument("--no-trim", action="store_true", help="don't cut transcripts after first full sample pass")
    ap.add_argument("--keep-comments", action="store_true", help="don't strip long comment blocks from code")
    ap.add_argument("--max-turn-words", type=int, default=2500, help="drop transcripts with a longer turn")
    ap.add_argument("--renderer", help="e.g. qwen3_5_disable_thinking (must match the leaderboard Thinking setting)")
    args = ap.parse_args()

    tasks = {}
    if Path(args.data).exists():
        for line in open(args.data, encoding="utf-8"):
            r = json.loads(line)
            tasks[r["id"]] = r
    # Exported .jsonl files (scripts/export_sft_data.py) are already trimmed + cleaned
    # and carry their own problem statement; transcript directories go through load_kept.
    exported = [p for p in args.transcripts if p.endswith(".jsonl")]
    dirs = [p for p in args.transcripts if not p.endswith(".jsonl")]
    records = []
    for p in exported:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            tasks.setdefault(r["id"], {"id": r["id"], "statement": r["statement"], "time_limit": r["time_limit"]})
            records.append({"id": r["id"], "raw_messages": r["messages"]})
        print(f"loaded {len(records)} exported transcripts from {p}")
    if dirs:
        records += load_kept(dirs, args.max_turns, trim=not args.no_trim,
                             strip=not args.keep_comments, max_turn_words=args.max_turn_words)
    renderer = renderers.get_renderer(args.renderer or model_info.get_recommended_renderer_name(args.model),
                                      get_tokenizer(args.model), model_name=args.model)

    datums, n_tok = [], 0
    for t in records:
        task = tasks.get(t["id"])
        if task is None:
            print(f"skip {t['id']}: not in {args.data}")
            continue
        raw = t["raw_messages"]
        if any(m.get("role") == "tool" and m.get("name") in ("run", "submit") for m in raw):
            raw = convert_messages(raw)  # old guessed-harness transcript -> official format
        msgs = initial_messages(task, renderer) + restore(raw)
        for mi, w in renderer.build_supervised_examples(msgs, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES):
            datums.append(datum_from_model_input_weights(mi, w, max_length=args.max_length))
            n_tok += mi.length
    print(f"{len(datums)} training sequences, {n_tok:,} tokens per epoch")
    if args.dry_run or not datums:
        return

    lr = args.lr or get_lr(args.model)
    service = tinker.ServiceClient()
    tc = service.create_lora_training_client(base_model=args.model, rank=args.rank)
    steps = args.epochs * max(1, len(datums) // args.batch_size)
    print(f"training: {steps} steps, lr {lr:.2e}, rank {args.rank}")
    step = 0
    for ep in range(args.epochs):
        random.Random(ep).shuffle(datums)
        for i in range(0, len(datums) - args.batch_size + 1 or 1, args.batch_size):
            batch = datums[i : i + args.batch_size]
            cur_lr = lr * (1 - step / steps)
            fb = tc.forward_backward(batch, loss_fn="cross_entropy")
            opt = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
            res = fb.result()
            opt.result()
            m = res.metrics
            loss = m.get("loss:sum", float("nan")) / max(1.0, sum(float(d.loss_fn_inputs["weights"].to_torch().sum()) for d in batch))
            print(f"epoch {ep} step {step}/{steps} loss/token {loss:.4f} lr {cur_lr:.2e}", flush=True)
            step += 1

    tc.save_state(f"{args.name}-state").result()
    path = tc.save_weights_for_sampler(args.name, ttl_seconds=None).result().path
    print(f"\nSampler checkpoint (submit this):\n  {path}")
    with open(ROOT / "checkpoints.log", "a") as f:
        f.write(f"{args.name}\t{args.model}\t{path}\n")


if __name__ == "__main__":
    main()
