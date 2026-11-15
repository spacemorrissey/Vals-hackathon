"""Evaluate a model or checkpoint on the local dev set with the replica harness.

    python scripts/eval_local.py --model Qwen/Qwen3.6-35B-A3B --n 10
    python scripts/eval_local.py --model Qwen/Qwen3.6-35B-A3B --checkpoint tinker://.../sampler_weights/x --n 20

Writes per-episode results (incl. full transcripts) to runs/eval_<name>.jsonl.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tinker  # noqa: E402
from tinker_cookbook import model_info, renderers  # noqa: E402
from tinker_cookbook.completers import TinkerTokenCompleter  # noqa: E402
from tinker_cookbook.rl.rollouts import do_single_rollout  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from cp_env import finalize, make_env  # noqa: E402
from cpp_judge import JudgePool  # noqa: E402
from transcripts import raw_messages, to_jsonable, to_markdown  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", help="tinker:// sampler path (default: base model)")
    ap.add_argument("--data", default=str(ROOT / "data" / "dev.jsonl"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=16384, help="per-turn generation cap")
    ap.add_argument("--max-turns", type=int, default=40, help="official harness allows 100")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--renderer", help="override renderer name")
    ap.add_argument("--extra-instruction", default="",
                    help="collection only: extra prompt text (prompt distillation; never use for evals)")
    ap.add_argument("--old-rules", action="store_true",
                    help="end on any reply without a tool call / at the token cap (pre-Nov-15 behaviour)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    tasks = [json.loads(line) for line in open(args.data, encoding="utf-8")][: args.n]
    renderer = renderers.get_renderer(
        args.renderer or model_info.get_recommended_renderer_name(args.model),
        get_tokenizer(args.model), model_name=args.model,
    )
    service = tinker.ServiceClient()
    sampler = (service.create_sampling_client(model_path=args.checkpoint) if args.checkpoint
               else service.create_sampling_client(base_model=args.model))
    policy = TinkerTokenCompleter(sampler, max_tokens=args.max_tokens, temperature=args.temperature,
                                  context_window=65536)
    pool = await JudgePool.create(n=min(args.concurrency, 16))
    sem = asyncio.Semaphore(args.concurrency)
    name = args.name or (args.checkpoint or args.model).split("/")[-1]
    out_path = ROOT / "runs" / f"eval_{name}.jsonl"
    tdir = ROOT / "runs" / f"transcripts_{name}"
    tdir.mkdir(parents=True, exist_ok=True)
    tokenizer = get_tokenizer(args.model)

    async def one(task):
        async with sem:
            env, stats = make_env(task, pool, renderer, max_turns=args.max_turns,
                                  max_generation_tokens=args.max_tokens,
                                  official_rules=not args.old_rules,
                                  extra_instruction=args.extra_instruction)
            t0 = time.time()
            err, traj = None, None
            try:
                traj = await do_single_rollout(policy, env)
                stop = getattr(traj, "stop_reason", None)
            except Exception as e:  # keep going on individual failures
                err, stop = repr(e)[:500], "error"
            await finalize(task, pool, stats)  # grade the last saved submission however the run ended
            inner = env.message_env
            history = list(inner.history[len(inner.initial_messages):])
            # A response cut off by the token cap never reaches the env; recover it from the tokens.
            if traj and traj.transitions and str(stop) == "max_tokens":
                last = tokenizer.decode(traj.transitions[-1].ac.tokens)
                history.append({"role": "assistant", "content": f"[TRUNCATED AT TOKEN LIMIT]\n{last}"})
            stats.turns = stats.turns or sum(1 for m in history if m["role"] == "assistant")
            sampled = prefill = 0
            for tr in (traj.transitions if traj else []):
                sampled += len(tr.ac.tokens)
                prefill += getattr(tr.ob, "length", 0) or 0
            rec = {"id": task["id"], "rating": task["rating"], "score": stats.score, "tests": round(stats.test_frac, 4),
                   "small": stats.small_frac, "large": stats.large_frac, "turns": stats.turns,
                   "runs": stats.runs, "submissions": stats.submissions,
                   "submitted": stats.last_good_code is not None, "stop": str(stop),
                   "secs": round(time.time() - t0), "error": err,
                   "sampled_tokens": sampled, "prefill_tokens": prefill}
            print(json.dumps(rec), flush=True)
            fname = task["id"].replace("/", "_")
            (tdir / f"{fname}.md").write_text(to_markdown(rec, history, task["statement"]), encoding="utf-8")
            (tdir / f"{fname}.json").write_text(
                json.dumps({**rec, "messages": to_jsonable(history),
                            "raw_messages": raw_messages(history)}), encoding="utf-8")
            return rec

    try:
        recs = await asyncio.gather(*(one(t) for t in tasks))
    finally:
        await pool.close()
    with open(out_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    n = len(recs)
    print(f"\n== {name}: mean score {100 * sum(r['score'] for r in recs) / n:.1f}/100 over {n} problems | "
          f"partial-credit {100 * sum(r.get('tests', 0) for r in recs) / n:.1f}/100 | "
          f"solved {sum(r['score'] == 1.0 for r in recs)} | submitted {sum(r['submitted'] for r in recs)} | "
          f"mean turns {sum(r['turns'] for r in recs) / n:.1f} | errors {sum(bool(r['error']) for r in recs)}\n"
          f"   tokens: sampled {sum(r['sampled_tokens'] for r in recs):,} | "
          f"prefill {sum(r['prefill_tokens'] for r in recs):,}")


if __name__ == "__main__":
    asyncio.run(main())
