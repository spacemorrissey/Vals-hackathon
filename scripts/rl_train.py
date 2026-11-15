"""Small GRPO-style RL run on the official-rules env, starting from an SFT checkpoint's state.

    python scripts/rl_train.py --from-state tinker://.../weights/sft-v1-state --name rl-v1 \
        --data data/rl1.jsonl --groups 8 --group-size 8 --steps 20

Reward (per episode) = 1 if every hidden test passes (the leaderboard tracks full solves) + PARTIAL_WEIGHT * fraction of tests passed
by the last saved submission - TRUNC_PENALTY per cut-off turn (max 3) - --parse-penalty per malformed reply (max 3)
- TURN_PENALTY per turn.
Advantages are centered within each problem's group; groups with constant reward are dropped.
Loss: importance_sampling on the sampled tokens (tool outputs / prompts are not trained).
Short episodes (default 10 turns, 4096 tokens/turn) keep steps fast; a sampler checkpoint is
saved every --save-every steps and logged to checkpoints.log.
"""

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tinker  # noqa: E402
from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.completers import TinkerTokenCompleter  # noqa: E402
from dataclasses import replace  # noqa: E402

from tinker_cookbook.rl.data_processing import (  # noqa: E402
    assemble_training_data,
    compute_advantages,
    remove_constant_reward_groups,
    trajectory_to_data,
)
from tinker_cookbook.rl.types import PARSE_ERROR_MASKED_METRIC_KEY  # noqa: E402
from tinker_cookbook.rl.rollouts import do_single_rollout  # noqa: E402
from tinker_cookbook.rl.types import TrajectoryGroup  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from cp_env import finalize, make_env  # noqa: E402
from cpp_judge import JudgePool  # noqa: E402

PARTIAL_WEIGHT = 0.25
TRUNC_PENALTY = 0.1


def is_bad_turn(tr) -> bool:
    """Malformed (parse error) or cut-off (length) turn."""
    return bool((tr.metrics or {}).get("parse_error")) or "truncated_turn" in (tr.logs or {})


def bad_turn_data(groups, bad_advantage: float):
    """Turn-level credit assignment for bad turns.

    trajectory_to_data gives every action token the episode's advantage, so a malformed or
    cut-off turn inside an episode that later recovers and solves gets REINFORCED - which is how
    earlier runs drifted into ending turns inside unclosed <tool_call> blocks. Here those turns
    are masked out of the episode advantage and trained separately with a fixed negative one.
    """
    extra, n_bad = [], 0
    for g in groups:
        for traj in g.trajectories_G:
            for tr in traj.transitions:
                if is_bad_turn(tr):
                    n_bad += 1
                    tr.metrics[PARSE_ERROR_MASKED_METRIC_KEY] = 1.0
                    single = replace(tr, metrics={k: v for k, v in tr.metrics.items()
                                                  if k != PARSE_ERROR_MASKED_METRIC_KEY})
                    extra.extend(trajectory_to_data(replace(traj, transitions=[single]), -bad_advantage))
    return extra, n_bad
TURN_PENALTY = 0.005


async def rollout_group(task, sampler, renderer, pool, args):
    async def one():
        env, stats = make_env(task, pool, renderer, max_turns=args.max_turns,
                              max_generation_tokens=args.max_tokens, context_window=args.context_window)
        policy = TinkerTokenCompleter(sampler, max_tokens=args.max_tokens, temperature=args.temperature,
                                      context_window=args.context_window)
        try:
            traj = await do_single_rollout(policy, env)
        except Exception as e:  # drop failed rollouts
            print(f"  rollout error {task['id']}: {e!r}"[:300], flush=True)
            return None
        await finalize(task, pool, stats)
        hist = env.message_env.history
        n_trunc = sum(1 for m in hist if m.get("truncated"))
        n_parse = getattr(env.message_env, "n_parse_errors", 0)
        n_turns = sum(1 for m in hist if m.get("role") == "assistant")
        reward = stats.score + PARTIAL_WEIGHT * stats.test_frac - TRUNC_PENALTY * min(n_trunc, 3) - args.parse_penalty * min(n_parse, 3) - TURN_PENALTY * n_turns
        return traj, reward, {"tests": stats.test_frac, "trunc": n_trunc, "parse": n_parse, "turns": n_turns,
                              "solved": float(stats.score == 1.0), "submitted": float(stats.last_good_code is not None)}

    results = [r for r in await asyncio.gather(*(one() for _ in range(args.group_size))) if r is not None]
    if len(results) < 2:
        return None, []
    trajs = [r[0] for r in results]
    # put the shaped reward in final_rewards so total = shaped reward
    finals = [r[1] - sum(t.reward for t in tr.transitions) for tr, r in zip(trajs, results)]
    return TrajectoryGroup(trajectories_G=trajs, final_rewards_G=finals, metrics_G=[r[2] for r in results]), \
        [(r[1], r[2]) for r in results]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--renderer", default="qwen3_5_disable_thinking")
    ap.add_argument("--from-state", required=True, help="tinker://.../weights/<name>-state of the SFT run")
    ap.add_argument("--data", default=str(ROOT / "data" / "rl1.jsonl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--groups", type=int, default=8, help="problems per step")
    ap.add_argument("--group-size", type=int, default=8, help="rollouts per problem")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--context-window", type=int, default=49152)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--judges", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--start-step", type=int, default=0, help="resume: step number to continue from")
    ap.add_argument("--bad-advantage", type=float, default=0.0,
                    help="if >0: malformed/cut-off turns are masked from the episode advantage and trained "
                         "with this fixed negative advantage instead")
    ap.add_argument("--parse-penalty", type=float, default=0.1,
                    help="per malformed reply (max 3); set above TRUNC_PENALTY so ending a turn early never pays")
    args = ap.parse_args()

    tasks = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    random.Random(0).shuffle(tasks)
    tokenizer = get_tokenizer(args.model)
    renderer = renderers.get_renderer(args.renderer, tokenizer, model_name=args.model)
    service = tinker.ServiceClient()
    tc = service.create_training_client_from_state(args.from_state)
    pool = await JudgePool.create(n=args.judges)
    log = open(ROOT / "runs" / f"{args.name}.jsonl", "a", encoding="utf-8")
    sampler = tc.save_weights_and_get_sampling_client()
    try:
        for step in range(args.start_step, args.steps):
            t0 = time.time()
            batch = [tasks[(step * args.groups + i) % len(tasks)] for i in range(args.groups)]
            out = await asyncio.gather(*(rollout_group(t, sampler, renderer, pool, args) for t in batch))
            groups = [g for g, _ in out if g is not None]
            flat = [x for _, rs in out for x in rs]
            if not flat:
                print(f"step {step}: no rollouts", flush=True)
                continue
            mean = lambda k: sum(m[k] for _, m in flat) / len(flat)  # noqa: E731
            stats = {"step": step, "n": len(flat), "reward": sum(r for r, _ in flat) / len(flat),
                     "tests": mean("tests"), "solved": mean("solved"), "trunc": mean("trunc"), "parse": mean("parse"),
                     "turns": mean("turns"), "submitted": mean("submitted")}
            useful = remove_constant_reward_groups(groups)
            stats["groups_with_signal"] = sum(
                1 for g in useful if len(set(round(x, 6) for x in g.get_total_rewards())) > 1)
            bad_data, stats["bad_turns"] = bad_turn_data(groups, args.bad_advantage) if args.bad_advantage else ([], 0)
            if stats["groups_with_signal"] or bad_data:
                advantages = compute_advantages(useful)  # episode advantages (bad turns masked below)
                data, _ = assemble_training_data(useful, advantages)
                data += bad_data
                data = [tinker.Datum(model_input=d.model_input,
                                     loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"})
                        for d in data]
                fb = tc.forward_backward(data, loss_fn="importance_sampling")
                opt = tc.optim_step(tinker.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8))
                fb.result()
                opt.result()
                stats["datums"] = len(data)
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                path = tc.save_weights_for_sampler(f"{args.name}-s{step + 1}", ttl_seconds=None).result().path
                tc.save_state(f"{args.name}-s{step + 1}-state").result()
                stats["checkpoint"] = path
                with open(ROOT / "checkpoints.log", "a") as f:
                    f.write(f"{args.name}-s{step + 1}\t{args.model}\t{path}\n")
                sampler = tc.create_sampling_client(path)
            else:
                sampler = tc.save_weights_and_get_sampling_client()
            stats["secs"] = round(time.time() - t0)
            print(json.dumps(stats), flush=True)
            log.write(json.dumps(stats) + "\n")
            log.flush()
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
