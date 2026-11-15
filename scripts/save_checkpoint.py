"""Save a sampler checkpoint and print its tinker:// path for the leaderboard.

With no --from-state, this saves an *untrained* LoRA on the base model, which
gives you a baseline score to beat. Checkpoints never expire by default
(ttl_seconds=None). The rules require them to stay available past Sun 3 PM.

Usage:
    python scripts/save_checkpoint.py --model Qwen/Qwen3.5-4B --name baseline
    python scripts/save_checkpoint.py --model Qwen/Qwen3.5-4B --name sft-step200 \
        --from-state tinker://.../weights/step200
"""

import argparse

import tinker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--from-state", help="tinker:// path of saved training state to load")
    args = ap.parse_args()

    service = tinker.ServiceClient()
    tc = service.create_lora_training_client(base_model=args.model, rank=args.rank)
    if args.from_state:
        tc.load_state(args.from_state).result()
    path = tc.save_weights_for_sampler(args.name, ttl_seconds=None).result().path
    print(f"\nSubmit this path on hackathon.vals.ai -> 'Submit a model':\n  {path}")
    with open("checkpoints.log", "a") as f:
        f.write(f"{args.name}\t{args.model}\t{path}\n")


if __name__ == "__main__":
    main()
