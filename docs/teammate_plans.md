# Tinker Track: Teammate Work Plans

Snapshot of https://claude.ai/artifact/5zZCGVUPkiKMPPNMdiKPR3 as of Nov 14, 2026 (the live doc may be newer).

Start with Plan A tonight: train your own checkpoint from the shared data with your own Tinker credit, so the team has a second submitter whose work doesn't depend on one laptop. Plans B–E are follow-ups to pick from based on time.

## Ground rules

Use your own Tinker key and credit for everything; checkpoints belong to the account that trains them, and only that account's key can submit or sample them.

- **Submissions are shared by the team:** 4 attempts per hour, one processing at a time. Post in our chat before you submit, with the checkpoint name and its val40 score.
- **Only submit what beats our best on val40.** Current best: sft-v1, 9 of 40 locally, 29.11 on the leaderboard.
- **Settings for every submission:** Base model `Qwen/Qwen3.5-9B`, Thinking off, Max output tokens 8192.
- **Never train on dev or val40 problems**, and never on anything from the scoring set. The export script only includes training-split runs.
- **No data from Anthropic or OpenAI models** (no Claude, GPT or gpt-oss outputs as training data). Open-source teachers only.
- Pull the repo first (`git pull`): the shared data is `sft_data/successes.jsonl`.

## Plan A: train your own checkpoint from the shared data

Reproduces our best recipe on your account in about 30 minutes and roughly $5–10 of credit.

1. Set up per the README: Python environment, your own `TINKER_API_KEY`, `modal token new`, rebuild `data/`.
2. Train:

```
.venv\Scripts\python scripts\sft_train.py --transcripts sft_data\successes.jsonl --renderer qwen3_5_disable_thinking --name tm-sft-a --epochs 2 --batch-size 16
```

3. Evaluate on val40:

```
.venv\Scripts\python scripts\make_subset.py eval_sets\val40_ids.txt data\val40.jsonl
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-9B --checkpoint <your tinker:// path> --renderer qwen3_5_disable_thinking --data data\val40.jsonl --n 40 --max-tokens 8192 --max-turns 20 --name val40-tm-sft-a
```

4. Compare with sft-v1's 9 of 40 and post the result. If it wins, submit it with your key.

## Plan B: hyperparameter variants

sft-v1 used one untuned recipe (learning rate 4.7e-4, 2 epochs, LoRA rank 32), so a few cheap variants may beat it.

| Variant | Flags to change | Why it might help |
| --- | --- | --- |
| Lower learning rate | `--lr 2e-4` | Gentler update; less risk of overfitting a small dataset |
| More epochs | `--epochs 3` | More passes over few examples |
| Higher LoRA rank | `--rank 64` | More capacity to change behavior |
| Only short successes | `--max-turn-words 1500` | Stronger push toward short turns |

Change one thing at a time and compare each on val40 against Plan A. Treat a difference of 1–2 solves out of 40 as noise.

## Plan C: teacher data on harder problems

Our data is mostly problems rated 1500–2000, but the leaderboard looks harder, and the 9B model rarely solves 2100+ problems itself. A larger open-source teacher can supply successes there.

- **Teacher:** `Qwen/Qwen3.5-397B-A17B` with thinking **off** (renderer `qwen3_5_disable_thinking`), so its transcripts match the format we train on.
- **Problems:** unused training problems rated 2000–2400.
- **Run a 20-problem pilot first** and check cost in the Tinker console before scaling.

```
.venv\Scripts\python scripts\pick_unused.py --min 2000 --max 2400 --n 20 --out data\teacher_hard.jsonl --save-ids eval_sets\teacher_hard_ids.txt
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-397B-A17B --renderer qwen3_5_disable_thinking --data data\teacher_hard.jsonl --n 20 --max-tokens 8192 --max-turns 15 --name teacher-hard-pilot
```

Then add `runs\transcripts_teacher-hard-pilot` to the `--transcripts` list of `sft_train.py`; cleaning applies automatically.

## Plan D: failure analysis

No credit needed: read transcripts (`runs\transcripts_<run name>\*.md`) and count:

- Of the token-limit failures, how many are comment essays inside code versus prose essays?
- How often does the model pass the samples but fail hidden tests? Too slow (TLE on large tests) or wrong?
- Does it ever stress-test against a brute force or time a maximum-size input before submitting?
- Are there malformed tool calls?

## Plan E (stretch): RL with the judge as reward

RL attacks the token-limit problem directly: an episode cut off at the limit scores 0.

- **Start from:** the tinker-cookbook RL loop (`tinker_cookbook/recipes/code_rl`, `rl_basic.py`) with our environment; `src/cp_env.py`'s `make_env` already returns a cookbook RL env whose reward is the hidden-test score.
- **Initialize from an SFT checkpoint**, not the base model.
- **Problems:** ones the model solves sometimes but not always (rated 1600–2000).
- **Start tiny:** group size 4, 8 problems per batch, a few steps; check that reward rises before scaling.
- **Check for reward hacking** in transcripts.

## Comparing the plans

| Plan | Your time | Tinker credit | Expected gain | Risk |
| --- | --- | --- | --- | --- |
| A: own SFT checkpoint | about 1 hour incl. setup | $5–10 | Matches our best; a second submitter | Low |
| B: hyperparameter variants | 25 min per variant | $3–5 per variant | Small to moderate | Low |
| C: teacher data on hard problems | 1–2 hours | $5 pilot, $20–30 full | Moderate; more hard-problem data | Medium (cost) |
| D: failure analysis | 1 hour | $0 | Guides the next round | None |
| E: RL | 3+ hours | $20+ | Potentially largest | High |
