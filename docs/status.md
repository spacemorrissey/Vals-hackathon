# Vals Hackathon: Tinker Track Status

Snapshot of https://claude.ai/artifact/2butzbcPyqt3EFWKUFPqYQ as of Nov 14, 2026, ~6:45 PM PT (the live doc may be newer).

We're post-training Qwen3.5-9B to solve hard C++ competitive-programming problems in an agent harness. Our first trained checkpoint, sft-v1, lifted our leaderboard score from 19.15 to 29.11 (2nd place at 5:45 PM PT); sft-v2 is in progress.

## Where we stand

Training works on the real leaderboard: sft-v1 scored 29.11 against the base model's 19.15. Our local validation set (40 unused problems rated 1800–2300) moved the same way, so we use it to pick checkpoints before submitting.

| Checkpoint | Training data | Leaderboard score | Local val40 solved | Turns when solved |
| --- | --- | --- | --- | --- |
| sft-v2 | 172 cleaned successes (`sft_data/successes.jsonl`), trained from base | pending (training interrupted; see NEXT_STEPS.md) | pending | pending |
| sft-v1 | 78 of the base model's own successes | 29.11 | 9 of 40 | 5–6, ends with EXIT |
| Base Qwen3.5-9B | none | 19.15 | 4 of 40 | about 20, never says EXIT |

All leaderboard runs use Thinking off and 8,192 max output tokens. Locally, thinking off doubled the base model's success rate (15 vs 7 of 30 problems).

What still goes wrong:

- **Comment essays.** With thinking off, the model reasons inside code comments, sometimes thousands of words, and hits the token cap mid tool call. About 30% of sft-v1's training successes contained these, so sft-v1 partly learned the habit.
- **The fix for sft-v2.** Strip long comment blocks from training code (verified: every cleaned solution still passes its tests) and drop any transcript with a turn over 2,500 words.

## Rules and facts that shape the plan

- **Model size: at most 9B total parameters.** The organizers corrected "active" to "total" in Slack, so MoE models like Qwen3.6-35B-A3B are out. Usable: Qwen3.5-9B (our pick), Qwen3.5-9B-Base, Qwen3-8B, Qwen3.5-4B.
- **Data: no distilling from Anthropic or OpenAI models** (that includes gpt-oss and Claude). Public datasets and larger open-source teachers are fine. Never train on or try to extract the scoring problems; staff review traces.
- **Harness:** two tools, compile-and-run C++20 on any input, and submit (reports sample-test results). Up to 50 submissions; the last one that compiles is graded. It ends on EXIT, on running out of turns, or after repeated malformed tool calls. Limits: 2 s and 1 GiB per test.
- **Scoring:** small hidden tests are worth 40 points, large ones 60. Ranking is by best score, then fewest turns, then earliest submission.
- **What we control on the leaderboard:** only the weights and the sampling settings (max output tokens, thinking on/off). The system prompt and tools are fixed.
- **Submissions:** 4 attempts per hour, one processing at a time, 10–30 min each. Last chance Sunday 2 PM. Keep checkpoints alive past Sunday 3 PM.

## What's built

See the README for setup and commands.

| File | What it does |
| --- | --- |
| `src/cpp_judge.py` | Compiles and runs C++20 on Modal sandboxes; verdicts AC / WA / TLE / RE / CE |
| `src/cp_env.py` | Local replica of the Vals harness: `run` and `submit` tools, 50 submissions, EXIT, 40/60 small/large scoring |
| `scripts/eval_local.py` | Runs any model or `tinker://` checkpoint through the harness; saves scores, token counts and readable transcripts |
| `scripts/build_devset.py` | Builds problem sets from the public `open-r1/codeforces` dataset |
| `scripts/sft_train.py` | Keeps only fully solved transcripts, trims them after the first full sample pass and adds EXIT, strips comment essays, then LoRA-trains on Tinker |
| `scripts/export_sft_data.py` | Exports all clean successes to `sft_data/successes.jsonl` |
| `scripts/make_subset.py`, `scripts/pick_unused.py` | Rebuild val40 etc. from ID lists; pick problems no run has used |
| `scripts/save_checkpoint.py` | Saves a sampler checkpoint and prints the path to submit |

Problem sets: a 57-problem dev set (test split, rated 1600–3500, harder than the leaderboard), val40 (40 train-split problems rated 1800–2300, our main checkpoint check), and 2,531 training problems (train split, rated 1500–2600).

## Plan

The core loop is expert iteration: the student learns from its own best attempts, which is cheap and explicitly allowed.

1. **Collect.** Run the best checkpoint (thinking off, 8,192 tokens per turn) on unused training problems.
2. **Filter and clean.** Keep attempts that pass every hidden test. Cut each after the first submission that passes all samples, end it with EXIT, strip comment essays.
3. **Train.** LoRA SFT from the base model, with the thinking-off format to match the submission setting.
4. **Evaluate.** Score the checkpoint on val40, then submit if it beats the current best.
5. **Repeat.**

- [x] Resubmit the leaderboard baseline with Thinking off, 8,192 tokens (19.15)
- [x] First SFT run, sft-v1 (29.11)
- [x] Round-2 collection: sft-v1 on 400 problems rated 1700–2300 (74 solved)
- [ ] Train sft-v2 from the base model on `sft_data/successes.jsonl` (interrupted by Tinker timeouts; rerun)
- [ ] Submit sft-v2 if it beats sft-v1's 9 of 40 on val40

## Budget

About $5 of one $100 Tinker credit spent by early evening (student runs are cheap). Each teammate gets their own $100 Tinker credit; Modal gives $200 per workspace. The 397B teacher costs far more per attempt than the student, so it's only for targeted use.

## Getting a teammate set up

- [ ] Claim your $100 Tinker credit on hackathon.vals.ai, then create your **own** API key in the Tinker console (keys aren't shared).
- [ ] Create a Modal account and run `modal token new` (or ask to be invited to our Modal workspace). Sign-up blocked on venue Wi-Fi? Use a phone hotspot.
- [ ] Clone the repo and follow the README.
- [ ] Run `scripts/test_judge.py` to check the Modal judge works.

Checkpoints belong to the Tinker account that created them, and a submission needs that account's key, so whoever trains a checkpoint submits it.
