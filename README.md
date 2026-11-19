# Post-training a 9B coding agent on Tinker (Vals AI hackathon, Nov 2026)

Team **Spaceman**'s entry in the Vals AI hackathon "Post-train with Tinker" track: post-train a
model with at most 9B total parameters so it solves hard competitive-programming problems in C++
as a tool-using agent. The agent compiles and runs code, submits, and is graded on hidden tests.

**Result: 5th of 11 teams** (28.29 averaged over the organizers' reruns; 29.11 best single run),
up from 19.15 for the base Qwen3.5-9B.

What we did:

- **Rejection-sampling SFT.** We ran the base model through a local copy of the harness, kept its
  78 successful agent transcripts, and trained a LoRA (rank 32, thinking off) on Tinker for about
  15 minutes: 19.15 → 29.11.
- **RL (GRPO-style) with a judge reward.** It scored 35–40/80 locally but only 7–22 on the
  leaderboard. By running the official harness loop locally, we traced this to RL learning to end
  replies inside an unclosed `<tool_call>`, which the official endpoint passes through as plain text
  with no feedback, so the agent loops.
- **Controlled ablations.** These showed that converting training data to the official tool format
  hurt (11/40 vs 18/40 on the same data), and that adding more self-generated data did not help.

The full story, mistakes included, is in **[docs/lessons_learned.md](docs/lessons_learned.md)**.
Working notes from during the event are in [docs/archive/](docs/archive/).

Stack: [Tinker](https://thinkingmachines.ai/tinker/) (LoRA SFT/RL, sampling), Modal sandboxes
(C++ judge), Qwen3.5-9B, and the organizers' [harness](https://github.com/vals-ai/hackathon-post-training-agent).

## Task details

The harness gives the agent two tools. `run` compiles the code and runs it on any input. `submit`
submits the code and shows the sample-test results. The last submission that compiles is graded on
hidden tests, and ties are broken by fewest turns.

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install tinker tinker-cookbook modal datasets
setx TINKER_API_KEY "tml-..."      # your OWN key from the Tinker console (new terminal after)
.venv\Scripts\modal token new        # Modal login, used for the C++ sandbox
```

Rebuild the data (not in git, ~1 GB):

```powershell
.venv\Scripts\python -I scripts\build_devset.py --split test  --min-rating 1600 --n 60 --out data\dev.jsonl
.venv\Scripts\python -I scripts\build_devset.py --split train --min-rating 1500 --max-rating 2600 --n 3000 --seed 1 --out data\train.jsonl
```

## Layout

| Path | What |
|---|---|
| `src/cpp_judge.py` | C++20 compile/run judge on Modal sandboxes (AC/WA/TLE/RE/CE) |
| `src/cp_env.py` | Local replica of the Vals harness: `run` + `submit` tools, 50 submissions, EXIT, 40/60 small/large scoring |
| `src/transcripts.py` | Transcript → Markdown / JSON (incl. lossless form for SFT) |
| `scripts/smoke_test.py` | Check Tinker key, list models, sample once |
| `scripts/test_judge.py` | Sanity test for the judge |
| `scripts/build_devset.py` | Build problem sets from `open-r1/codeforces` |
| `scripts/eval_local.py` | Run a model/checkpoint through the harness; writes `runs/eval_<name>.jsonl` + transcripts |
| `scripts/sft_train.py` | Filter + trim successful transcripts, LoRA SFT on Tinker, save `tinker://` checkpoint |
| `scripts/save_checkpoint.py` | Save a sampler checkpoint (e.g. untrained baseline) |
| `checkpoints.log` | Every checkpoint path we've saved |

## Common commands

```powershell
# evaluate (thinking OFF, 8k tokens/turn: our best setting so far)
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-9B --renderer qwen3_5_disable_thinking --max-tokens 8000 --max-turns 15 --n 30 --data data\dev.jsonl --name my-eval
# evaluate a trained checkpoint
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-9B --checkpoint tinker://... --renderer qwen3_5_disable_thinking --max-tokens 8000 --name ckpt-eval
# collect base-model successes on unused problems (collect5, Nov 15)
.venv\Scripts\python scripts\pick_unused.py --min 1500 --max 1900 --n 300 --out data\collect5.jsonl --save-ids eval_sets\collect5_ids.txt
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-9B --renderer qwen3_5_disable_thinking --data data\collect5.jsonl --n 300 --concurrency 16 --max-tokens 8192 --max-turns 20 --name collect5-base
# evaluate exactly like the leaderboard (real model_library Agent + run.py hooks; needs .venv-ml, see scripts/official_harness_eval.py)
.venv\Scripts\python scripts\judge_server.py --data data\val40.jsonl data\val40b.jsonl
.venv-ml\Scripts\python scripts\official_harness_eval.py --checkpoint tinker://... --n 40 --name my-ckpt
# SFT on successful transcripts
.venv\Scripts\python scripts\sft_train.py --model Qwen/Qwen3.5-9B --renderer qwen3_5_disable_thinking --transcripts runs\transcripts_collect1-nothink --name sft-v1
```

## Rules to remember
- ≤ 9B **total** parameters (MoE like Qwen3.6-35B-A3B is NOT allowed). Use Qwen3.5-9B / Qwen3-8B / Qwen3.5-4B.
- No distilling from Anthropic or OpenAI models (incl. gpt-oss). Open-source teachers only.
- Never train on or try to extract the scoring problems.
- Leaderboard: 4 attempts/hour, one processing at a time (10–30 min each), deadline Sun 2 PM. Keep checkpoints alive past Sun 3 PM.

## Data and credits

- Problems, statements and tests come from the [`open-r1/codeforces`](https://huggingface.co/datasets/open-r1/codeforces)
  dataset (original problems © Codeforces and their authors); see the dataset card for its license.
  `sft_data/` contains model-generated transcripts on those problems.
- All training data was generated by Qwen models; no OpenAI or Anthropic model outputs were used.
- Harness behavior mirrors [vals-ai/hackathon-post-training-agent](https://github.com/vals-ai/hackathon-post-training-agent).
- `scripts/official_harness_eval.py` needs a clone of that repo; set `VALS_HARNESS_SRC` to its `src/` directory
  (default: `../hackathon-post-training-agent/src`).

## License

Code is MIT-licensed (see [LICENSE](LICENSE)). Data in `sft_data/` follows the license of its source dataset.
