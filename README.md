# Vals Hackathon: Tinker post-training track

Post-train a ≤9B-total-parameter model on Tinker to solve hard competitive programming
problems in C++ inside an agent harness (tools: `run` = compile+run on any input,
`submit` = submit and see sample-test results; last compiling submission is graded on
hidden tests; ties broken by fewest turns).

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
