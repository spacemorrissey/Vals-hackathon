# Sunday midday status (Nov 15, ~1 PM PT) - READ FIRST

**Best is still sft-v1 (29.11; Thinking off, 8192 tokens).** sft-v1 @16384 tokens scored 16.23, so leaderboard
runs are very noisy (best score counts) and 16384 is worse.

Local copy of the official harness loop: `scripts/official_harness_eval.py` (real model_library Agent + run.py
hooks + Tinker streaming endpoint, in `.venv-ml`) with `scripts/judge_server.py` (Modal judge). It ranks
checkpoints like the leaderboard. Results (100 turns, 8192 tokens, default temp unless noted):

| checkpoint | val40 | val40b | notes |
| --- | --- | --- | --- |
| **sft-v1** | **18** | **23** | 123 replies discarded at the token cap on val40 |
| sft-v1 @ temp 0.6 | 19 | - | fewer 100-turn stalls (7 vs 11) |
| rl-v6-s10 | 3/10 | - | loops: stops inside an unclosed `<tool_call>` |
| sft-v4a (sft-v1's base successes, CONVERTED official format) | 11 | - | converted format hurts |
| sft-v4b (short-turn mix, converted format) | 15 | - | cap hits 9, but no gain |
| sft-v5b (sft-v1's original pipeline @bcda478, collect1-4 back-converted, 240 transcripts) | 17 | 18 | no gain |

Why RL failed on the leaderboard: the endpoint returns a reply that stops inside an unclosed `<tool_call>` as plain
text; the official harness gives no feedback (no EXIT, no tool call) and the model degenerates to `<tool` fragments
until 100 turns. Our local env sent a "malformed" retry prompt instead, which hid this. Replies cut off at the token
cap inside a tool call come back EMPTY and are discarded with an error message.

Why sft-v2/v3 failed: training on transcripts converted to the official format (`src/official_format.py`) is worse
than sft-v1's original run/submit format (sft-v4a 11/40 vs sft-v1 18/40 on the same data).
Gotcha fixed: Modal sandboxes died after 1 h (CppJudge default timeout) -> later judge calls failed silently.

# Sunday morning status (Nov 15, ~8:50 AM PT) - SUPERSEDED

**Best leaderboard score is still sft-v1 = 29.11 (Thinking off, 8192 tokens, default temperature).**
The overnight recommendation below (rl-v6-s10) was WRONG - RL checkpoints score far lower on the leaderboard
than locally:

| submission | temperature | local val40+val40b | leaderboard |
| --- | --- | --- | --- |
| sft-v1 | default | 29/80 | **29.11** |
| rl-v1-s5 | default | - | 22.11 |
| rl-v3-s5 | default | 35/80 | 20.24 |
| rl-v6-s10 | default | 40/80 | 19.61 |
| rl-v6-s10 | 0.6 | 40/80 (local evals use 0.6) | **7.30** |
| sft-v1 @16384 tokens | default | - | (pending when written) |

Leaderboard rank: 9th of 15 (top: chicken tenderloins 46.33, PITA 40.79, Axe 39.92, REVAL 37.65, ...).
Submission form "Advanced settings" has Thinking (defaults to ON - always set Off), Temperature, Top p,
Max output tokens, Max turns. Limit: 4 submissions per hour.

Findings this morning:
- Local val40 at temperature 1.0: rl-v6-s10 15/40, sft-v1 16/40 (vs 20 and 13 at 0.6). Temperature alone does
  not explain the leaderboard: rl-v6-s10 got WORSE on the leaderboard at 0.6.
- The leaderboard prompt differed from our local prompt by 28 tokens: model_library sends tools as
  {"type":"function","function":{..., parameters: {..., "additionalProperties": false}, "strict": false}};
  Tinker's endpoint drops "strict" and renders the rest. src/cp_env.py now renders SERVED_TOOL_SPECS (identical
  prompt-token counts vs the endpoint, verified with scripts/probe_oai.py incl. multi-turn). Set
  CP_OLD_TOOL_FORMAT=1 for the old prompt. Partial evals with the exact prompt (runs/val40-served-*) did NOT
  reproduce the collapse (rl-v6-s10 @0.6: 5/11 solved when stopped), so the cause is probably elsewhere.
- Next suspect: sampling through Tinker's OpenAI-compatible endpoint (what the official harness uses) behaves
  differently from the Tinker SamplingClient we use locally (default sampling params, stop handling, how cut-off
  or malformed replies come back). Test: run a few val40 problems end-to-end through the endpoint
  (scripts/probe_oai.py has the request format) with rl-v6-s10 at 0.6 and compare with local.
- Do not submit more RL checkpoints until the local/leaderboard gap is explained.

# Overnight status (Sun Nov 15, ~5 AM PT) - SUPERSEDED, see above

**SUBMIT FIRST: rl-v6-s10, Thinking off, max output tokens 8192** - 40/80 local (val40 20, val40b 20) vs sft-v1 29/80.
At 16384 it scored 41/80 (val40 18, val40b 23) - a wash; 16384 is an optional second submission.
`tinker://5f89d1cd-51c2-5fac-a082-358ba704b986:train:0/sampler_weights/rl-v6-s10`
(rl-v6 = RL from rl-v3-s5 with turn-level credit: malformed/cut-off turns masked from the episode advantage and
trained with a fixed -0.5 advantage; `--bad-advantage 0.5`. rl-v6-s15 collapsed to 10/40 - every RL run helps for ~5 steps, then malformed replies take over.)

Other candidates (Thinking off, max output tokens 8192; best score counts):
1. rl-v5-s10 - 36/80 local, fewest malformed-reply stops: `tinker://4a688c14-bd2f-5ca6-a3b6-a03c4ed9a3dd:train:0/sampler_weights/rl-v5-s10`
2. rl-v3-s5 - 35/80 local: `tinker://13875b12-c1d1-5d43-8407-08704d731dd2:train:0/sampler_weights/rl-v3-s5`

Local val40 under corrected official rules (parse errors get the retry prompt; 3 in a row ends the run):

| checkpoint | val40 solved | val40b solved | leaderboard |
| --- | --- | --- | --- |
| sft-v1 | 13 | 16 | 29.11 |
| rl-v3-s5 | **18** | **17** (total 35/80 vs sft-v1 29/80) | - |
| rl-v3-s10 | 15 (21 malformed-reply stops) | - | - |
| rl-v5-s10 (rl-v3-s5 + 5 steps, parse penalty 0.25, lr 2e-5) | 19 | 17 (total 36/80) | - |
| **rl-v6-s10** (rl-v3-s5 + 5 steps, turn-level negative advantage on bad turns) | **20** | **20** (total **40/80**) | - |
| rl-v6-s15 (5 more steps) | 10 (21 malformed-reply stops - collapsed) | - | - |
| rl-v8-s10 (rl-v6 recipe replicated on rl2 problems) | 17 | 16 (total 33/80) | - |

Caveat: the rl-v6 recipe replicated on other problems (rl-v8) gave 33/80, so part of rl-v6-s10's 40/80 is likely
favorable noise; its true gain over sft-v1 (29/80) is probably +4 to +11 of 80. Still the best measured checkpoint.
Second-choice submission: rl-v3-s5 (35/80) or rl-v5-s10 (36/80).
| sft-v3 (1 epoch, 253 transcripts from base) | 8 | - | - |
| rl-v2-s15 (continued rl-v1) | 7 | - | - |
| rl-v1-s5 | 14 (old rules) | - | 22.11 |
| sft-v2 | 10 (old rules) | - | 17.90 |

Lessons:
- rl-v1 learned a reward hack: ending a turn early inside an unclosed <tool_call> (no penalty in the old env).
  The official harness retries such replies 3 times then stops -> hurt the leaderboard (22.11). Fixed in cp_env.py
  (OfficialEnv._structural_parse_error_step) and penalized in rl_train.py.
- rl-v3 = RL from sft-v1 with the fixed env. Malformed replies crept up again after step 6 (0.1 -> 0.78/episode),
  so rl-v4 continues from rl-v3-s10 with --parse-penalty 0.25.
- SFT from base on the converted official-format data underperforms sft-v1 (sft-v2 10/40, sft-v3 8/40).

# Update (Sun Nov 15, ~3 AM PT)

- sft-v2 (2 epochs on 192 official-format transcripts) scored **17.90** on the leaderboard vs sft-v1 29.11. Likely overfit
  (train loss ~0.01); it loops more. Keep sft-v1 as the base; train later SFT runs for ~1 epoch.
- Local env now follows the official episode rules (`make_env(official_rules=True)`, default): cut-off turns are kept
  and count as turns, only EXIT ends a run, malformed calls get the retry prompt, the last saved submission is always
  graded. val40 under these rules (40 turns, 8192 tokens): sft-v1 14/40 solved, sft-v2 10/40 - same order as the leaderboard.
  The leaderboard tracks full solves (~0.75x local solve rate), not partial credit.
- Running: collection `collect4-sft-v1` (240 problems 1800-2300, extra "short steps / submit brute force early"
  instruction via `--extra-instruction`; train WITHOUT it = prompt distillation) and RL `scripts/rl_train.py`
  (`rl-v1`, from sft-v1 state, data/rl1.jsonl, reward = full solve + 0.25 partial - truncation/turn penalties,
  checkpoints every 5 steps in checkpoints.log).

# Update (Sat Nov 14, ~11:45 PM PT)

The official harness was published (github.com/vals-ai/hackathon-post-training-agent). Our guessed
harness was wrong in several ways; `src/cp_env.py` now mirrors the real one:
- no system prompt; the instructions + statement are one user message (INSTRUCTIONS_PROMPT)
- tools `cpp_executor(cpp_code, stdin)` and `submission(cpp_code)` (not run/submit, code/input)
- JSON tool outputs: {"exit_code","stdout","stderr"} and {"saved","samples","submissions_remaining"}
- 100 turns, 50 submissions, 10 s run timeout, default max output 16384 tokens, EXIT ends the run
- graded with partial credit per hidden test (eval_local now reports `tests` = partial credit)
- Tinker is called via its OpenAI-compatible endpoint; thinking off = reasoning_effort false

`src/official_format.py` converts old transcripts. `scripts/export_sft_data.py` now writes
`sft_data/successes_official.jsonl` (192 transcripts incl. sweep-think runs with thinking stripped).
sft-v2 is trained on that file (2 epochs, batch 16) - see checkpoints.log.

# Where we left off (Sat Nov 14, ~6:40 PM PT)

## Status
- Leaderboard best: **sft-v1 = 29.11** (base Qwen3.5-9B was 19.15). Settings: Thinking **off**, max output tokens **8192**.
- sft-v1 checkpoint: `tinker://729207a1-d9f0-5240-bbe6-bae55b974690:train:0/sampler_weights/sft-v1`
- Local val40 (40 unused train problems rated 1800-2300): base 4/40, sft-v1 9/40.
- Clean training data: `sft_data/successes.jsonl` = 172 transcripts (trimmed, comment essays stripped).
- **sft-v2 training was interrupted** at step 13/138 (Tinker connection timeouts on venue Wi-Fi). Not saved.
- Collection 3 (sft-v1 on 300 problems rated 1500-1900) was ~70/300 done when stopped; its finished transcripts are saved.

## Resume: train sft-v2 and evaluate it
```powershell
.venv\Scripts\python scripts\sft_train.py --model Qwen/Qwen3.5-9B --renderer qwen3_5_disable_thinking --transcripts sft_data\successes.jsonl --name sft-v2 --epochs 2 --batch-size 16
.venv\Scripts\python scripts\make_subset.py eval_sets\val40_ids.txt data\val40.jsonl   # only if data\val40.jsonl is missing
.venv\Scripts\python scripts\eval_local.py --model Qwen/Qwen3.5-9B --checkpoint <sft-v2 tinker:// path> --renderer qwen3_5_disable_thinking --data data\val40.jsonl --n 40 --concurrency 10 --max-tokens 8192 --max-turns 20 --name val40-sft-v2
```
Submit sft-v2 (Thinking off, 8192) if it beats 9/40 on val40.

## Next ideas
1. Finish collection 3 (problems in `eval_sets\collect3_ids.txt`) with the best checkpoint; re-export; train sft-v3 from base.
2. Teacher data on harder problems (Qwen3.5-397B, thinking off) - see the Teammate Work Plans doc.
3. RL with the judge reward to cut token-limit failures.

Docs: status https://claude.ai/artifact/2butzbcPyqt3EFWKUFPqYQ · teammate plans https://claude.ai/artifact/5zZCGVUPkiKMPPNMdiKPR3
Deadline: Sun Nov 15, 2 PM PT. Keep checkpoints alive past 3 PM.
