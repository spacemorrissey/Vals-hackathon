# Vals Hackathon: Lessons Learned & Next-Time Strategy

Nov 15, 2026 · team Spaceman · live version: https://claude.ai/artifact/2UuPTcJDpPTV4HFLZGhu5t

## Summary

Our best leaderboard score stayed at **29.11 (sft-v1)**, set Saturday at 5:45 PM, up from 19.15 for the base Qwen3.5-9B. Nothing we trained after it beat it, including 6 RL checkpoints and 6 SFT variants. In the final averaged reruns, sft-v1 placed 5th of 11 with 28.29.

The main lesson: **build a local eval that matches the official scoring before optimizing anything.** Our local harness matched the official one only by 11 AM Sunday. Once it did, it explained in an hour why every RL checkpoint had scored 20 or below on the leaderboard.

## Final results

**We finished 5th of 11 with 28.29, 5.97 points behind 1st.** Vals reran each team's chosen final several times after the close and ranked on the average. Our sft-v1 averaged 28.29 against its single 29.11. Most leaders' best single scores fell by 6 to 14 points:

| Rank | Team | Final (average of reruns) | Best single score before close | Duration per test |
| --- | --- | --- | --- | --- |
| 1 | PITA | 34.26 | 40.79 | 20m48s |
| 2 | chicken tenderloins | 32.14 | 46.33 | 5m37s |
| 3 | JacksonDance | 30.31 | - | 9m41s |
| 4 | WhoCreatedThisTeamAndWhy | 29.86 | 32.57 | 9m08s |
| **5** | **Spaceman** | **28.29** | **29.11** | **6m31s** |
| 6 | REVAL | 28.21 | 38.67 | 11m06s |
| 7 | Axe | 26.55 | 39.92 | 18m47s |
| 8 | Dark Side of the Moon | 24.90 | - | 12m57s |
| 9 | Jenish | 24.19 | - | 17m31s |
| 10 | HillClimb | 22.93 | - | 27m00s |
| 11 | rusix7 | 19.15 | - | 17m56s |

What this changes:

- **Much of the leaders' lead was luck.** chicken tenderloins' 46.33 came from 33 submissions; its average was 32.14. The true top-to-5th gap was about 6 points, not 17.
- **sft-v1 was a solid model.** It held its score on rerun better than any leader, and it ran faster per test than everyone except chicken tenderloins (6m31s).
- **The lesson still holds, and is sharper:** with averaged reruns, the win goes to a model that is reliably good. A matched local eval and averaging over runs are exactly how to find one.

Best single scores are from the Slack leaderboard posts; "-" = not seen.

## Timeline

We tried 12 trained checkpoints over about 20 hours; the first SFT run remained the best. Newest first:

| When (PT) | What we did | Result |
| --- | --- | --- |
| Sun 1:30 PM | Teammate's Wide1800 SFT (human + Qwen3.5-397B solutions) | 5/60 vs base 19/60: learned EXIT/submit, wrote worse code |
| Sun 1:05 PM | Resubmitted sft-v1 at temperature 0.6 | **20.35** |
| Sun 12:30 PM | sft-v5b: sft-v1's original pipeline, 240 transcripts incl. sft-v1's own successes | 35/80 locally vs sft-v1 41/80 |
| Sun 11:30 AM | sft-v4a/b: same data in the converted official format | 11/40 and 15/40 vs 18/40: the format conversion hurts |
| Sun 10:45 AM | sft-v1 resubmitted with 16384 max tokens | **16.23** on the leaderboard (same weights as 29.11) |
| Sun 10:00 AM | Built a local copy of the official harness loop | First local eval that ranks like the leaderboard |
| Sun 5 to 9 AM | Submitted RL checkpoints rl-v1, rl-v3, rl-v6 | 7.30 to 22.11, despite 35 to 40/80 locally |
| Sun 12 to 5 AM | RL runs v1 to v8 against our local env | Each helped about 5 steps, then collapsed into malformed replies |
| Sun 3 AM | sft-v2: 192 converted transcripts, 2 epochs | **17.90** (we blamed overfitting) |
| Sat 7:30 PM | Organizers published the official harness | Our guessed harness differed in tools, prompt and rules |
| Sat 5:45 PM | sft-v1: 78 base-model successes, 2 epochs, LoRA rank 32 | **29.11**, 2nd place at the time |
| Sat afternoon | Built a guessed harness, judge and SFT pipeline | Base Qwen3.5-9B scored 19.15 |

## What went wrong and why

Five problems, in order of cost:

1. **Our local eval did not match the official scoring.** RL learned to end replies inside an unclosed `<tool_call>`. In the official harness, Tinker's streaming endpoint returns that as plain text, the harness gives no feedback, and the model degenerates into `<tool` fragments until it hits 100 turns. Our env sent a "malformed, retry" prompt instead, which hid the failure. So RL improved a local score (up to 40/80) that did not carry over.
2. **Self-distillation added little new knowledge.** Most of our data was the 9B model's own successes, skewed to problems it could already solve. Tripling it (sft-v5b, 240 transcripts) gave no gain over sft-v1's 78.
3. **A hidden format regression.** Converting transcripts to the official tool format made training worse: the same data scored 11/40 converted vs 18/40 original. We blamed overfitting for sft-v2 and lost a day of signal.
4. **Noise.** The same sft-v1 weights scored 29.11 and 16.23. Our 40-problem sets carry about ±3 problems of noise. We read rl-v6's 40/80 as a win when it was partly luck.
5. **Lost time on infrastructure.** Venue Wi-Fi timeouts killed a training run. Modal sandboxes died silently after their 1-hour timeout, which zeroed one eval. We built a guessed harness, then rebuilt it on Windows. We also stepped away overnight with runs going.

## What worked

- **A fast first SFT run.** Rejection-sampled base-model successes, thinking off, about 15 minutes of training, took us from 19.15 to 29.11 and 2nd place by Saturday evening.
- **Running the real harness code locally.** We ran the official `model_library` Agent and `run.py` hooks, with code execution on our own judge. That replica matched the leaderboard ranking, and a 40-problem eval took about 20 minutes without using a submission.
- **Reading raw transcripts.** Every breakthrough came from reading what the model actually emitted (`<tool` fragments, empty cut-off replies), not from aggregate scores.
- **Controlled A/B runs.** Training the same data in two formats (sft-v4a vs sft-v1) isolated the format regression in one step.
- **Rules compliance.** All training data came from Qwen models or human solutions; no OpenAI or Anthropic outputs.

## What the leaders likely did differently

These are educated guesses; we did not see their code. Leaders reached 41 to 46 against our 29.11, and chicken tenderloins made 30+ submissions to our 10.

- **They used the leaderboard as the eval.** At 4 submissions an hour, one at a time, a steady queue reaches 30+. Runs vary by about 13 points, so many submissions show which settings are really best. Note: the final ranking reruns the chosen (or best-scored) submission once after the close, so a lucky draw alone does not win; the rerun regresses toward the model's true level.
- **Fast scoring runs.** A low *Max turns* setting (which we never tried) cuts off looping runs early, and a model that submits early loses nothing because the last saved submission is graded. Runs finish in about 10 minutes instead of 30, so the queue never waits. Fewer turns is also the tie-breaker.
- **Distillation from a strong open teacher.** Traces from Qwen3.5-397B, DeepSeek or Kimi, or public open-model reasoning datasets, add problem-solving knowledge that self-distillation cannot.
- **Training for harness behavior.** Always close the tool call, submit early, then say EXIT. Many of our lost points were loops and cut-off replies on problems the model could otherwise solve.
- **The real harness from day one.** It was public from Saturday 7:30 PM. Running it as-is on Linux avoids the replica work we did.

## Strategy for next time

Spend the first 3 hours matching the scorer, then keep a submission scoring at all times.

![Next-time plan: 4 phases, 3 gates](lessons_learned_plan.png)

Each gate is checked on a local eval that has already been shown to rank like the leaderboard.

Rules of thumb:

- **No optimization without a matched eval.** If local and leaderboard disagree once, stop and find out why before training more.
- **Read transcripts, not just scores.** Look at 5 raw failures from every new checkpoint before trusting its number.
- **Size evals for the noise.** Use 80+ problems and re-run the incumbent alongside each candidate; a gain under 4 of 80 is noise.
- **Change one thing at a time.** Data, format and recipe changes together hid our format regression for a day.
- **Prefer new knowledge over more of the same.** Teacher or human data first; self-distillation only to fix behaviors.
- **Make the leaderboard work for you.** Keep the queue full and use low Max turns for speed. The final is a rerun of the chosen submission, so pick the setup with the best average over several runs, not the luckiest single score.
- **Guard long-running infrastructure.** Set sandbox lifetimes longer than the event, retry failures loudly, and checkpoint training often.

## Checklist

Before the event:

- [ ] A Linux box or Docker setup that can run the organizers' harness unmodified
- [ ] Judge sandboxes with lifetimes longer than the event, plus automatic retry
- [ ] SFT and eval scripts tested end to end on a small model
- [ ] A teacher-data plan: which open model, which problem sets, rough cost
- [ ] Each teammate's API keys, compute credits and repo access working

On the day:

- [ ] Read the official harness code first; note how it handles malformed, cut-off and text-only replies
- [ ] Run base and one SFT through the official loop, submit both, and confirm the ranking agrees
- [ ] Keep a shared plan file (owners, results log, open questions) in the repo
- [ ] Re-run the incumbent next to every candidate on the same 80 problems
- [ ] Keep one submission scoring at all times; log every score with its exact settings
- [ ] Check every submission form: Thinking off, token cap, API key owner
- [ ] Freeze training 2 hours before the deadline
