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
