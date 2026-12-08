# NL2Bash fine-tuning — progress log

Goal: teach Qwen2.5-0.5B-Instruct English -> bash. Staged: LoRA SFT -> DPO -> GRPO -> systems experiments. Measure everything.
Platform: Google Colab free T4 (15 GB). Disconnect runtime when idle (quota burns while connected).
Workflow (from run 2): code in GitHub repo, `git pull` into /content/repo via token in Colab Secrets; outputs to Drive via env var NL2BASH_OUT=/content/drive/MyDrive/nl2bash-out. Run with `python -u -m ... 2>&1 | tee <log on Drive>`. Save each run under nl2bash-out/runs/<name>.

## Setup decisions
- Dataset: liontech/NL2Bash (MIT). Two configs; load with:
  - train = load_dataset("liontech/NL2Bash", "train", split="train")  # 40,639 rows: nl, bash
  - test  = load_dataset("liontech/NL2Bash", "test",  split="train")  # 300 rows: nl, bash, bash2, difficulty (0/1/2, 100 each)
- Token lengths (Qwen tokenizer, train): nl avg 17.1 / max 372; bash avg 14.7 / max 194; nl+bash p99 = 88.
- Filter: keep nl+bash <= 88 tokens -> 40,249 rows kept (390 dropped, 0.96%).
- Chat template overhead = 32 tokens -> MAX_LEN = 120 (no truncation).
- SYSTEM = "You translate English requests into a single Linux bash command. Reply with only the command."
- Model in fp16 on T4: 494.0M params, 1.00 GB VRAM (tied embeddings: 151,936 x 896 = ~136M params = ~27% of model).
- Data format: prompt/completion (conversational) so loss is only on the assistant command + <|im_end|>.
- transformers v5 note: warmup_ratio removed -> use warmup_steps=0.03 (float < 1 = fraction).

## Length analysis (train kept vs test gold, Qwen tokens)
- train: mean 14.4, median 13, p90 27 | test: mean 15.9, median 15, p90 32 (easy median 4, medium 13.5, hard 26 -> difficulty ~ length)
- buckets 0-4: train 12.8% vs test 20.7%; 30-88: 7.0% vs 13.0%; middle similar
- pipe share: train 27.5% vs test 39.0%
- => "over-complication comes from longer/pipier train data" hypothesis DISPROVED. Decided NOT to rebalance train (would leak test distribution). Added stratified 5% validation split by bash-length bucket (seed 42).

## Baseline (untrained, greedy, 300 test Qs)
| difficulty | exact | same-cmd |
|---|---|---|
| easy | 21.0% | 39.0% |
| medium | 5.0% | 47.0% |
| hard | 0.0% | 53.0% |
| ALL | 8.7% | 46.3% |
Inference: 15.2 s for 300 Qs (batches of 50), peak 1.23 GB. Reproduced exactly via model.disable_adapter() in both runs (sanity check passed).

## Pilot + batch-size sweep (systems)
- Pilot bs32: step 1 4.74 s (setup), steady 0.722 s/step, 44.3 samples/s, ~2,790 real tok/s, peak 1.57 GB, MFU ~8.5% (approx).
| bs | sec/step | samples/s | tokens/s | mem GB | MFU | epoch min |
|---|---|---|---|---|---|---|
| 32 | 0.730 | 43.8 | 2761 | 1.57 | 8.4% | 15.3 |
| 64 | 1.513 | 42.3 | 2665 | 2.08 | 8.1% | 15.9 |
| 128 | 3.174 | 40.3 | 2540 | 3.09 | 7.7% | 16.7 |
| 256 | 6.885 | 37.2 | 2342 | 5.11 | 7.1% | 18.1 |
- Fixed per-step overhead ~0; launch-bound hypothesis disproved. Throughput decline likely padding (untested). Low-MFU suspects: grad checkpointing, padding, thin LoRA matmuls, 152K-vocab softmax, throttling.

## Run 1 — bs32, r16/a32 (scale 2), 1 epoch (notebook era)
- LoRA on 5 matrices only (q,k,v,o,gate: missing comma merged up_proj/down_proj) -> 4.37M trainable params.
- Final train loss ~1.06. Adapter: Drive nl2bash/lora-nl2bash; preds: nl2bash/preds.json.
- In repo: Experiments/runs/run1_bs32_r16_ep1/ (adapter local only: Adapter/run1_bs32_r16_ep1/, git-ignored).
| difficulty | exact | same-cmd |
|---|---|---|
| easy | 21.0% | 51.0% |
| medium | 9.0% | 75.0% |
| hard | 2.0% | 79.0% |
| ALL | 10.7% | 68.3% |
fixed 20 / broken 14; tuned inference 19.9 s (+31% vs base, unmerged LoRA).

## Run 2 — bs64, r32/a96 (scale 3), 7 matrices, 2 epochs, val split, best checkpoint by eval_loss (modular code)
- 17.6M trainable params (4x run 1). 1,196 steps, 2,529 s (42.2 min) total; 2.035 s/step, 31.5 samples/s, 1,982 tok/s, peak 2.58 GB, MFU ~6%.
  Slower than the sweep's bs64 (1.513 s/step, r16 on 5 matrices) -> bigger adapter (rank 32 + MLP up/down) likely costs ~35% per step.
- Val loss (every 315 steps): 1.168 -> 1.054 -> 0.992 -> 0.980; best = final step 1196 (so best-checkpoint selection changed nothing).
- Train loss drops sharply at the epoch boundary (step 600: 0.918 -> step 625: 0.741), then flat ~0.65-0.70; val only 1.054 -> 0.980 over epoch 2.
  -> epoch 2 is mostly memorizing seen pairs (train/val gap 0.65 vs 0.98).
- In repo: Experiments/runs/run2_bs64_r32_ep2/ (adapter local only: Adapter/run2_bs64_r32_ep2/, git-ignored) (eval.json has preds, train_stats.json, eval.log, plots/).
| difficulty | exact | same-cmd |
|---|---|---|
| easy | 22.0% | 50.0% |
| medium | 10.0% | 72.0% |
| hard | 3.0% | 71.0% |
| ALL | 11.7% | 64.3% |
fixed 23 / broken 14; tuned inference 21.0 s.
- vs run 1: exact +1 pt (0.6 SE), same-cmd -4 pts (1.5 SE), hard same-cmd -8 (1.9 SE) -> no clear difference. Many settings changed at once (batch 32->64, rank 16->32, scale 2->3, LoRA matrices 5->7, epochs 1->2, 5% of train held out for val), so no attribution possible. Run-to-run (seed) noise unknown.
- Manual review of 30 run-2 "right tool, not exact" cases (10/level): easy 5 OK / 3 close / 2 wrong; medium 0/4/6; hard 0/4/6. Estimated true accuracy roughly easy ~36-42%, medium ~10-22%, hard ~3-17%.
- Same 30 Qs, run 1 vs run 2: run1 6 OK/6 close/18 wrong (score 9.0) vs run2 5/11/14 (10.5); head-to-head run2 better 6, run1 better 4, tie 20. Run 2 closer on task structure (counts lines not files), run 1 more precise on copying details (hello-COPY, openssl version, -perm 1553). Sample biased (selected on run 2) and small.
- Takeaway: 4x LoRA capacity (rank x2, + MLP up/down) + higher scale + 2nd epoch didn't move results -> capacity/epochs likely not the bottleneck. Suspects: base-model knowledge (0.5B; LoRA adds behaviour more than knowledge), data quality, and a too-coarse metric.

## Next
- Execution-based evaluator (sandboxed: run gold and pred in identical fresh dirs, compare outputs) — also the future GRPO reward.
- Then: seed-noise check (repeat a run), single-change ablations, Qwen2.5-Coder swap, McNemar paired test, merge adapter, DPO for safety, profiler.
