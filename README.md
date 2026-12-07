# English → Bash with Qwen2.5-0.5B (LoRA fine-tuning)

Fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on the [NL2Bash](https://huggingface.co/datasets/liontech/NL2Bash) dataset so it turns an English request into a single Linux bash command. The project also records systems measurements (throughput, memory, MFU) on a Google Colab T4.

## Project layout

```
Config.py                     every setting (paths, LoRA, training, eval, sweep)
dataset/data.py               load NL2Bash, drop rows over 88 tokens, prompt/completion format
Model/model.py                load base model, attach LoRA, load trained adapter
training/train.py             LoRA SFT training (TRL SFTTrainer)
training/sysstats.py          per-step timing / memory callback + MFU summary
Experiments/evaluate.py       base vs tuned on the 300-question test split
Experiments/sweep.py          batch-size vs throughput/memory sweep
Experiments/plots.py          JSON results -> PNG charts
Experiments/results/          all saved results (see below)
Adapter/lora-nl2bash/         final trained LoRA adapter (safetensors)
```

## How to run

Run everything from the project root (it needs a CUDA GPU):

```bash
pip install -r requirements.txt
python -m training.train            # train (add --resume after a disconnect)
python -m Experiments.evaluate      # writes Experiments/results/eval.json
python -m Experiments.sweep         # writes Experiments/results/sweep.json
python -m Experiments.plots         # writes Experiments/results/plots/*.png
```

## Saved results

| File | What it contains |
|---|---|
| `Experiments/results/initial_testing_results.txt` | Token-length percentiles (why the cutoff is 88), base-model sample predictions, baseline accuracy, LoRA notes |
| `Experiments/results/full_stats.json` | Training run: time and peak memory for every step, plus the trainer log (loss, grad norm, lr, token accuracy every 25 steps) |
| `Experiments/results/preds.json` | All 300 test predictions from the base model and the tuned model |
| `Experiments/results/eval.json` | Before/after accuracy by difficulty |
| `Experiments/results/sweep.json` | Batch-size sweep (32 to 256) |
| `Experiments/results/plots/` | Charts used below |

## Results (Stage 1: LoRA SFT)

**Setup:** Qwen2.5-0.5B-Instruct, LoRA r=16 / alpha=32 on **5** projection matrices (`q, k, v, o, gate`): 4.37M trainable params, ~0.9%. 1 epoch (1,258 steps) over 40,249 NL2Bash pairs (rows over 88 tokens dropped, 0.96%), batch 32, lr 2e-4 cosine, fp16, Google Colab T4. Evaluated with greedy decoding on the 300-question test split (100 easy / 100 medium / 100 hard), with two reference commands per question.

> **Note:** `Config.py` was meant to target all 7 matrices. The run that produced these results had a missing comma (`"up_proj" "down_proj"` became the single name `up_projdown_proj`), so the MLP `up_proj` and `down_proj` got no adapter. You can see this in `Adapter/lora-nl2bash/adapter_config.json`. The comma is fixed now, so retraining gives the intended 7-matrix adapter (~8.8M params) and the results may differ.

**Training:** loss fell from 1.68 (step 25) to 1.06 (step 1250); the mean over the run was 1.13. Token accuracy rose from 0.67 to 0.78. The run took 983 s (16.4 min) at 40.9 samples/s.

### Accuracy: before vs after

![Before vs after](Experiments/results/plots/before_after.png)

| Difficulty | Exact match (before -> after) | Same command name (before -> after) |
|---|---|---|
| Easy | 21.0% -> 21.0% | 39.0% -> 51.0% |
| Medium | 5.0% -> 9.0% | 47.0% -> 75.0% |
| Hard | 0.0% -> 2.0% | 53.0% -> 79.0% |
| **All** | **8.7% -> 10.7%** | **46.3% -> 68.3%** |

What this does and does not show:
- **Tool choice improved clearly:** +22 points on "same command name" (about 8 standard errors at n=300).
- **Exact match did not clearly improve:** +2 points = 6 questions, about 1 standard error. 20 answers were fixed and 14 were broken.
- **The lenient metric overstates progress.** I manually reviewed 8 cases where the tool was right but the command wasn't an exact match. Only 2 were valid commands in a different style. 5 were wrong (e.g. `env | sort -R | head -n 1` for "list all environment variables"), and some were destructive (`history -c` for "show history", `rm -rf` for an empty directory).
- **Conclusion:** the true accuracy is unknown until commands are scored by execution. That is the next evaluation milestone, and the destructive answers motivate Stage 2 (DPO with safe-vs-unsafe preference pairs).

### Systems measurements

![Throughput vs batch size](Experiments/results/plots/sweep_throughput.png)
![Memory vs batch size](Experiments/results/plots/sweep_memory.png)

| Batch | sec/step | samples/s | real tokens/s | peak VRAM | MFU (approx) | est. epoch |
|---|---|---|---|---|---|---|
| 32 | 0.730 | 43.8 | 2,761 | 1.57 GB | 8.4% | 15.3 min |
| 64 | 1.513 | 42.3 | 2,665 | 2.08 GB | 8.1% | 15.9 min |
| 128 | 3.174 | 40.3 | 2,540 | 3.09 GB | 7.7% | 16.7 min |
| 256 | 6.885 | 37.2 | 2,342 | 5.11 GB | 7.1% | 18.1 min |

- **Bigger batches did not increase throughput.** Step time grows linearly with batch size (fitted fixed overhead ~0), so the GPU is already saturated at batch 32. The hypothesis that training was launch-overhead-bound was disproved.
- **Throughput falls slightly as batch grows.** Leading hypothesis: each batch is padded to its longest row, and larger batches are more likely to contain a long row. Not yet tested (next: length-grouped batching).
- **MFU is low (~8%) while the GPU is busy.** Candidates to profile: gradient checkpointing recompute, padding, thin rank-16 LoRA matmuls, the 152K-vocabulary softmax, T4 thermal throttling.
- **Inference:** 300 questions take 15.2 s for the base model and 19.9 s with the unmerged adapter (+31%). Merging the adapter (`merge_and_unload`) should remove the extra cost; not yet measured.
- First training step took 4.7 s vs 0.72 s steady (one-time CUDA/allocator setup), so timings skip the first 10 steps.

MFU = 4 x N x tokens/s / 65 TFLOPS (T4 fp16 peak). 4N per token assumes LoRA backward skips frozen-weight gradients. It ignores attention FLOPs and padding, so treat it as a ballpark number.

### Next steps
- Retrain with all 7 LoRA target matrices (typo now fixed) and compare
- Execution-based evaluation (run commands in a sandbox, compare outputs)
- Paired significance test (McNemar) for before/after
- Stage 2: DPO with safe vs destructive command pairs
- Stage 3: GRPO with an execution-based reward
- Stage 4: profiler breakdown, length-grouped batching, merged-adapter inference speed
