# English → Bash with Qwen2.5-0.5B (LoRA fine-tuning)

Fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on the [NL2Bash](https://huggingface.co/datasets/liontech/NL2Bash) dataset so it turns an English request into a single Linux bash command. The project also records systems measurements (throughput, memory, MFU) on a Google Colab T4.

The full lab notebook (every decision and number, in order) is [progress.md](progress.md).

## Status

This project is preparing an ICIT 2027 paper on low-cost LoRA fine-tuning for natural-language-to-bash translation. Current work is setting up execution-based evaluation with InterCode-ALFA (`icalfa`).

## Project layout

```
Config.py                     every setting (paths, LoRA, training, eval, sweep)
dataset/data.py               load NL2Bash, drop rows over 88 tokens, stratified val split, prompt/completion format
dataset/analyze.py            train vs test length / pipe distribution
Model/model.py                load base model, attach LoRA, load trained adapter
training/train.py             LoRA SFT training (TRL SFTTrainer), eval + keep best checkpoint
training/sysstats.py          per-step timing / memory callback + MFU summary
Experiments/evaluate.py       base vs tuned on the 300-question test split
Experiments/sweep.py          batch-size vs throughput/memory sweep
Experiments/plots.py          JSON results -> PNG charts
Experiments/results/          shared results: baseline notes, batch-size sweep
Experiments/runs/<run>/       per-run results: eval, training stats, plots
Adapter/<run>/                per-run trained LoRA adapter (local only, git-ignored)
progress.md                   lab notebook
```

Runs are named `run<N>_bs<batch>_r<rank>_ep<epochs>`. Adapter weights are not in git (kept locally / on Drive):

| Run | Adapter | Results |
|---|---|---|
| 1 | `Adapter/run1_bs32_r16_ep1/` | [Experiments/runs/run1_bs32_r16_ep1/](Experiments/runs/run1_bs32_r16_ep1/) |
| 2 | `Adapter/run2_bs64_r32_ep2/` | [Experiments/runs/run2_bs64_r32_ep2/](Experiments/runs/run2_bs64_r32_ep2/) |

## How to run

Run everything from the project root (it needs a CUDA GPU). Training and evaluation write to `Adapter/lora-nl2bash/` and `Experiments/results/` under `NL2BASH_OUT` (default: the project root); copy a finished run into `Adapter/<run>/` and `Experiments/runs/<run>/` to keep it.

```bash
pip install -r requirements.txt
python -m training.train            # train (add --resume after a disconnect)
python -m Experiments.evaluate      # writes Experiments/results/eval.json
python -m Experiments.sweep         # writes Experiments/results/sweep.json
python -m Experiments.plots         # writes Experiments/results/plots/*.png
```

On Colab: `export NL2BASH_OUT=/content/drive/MyDrive/nl2bash-out` so outputs survive a disconnect.

## Saved results

| File | What it contains |
|---|---|
| `Experiments/results/initial_testing_results.txt` | Token-length percentiles (why the cutoff is 88), base-model sample predictions, baseline accuracy, LoRA notes |
| `Experiments/results/sweep.json` | Batch-size sweep (32 to 256) |
| `Experiments/runs/<run>/eval.json` | Before/after accuracy by difficulty (run 2's also holds all 300 base and tuned predictions) |
| `Experiments/runs/run1_.../preds.json` | Run 1: all 300 test predictions, base and tuned |
| `Experiments/runs/run1_.../full_stats.json`, `run2_.../train_stats.json` | Time and peak memory for every step, plus the trainer log (loss, grad norm, lr, token accuracy every 25 steps; run 2 also validation loss) |
| `Experiments/runs/run2_.../eval.log` | Console output of the run 2 evaluation |
| `Experiments/runs/<run>/plots/` | Loss curve, step time, before/after charts |

## Results so far (surface metrics, 300 test questions)

| Model | Exact match | Same command |
|---|---|---|
| Base Qwen2.5-0.5B-Instruct | 8.7% | 46.3% |
| Run 1 (LoRA r16, 1 epoch, bs32) | 10.7% | 68.3% |
| Run 2 (LoRA r32, 2 epochs, bs64) | 11.7% | 64.3% |

Surface metrics under-count correct commands (a valid alternative command scores as wrong), so an execution-based evaluator is being added.

Greedy decoding on the 300-question test split (100 easy / 100 medium / 100 hard), two reference commands per question. "Same cmd" = the first command name matches a reference.

| | Base model | Run 1 | Run 2 |
|---|---|---|---|
| LoRA | – | r=16, alpha=32 (scale 2), 5 matrices, 4.4M params | r=32, alpha=96 (scale 3), 7 matrices, 17.6M params |
| Training | – | 1 epoch, batch 32, 16.4 min | 2 epochs, batch 64, 5% val split, best checkpoint by val loss, 42.2 min |
| Exact match (all) | 8.7% | 10.7% | 11.7% |
| Same cmd (all) | 46.3% | 68.3% | 64.3% |
| Same cmd (hard) | 53.0% | 79.0% | 71.0% |
| Fixed / broken vs base (exact) | – | 20 / 14 | 23 / 14 |
| Inference, 300 Qs | 15.2 s | 19.9 s | 21.0 s |

**Run 2 is not clearly better than run 1.** 4x the trainable parameters, a higher LoRA scale and a second epoch moved exact match +1 point (0.6 SE) and same-cmd −4 points (1.5 SE). Capacity and epochs are probably not the bottleneck.

## Evaluation plan

- **Execution-based evaluation** with InterCode-ALFA (`icalfa`): run predicted and reference commands in sandboxed environments instead of comparing strings.
- **Functional-equivalence heuristic** from Westenfelder et al. (NAACL 2025) to decide whether a predicted command is equivalent to the reference.
- **Replacement judge:** the heuristic's original GPT-4-0613 judge was retired by OpenAI on 2026-10-23, so a replacement judge is needed.
- **Judge validation first:** the replacement will be validated on the authors' 600 equivalent/non-equivalent command pairs before it is used on this project's results.

## Run 1 — LoRA SFT, r=16, 1 epoch

**Setup:** LoRA r=16 / alpha=32 on **5** projection matrices (`q, k, v, o, gate`): 4.37M trainable params, ~0.9%. 1 epoch (1,258 steps) over 40,249 NL2Bash pairs (rows over 88 tokens dropped, 0.96%), batch 32, lr 2e-4 cosine, fp16, Google Colab T4.

> **Note:** `Config.py` was meant to target all 7 matrices. Run 1 had a missing comma (`"up_proj" "down_proj"` became the single name `up_projdown_proj`), so the MLP `up_proj` and `down_proj` got no adapter (visible in run 1's `adapter_config.json`). Fixed for run 2.

**Training:** loss fell from 1.68 (step 25) to 1.06 (step 1250); the mean over the run was 1.13. Token accuracy rose from 0.67 to 0.78. The run took 983 s (16.4 min) at 40.9 samples/s.

![Run 1 before vs after](Experiments/runs/run1_bs32_r16_ep1/plots/before_after.png)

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

## Run 2 — r=32, scale 3, all 7 matrices, 2 epochs, validation split

**Setup:** LoRA r=32 / alpha=96 (scale 3) on all **7** matrices (`q, k, v, o, gate, up, down`): 17.6M trainable params (4x run 1). Batch 64, 2 epochs (1,196 steps), lr 2e-4 cosine, fp16. A 5% validation split, stratified by bash-command length (seed 42), was held out. Validation loss was measured every 315 steps and the checkpoint with the lowest validation loss was kept.

**Changes vs run 1:** batch 32→64, rank 16→32, scale 2→3, matrices 5→7, epochs 1→2, 5% less training data. All changed at once, so the difference between runs can't be attributed to any one of them.

**Training:** 2,529 s (42.2 min). Validation loss fell 1.168 → 1.054 → 0.992 → 0.980, so the best checkpoint was the final step (1196). Best-checkpoint selection made no difference this time.

![Run 2 loss curve](Experiments/runs/run2_bs64_r32_ep2/plots/loss_curve.png)

- **Epoch 2 mostly memorizes.** Train loss drops sharply at the epoch boundary (0.918 at step 600 → 0.741 at step 625), then stays flat at ~0.65–0.70. Over the same epoch, validation loss only improved 1.054 → 0.980. That leaves a train/val gap of 0.65 vs 0.98.

![Run 2 before vs after](Experiments/runs/run2_bs64_r32_ep2/plots/before_after.png)

| Difficulty | Exact match (before -> after) | Same command name (before -> after) |
|---|---|---|
| Easy | 21.0% -> 22.0% | 39.0% -> 50.0% |
| Medium | 5.0% -> 10.0% | 47.0% -> 72.0% |
| Hard | 0.0% -> 3.0% | 53.0% -> 71.0% |
| **All** | **8.7% -> 11.7%** | **46.3% -> 64.3%** |

Exact match: 23 answers fixed, 14 broken. Tuned inference took 21.0 s for 300 questions.

**Manual review:** I reviewed 30 run-2 answers where the tool was right but the command wasn't an exact match (10 per difficulty).

| Difficulty | OK | Close | Wrong |
|---|---|---|---|
| Easy | 5 | 3 | 2 |
| Medium | 0 | 4 | 6 |
| Hard | 0 | 4 | 6 |

- **Estimated true accuracy:** roughly easy ~36–42%, medium ~10–22%, hard ~3–17%.
- **Run 1 vs run 2 on the same 30 questions:**
  - Run 1: 6 OK / 6 close / 18 wrong. Run 2: 5 OK / 11 close / 14 wrong.
  - Head-to-head: run 2 better on 6, run 1 better on 4, tie on 20.
  - Run 2 gets the task structure closer (e.g. counts lines, not files). Run 1 copies details more precisely (filenames like `hello-COPY`, `openssl version`, `-perm 1553`).
  - The sample is small and biased, since it was selected from run 2's answers.
- **Takeaway:** capacity and epochs are likely not the bottleneck. Suspects:
  - **Base-model knowledge:** at 0.5B, LoRA adds behaviour more than knowledge.
  - **Data quality** of the training pairs.
  - **A too-coarse metric:** exact match and same-cmd can't tell a valid alternative command from a wrong one.

## Systems measurements

![Throughput vs batch size](Experiments/results/plots/sweep_throughput.png)
![Memory vs batch size](Experiments/results/plots/sweep_memory.png)

Batch-size sweep (run-1 LoRA config, r=16 on 5 matrices):

| Batch | sec/step | samples/s | real tokens/s | peak VRAM | MFU (approx) | est. epoch |
|---|---|---|---|---|---|---|
| 32 | 0.730 | 43.8 | 2,761 | 1.57 GB | 8.4% | 15.3 min |
| 64 | 1.513 | 42.3 | 2,665 | 2.08 GB | 8.1% | 15.9 min |
| 128 | 3.174 | 40.3 | 2,540 | 3.09 GB | 7.7% | 16.7 min |
| 256 | 6.885 | 37.2 | 2,342 | 5.11 GB | 7.1% | 18.1 min |

Run 2 (batch 64, r=32 on 7 matrices) measured 2.035 s/step, 31.5 samples/s, 1,982 tokens/s, 2.58 GB peak, MFU ~6%, 20.3 min per epoch.

- **Bigger batches did not increase throughput.** Step time grows linearly with batch size (fitted fixed overhead ~0), so the GPU is already saturated at batch 32. The hypothesis that training was launch-overhead-bound was disproved.
- **Throughput falls slightly as batch grows.** Leading hypothesis: each batch is padded to its longest row, and larger batches are more likely to contain a long row. Not yet tested (next: length-grouped batching).
- **The larger adapter is ~35% slower per step:** 2.035 s vs 1.513 s at batch 64. Rank 32 plus adapters on the wide MLP `up`/`down` matrices is the likely cause. This is not isolated yet.
- **MFU is low (~6–8%) while the GPU is busy.** Candidates to profile: gradient checkpointing recompute, padding, thin LoRA matmuls, the 152K-vocabulary softmax, T4 thermal throttling.
- **Inference:** 300 questions take 15.2 s for the base model, 19.9 s with the run-1 adapter (+31%) and 21.0 s with the run-2 adapter (+38%). All of these use the unmerged adapter. Merging it (`merge_and_unload`) should remove the extra cost; not yet measured.
- **First-step warm-up:** step 1 takes 4.7–7.7 s vs ~0.7–2 s steady (one-time CUDA/allocator setup), so timings skip the first 10 steps.

MFU = 4 x N x tokens/s / 65 TFLOPS (T4 fp16 peak). 4N per token assumes LoRA backward skips frozen-weight gradients. It ignores attention FLOPs and padding, so treat it as a ballpark number.

## Next steps
- **Execution-based evaluation:** run gold and predicted commands in identical fresh sandbox directories and compare outputs. This also becomes the GRPO reward.
- **Seed-noise check:** repeat a run with another seed to measure run-to-run variance.
- **Single-change ablations,** plus a swap to Qwen2.5-Coder.
- **Paired significance test** (McNemar) for run vs run and before vs after.
- **Merge the adapter** and measure inference speed.
- **Stage 2:** DPO with safe vs destructive command pairs.
- **Stage 3:** GRPO with an execution-based reward.
- **Stage 4:** profiler breakdown, length-grouped batching.

## Citation of prior work

Westenfelder et al., "LLM-Supported Natural Language to Bash Translation", NAACL 2025. https://aclanthology.org/2025.naacl-long.555/
