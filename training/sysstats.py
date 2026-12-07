# training/sysstats.py — per-step stopwatch + throughput / memory / MFU summary.

import time, math
import numpy as np
import torch
from transformers import TrainerCallback
from Config import SKIP_STEPS, T4_PEAK_FLOPS


class SysStats(TrainerCallback):
    """Records wall time and peak GPU memory for every training step."""

    def __init__(self):
        self.rows = []

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()            # GPU is async: wait so timing is real
        self.t0 = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.rows.append({"step": state.global_step,
                          "sec": time.perf_counter() - self.t0,
                          "mem_gb": torch.cuda.max_memory_allocated() / 1e9})


def summarize(rows, batch_size, avg_tokens, n_train, n_params):
    """Turn raw step times into MLSys numbers."""
    secs = np.array([r["sec"] for r in rows])
    steady = secs[SKIP_STEPS:] if len(secs) > SKIP_STEPS else secs
    sps = float(steady.mean())
    tok_s = batch_size * avg_tokens / sps
    return {
        "batch_size":   batch_size,
        "sec_per_step": round(sps, 3),
        "std":          round(float(steady.std()), 3),
        "samples_s":    round(batch_size / sps, 1),
        "tokens_s":     round(tok_s),
        "peak_mem_gb":  round(max(r["mem_gb"] for r in rows), 2),
        "mfu":          round(4 * n_params * tok_s / T4_PEAK_FLOPS, 3),   # LoRA ≈ 4N FLOPs/token
        "epoch_min":    round(math.ceil(n_train / batch_size) * sps / 60, 1),
    }