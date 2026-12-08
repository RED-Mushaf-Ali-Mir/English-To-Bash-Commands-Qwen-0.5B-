# Experiments/sweep.py — batch-size vs throughput experiment (speed only, not learning).
# Run from the project root:   python -m Experiments.sweep

import gc, json
import torch
from trl import SFTConfig, SFTTrainer

from Config import (RESULTS_DIR, CHECKPOINT_DIR, LEARNING_RATE, FP16,
                    SWEEP_BATCH_SIZES, SWEEP_STEPS)
from dataset.data import load_splits, build_train_set
from Model.model import load_tokenizer, load_base, add_lora, base_param_count
from training.sysstats import SysStats, summarize


def main():
    tok = load_tokenizer()
    tok.padding_side = "right"
    train, _ = load_splits()
    train_pc,_,max_len, avg_tokens = build_train_set(tok, train)
    model = add_lora(load_base())
    n_params = base_param_count(model)

    results = []
    for bs in SWEEP_BATCH_SIZES:
        cfg = SFTConfig(output_dir=str(CHECKPOINT_DIR / "sweep"), max_steps=SWEEP_STEPS,
                        per_device_train_batch_size=bs, learning_rate=LEARNING_RATE,
                        lr_scheduler_type="constant", max_length=max_len, fp16=FP16,
                        logging_steps=1000, save_strategy="no", report_to="none")
        stats = SysStats()
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_pc,
                             processing_class=tok, callbacks=[stats])
        torch.cuda.reset_peak_memory_stats()
        try:
            trainer.train()
            row = summarize(stats.rows, bs, avg_tokens, len(train_pc), n_params)
        except torch.cuda.OutOfMemoryError:
            row = {"batch_size": bs, "oom": True}
        results.append(row)
        print("[sweep]", row)
        del trainer
        gc.collect()
        torch.cuda.empty_cache()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "sweep.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()