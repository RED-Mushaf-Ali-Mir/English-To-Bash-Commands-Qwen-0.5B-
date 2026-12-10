# training/train.py — train the LoRA adapter.
# Run from the project root:   python -m training.train
# Resume after a disconnect:   python -m training.train --resume

import argparse, json, math
import torch
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from Config import (ADAPTER_DIR, CHECKPOINT_DIR, RESULTS_DIR, BATCH_SIZE, LEARNING_RATE, EVAL_STEPS,
                    LR_SCHEDULER, WARMUP, EPOCHS, LOGGING_STEPS, SAVE_LIMIT, FP16, TRAIN_SEED,
                    RUN_NAME, MODEL_NAME, DATASET_NAME, LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS)
from dataset.data import load_splits, build_train_set
from Model.model import load_tokenizer, load_base, add_lora, base_param_count
from training.sysstats import SysStats, summarize


def main(resume):
    set_seed(TRAIN_SEED)        # BEFORE add_lora: LoRA's A matrices are random, so the seed must be set first
    tok = load_tokenizer()
    train, _ = load_splits()
    train_pc,val_pc, max_len, avg_tokens = build_train_set(tok, train)

    model = add_lora(load_base())
    model.print_trainable_parameters()

    # "quarter": evaluate + checkpoint 4 times, so the checkpoints give a learning curve for free
    total_steps = math.ceil(math.ceil(len(train_pc) / BATCH_SIZE) * EPOCHS)
    eval_steps = math.ceil(total_steps / 4) if EVAL_STEPS == "quarter" else int(EVAL_STEPS)

    run_cfg = {"run_name": RUN_NAME, "model": MODEL_NAME, "dataset": DATASET_NAME,
               "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "scale": LORA_ALPHA / LORA_R,
               "lora_dropout": LORA_DROPOUT, "lora_targets": LORA_TARGETS,
               "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "epochs": EPOCHS,
               "train_seed": TRAIN_SEED, "total_steps": total_steps, "eval_steps": eval_steps,
               "n_train": len(train_pc), "n_val": len(val_pc), "max_len": max_len,
               "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    print("[train] config:", run_cfg)

    cfg = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size = BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_steps=WARMUP,
        max_length=max_len,
        fp16=FP16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        logging_steps=LOGGING_STEPS,
        save_strategy="steps",
        save_steps=eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=SAVE_LIMIT,
        report_to="none",
        seed=TRAIN_SEED,                    # LoRA init + dropout
        data_seed=TRAIN_SEED,               # order in which training rows are shuffled
    )
    print("[train] gradient checkpointing:", cfg.gradient_checkpointing)

    tok.padding_side = "right"              # right padding for training
    stats = SysStats()
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_pc,eval_dataset=val_pc,
                         processing_class=tok, callbacks=[stats])
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=resume)

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))   # ~35 MB, adapter only

    summary = summarize(stats.rows, BATCH_SIZE, avg_tokens, len(train_pc), base_param_count(model))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best = trainer.state.best_model_checkpoint     # which checkpoint the final adapter came from
    with open(RESULTS_DIR / "train_stats.json", "w") as f:
        json.dump({"config": run_cfg, "best_checkpoint": best, "summary": summary,
                   "steps": stats.rows, "logs": trainer.state.log_history}, f, indent=2)
    print("[train] best checkpoint:", best)
    print("[train] summary:", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true", help="continue from newest checkpoint")
    main(p.parse_args().resume)