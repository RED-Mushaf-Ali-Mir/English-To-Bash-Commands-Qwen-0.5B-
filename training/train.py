# training/train.py — train the LoRA adapter.
# Run from the project root:   python -m training.train
# Resume after a disconnect:   python -m training.train --resume

import argparse, json
import torch
from trl import SFTConfig, SFTTrainer

from Config import (ADAPTER_DIR, CHECKPOINT_DIR, RESULTS_DIR, BATCH_SIZE, LEARNING_RATE,EVAL_STEPS,
                    LR_SCHEDULER, WARMUP, EPOCHS, LOGGING_STEPS, SAVE_STEPS, SAVE_LIMIT, FP16)
from dataset.data import load_splits, build_train_set
from Model.model import load_tokenizer, load_base, add_lora, base_param_count
from training.sysstats import SysStats, summarize


def main(resume):
    tok = load_tokenizer()
    train, _ = load_splits()
    train_pc,val_pc, max_len, avg_tokens = build_train_set(tok, train)

    model = add_lora(load_base())
    model.print_trainable_parameters()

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
        eval_steps=EVAL_STEPS,
        logging_steps=LOGGING_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=SAVE_LIMIT,
        report_to="none",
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
    with open(RESULTS_DIR / "train_stats.json", "w") as f:
        json.dump({"summary": summary, "steps": stats.rows,
                   "logs": trainer.state.log_history}, f, indent=2)
    print("[train] summary:", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true", help="continue from newest checkpoint")
    main(p.parse_args().resume)