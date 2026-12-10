# dataset/data.py — load NL2Bash, filter long rows, format for SFT.
import numpy as np
from datasets import load_dataset
from Config import DATASET_NAME, SYSTEM_PROMPT, TOKEN_CUTOFF, VAL_FRAC, SEED, LENGTH_EDGES

def load_splits():
    """Return (train, test). Each config has one split, both named 'train'."""
    train = load_dataset(DATASET_NAME, "train", split="train")   # 40,639 rows: nl, bash
    test  = load_dataset(DATASET_NAME, "test",  split="train")   # 300 rows: + bash2 (+ difficulty in liontech only?)
    return train, test


def token_lengths(tok, texts):
    """Number of tokens in each string (batched = much faster than a loop)."""
    return np.array([len(ids) for ids in tok(list(texts))["input_ids"]])


def template_overhead(tok, row):
    """Tokens added by the chat template (system prompt + role markers)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["nl"]},
            {"role": "assistant", "content": row["bash"]}]
    full = len(tok(tok.apply_chat_template(msgs, tokenize=False))["input_ids"])
    return full - len(tok(row["nl"])["input_ids"]) - len(tok(row["bash"])["input_ids"])


def to_prompt_completion(row):
    """Split into prompt (no loss) and completion (loss only here)."""
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                   {"role": "user", "content": row["nl"]}],
        "completion": [{"role": "assistant", "content": row["bash"]}],
    }


def stratified_split(bucket_ids, val_frac, seed):
    """Pick val_frac of rows from EACH bucket, so val has the same length mix as train."""
    rng = np.random.default_rng(seed)
    val = []
    for b in np.unique(bucket_ids):
        idx = np.where(bucket_ids == b)[0]
        n_val = max(1, round(len(idx) * val_frac))
        val.extend(rng.choice(idx, size=n_val, replace=False))
    val = np.sort(np.array(val))
    is_train = np.ones(len(bucket_ids), dtype=bool)
    is_train[val] = False
    return np.where(is_train)[0], val


def build_train_set(tok, train):
    """Filter, split train/val by length bucket, format. Returns (train_pc, val_pc, max_len, avg_tokens)."""
    nl = token_lengths(tok, train["nl"])
    bash = token_lengths(tok, train["bash"])
    total = nl + bash
    print(f"[data] nl+bash tokens: p99 = {np.percentile(total, 99):.0f} (cutoff {TOKEN_CUTOFF})")
    keep = np.where(total <= TOKEN_CUTOFF)[0]
    kept = train.select(keep)

    buckets = np.digitize(bash[keep], LENGTH_EDGES) - 1
    tr_idx, va_idx = stratified_split(buckets, VAL_FRAC, SEED)

    overhead = template_overhead(tok, train[0])
    max_len = TOKEN_CUTOFF + overhead
    avg_tokens = float(total[keep][tr_idx].mean() + overhead)

    train_pc = kept.select(tr_idx).map(to_prompt_completion, remove_columns=["nl", "bash"])
    val_pc = kept.select(va_idx).map(to_prompt_completion, remove_columns=["nl", "bash"])
    print(f"[data] kept {len(keep)}/{len(train)} | train {len(train_pc)} | val {len(val_pc)} "
          f"| overhead {overhead} | MAX_LEN {max_len}")
    return train_pc, val_pc, max_len, avg_tokens