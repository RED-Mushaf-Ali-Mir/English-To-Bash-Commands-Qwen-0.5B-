# dataset/data.py — load NL2Bash, filter long rows, format for SFT.
import numpy as np
from datasets import load_dataset
from Config import DATASET_NAME, SYSTEM_PROMPT, TOKEN_CUTOFF


def load_splits():
    """Return (train, test). Each config has one split, both named 'train'."""
    train = load_dataset(DATASET_NAME, "train", split="train")   # 40,639 rows: nl, bash
    test  = load_dataset(DATASET_NAME, "test",  split="train")   # 300 rows: + bash2, difficulty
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


def build_train_set(tok, train):
    """Filter rows over TOKEN_CUTOFF, format them. Returns (train_pc, max_len, avg_tokens)."""
    total = token_lengths(tok, train["nl"]) + token_lengths(tok, train["bash"])
    keep = np.where(total <= TOKEN_CUTOFF)[0]
    overhead = template_overhead(tok, train[0])
    max_len = TOKEN_CUTOFF + overhead
    avg_tokens = float(total[keep].mean() + overhead)

    print(f"[data] kept {len(keep)}/{len(train)} rows | overhead {overhead} | MAX_LEN {max_len}")

    train_pc = train.select(keep).map(to_prompt_completion, remove_columns=["nl", "bash"])
    return train_pc, max_len, avg_tokens