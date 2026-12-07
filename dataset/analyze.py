# dataset/analyze.py — compare command lengths and "pipeline-ness" of train vs test.
# Run from the project root:   python -m dataset.analyze

import numpy as np
from Config import TOKEN_CUTOFF
from dataset.data import load_splits, token_lengths
from Model.model import load_tokenizer

EDGES = [0, 5, 10, 15, 20, 30, 89]          # length buckets in tokens


def describe(name, lens):
    print(f"{name:20} n={len(lens):6}  mean {lens.mean():5.1f}  "
          f"median {np.median(lens):5.1f}  p90 {np.percentile(lens, 90):5.1f}")


def bucket_share(lens):
    counts, _ = np.histogram(lens, bins=EDGES)
    return counts / counts.sum()


def pipe_share(cmds):
    return np.mean([("|" in c) for c in cmds])


def main():
    tok = load_tokenizer()
    train, test = load_splits()

    nl = token_lengths(tok, train["nl"])
    bash = token_lengths(tok, train["bash"])
    keep = (nl + bash) <= TOKEN_CUTOFF
    train_bash = bash[keep]
    train_cmds = [c for c, k in zip(train["bash"], keep) if k]

    test_bash = token_lengths(tok, test["bash"])
    diff = np.array(test["difficulty"])

    print("── Command length (tokens) ──")
    describe("train (kept)", train_bash)
    describe("test  (all)", test_bash)
    for d, name in [(0, "easy"), (1, "medium"), (2, "hard")]:
        describe(f"test  ({name})", test_bash[diff == d])

    print("\n── Share of commands per length bucket ──")
    print(f"{'bucket':>10}  {'train':>7}  {'test':>7}")
    for lo, hi, a, b in zip(EDGES[:-1], EDGES[1:], bucket_share(train_bash), bucket_share(test_bash)):
        print(f"{lo:>3}–{hi - 1:<5}  {a:7.1%}  {b:7.1%}")

    print("\n── Share of commands containing a pipe '|' ──")
    print(f"train {pipe_share(train_cmds):.1%}   test {pipe_share(test['bash']):.1%}")


if __name__ == "__main__":
    main()