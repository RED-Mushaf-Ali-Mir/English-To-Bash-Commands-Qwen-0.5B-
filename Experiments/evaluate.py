# Experiments/evaluate.py — score base (adapter off) vs tuned (adapter on) on the 300 test Qs.
# Run from the project root:   python -m Experiments.evaluate

import json, time
import torch

from Config import SYSTEM_PROMPT, GEN_BATCH_SIZE, MAX_NEW_TOKENS, RESULTS_DIR
from dataset.data import load_splits
from Model.model import load_tokenizer, load_trained


def build_prompt(tok, nl):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": nl}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_all(model, tok, nls):
    """Greedy generation in batches; returns raw answer strings."""
    preds = []
    for i in range(0, len(nls), GEN_BATCH_SIZE):
        prompts = [build_prompt(tok, x) for x in nls[i:i + GEN_BATCH_SIZE]]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False, pad_token_id=tok.pad_token_id)
        preds += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return preds


def norm(cmd):
    return " ".join(str(cmd).split())


def first_line(text):
    text = text.strip()
    return text.split("\n")[0] if text else ""


def score(preds, rows):
    """Per question: (difficulty, exact match, same command name)."""
    results = []
    for p, r in zip(preds, rows):
        p = norm(first_line(p))
        refs = [norm(r["bash"]), norm(r["bash2"])]
        same = bool(p) and p.split()[0] in [x.split()[0] for x in refs if x]
        results.append((r.get("difficulty"), p in refs, same))   # westenfelder test may have no difficulty
    return results


def report(results, title):
    """Print and return accuracy per difficulty."""
    print(title)
    out = {}
    for d, name in [(0, "easy"), (1, "medium"), (2, "hard"), (None, "ALL")]:
        sub = [x for x in results if d is None or x[0] == d]
        if not sub:
            continue                        # no difficulty labels: report ALL only
        ex = sum(x[1] for x in sub) / len(sub)
        sc = sum(x[2] for x in sub) / len(sub)
        out[name] = {"exact": ex, "same_cmd": sc}
        print(f"  {name:7} exact {ex:6.1%}   same-cmd {sc:6.1%}")
    return out


def main():
    tok = load_tokenizer()
    tok.padding_side = "left"               # left padding for generation
    _, test = load_splits()
    model = load_trained()
    model.eval()                            # LoRA dropout off

    with model.disable_adapter():           # base model behaviour
        base_preds = run_all(model, tok, test["nl"])
    t0 = time.time()
    tuned_preds = run_all(model, tok, test["nl"])
    infer_s = time.time() - t0

    rb, rt = score(base_preds, test), score(tuned_preds, test)
    base_scores = report(rb, "BEFORE (adapter off)")
    tuned_scores = report(rt, "AFTER (adapter on)")
    fixed = sum(1 for b, t in zip(rb, rt) if t[1] and not b[1])
    broken = sum(1 for b, t in zip(rb, rt) if b[1] and not t[1])
    print(f"\nexact: fixed {fixed}, broken {broken} | tuned inference {infer_s:.1f}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "eval.json", "w") as f:
        json.dump({"base_scores": base_scores, "tuned_scores": tuned_scores,
                   "fixed": fixed, "broken": broken, "tuned_infer_s": infer_s,
                   "base_preds": base_preds, "tuned_preds": tuned_preds}, f, indent=2)


if __name__ == "__main__":
    main()