# Experiments/predict.py — generate test-set predictions for icalfa scoring (on the laptop).
# Run from the project root. Examples:
#   python -m Experiments.predict --base --out preds_coder_base_sys.json               # no training (row B)
#   python -m Experiments.predict --adapter runs/coder_s42/adapter --out preds_coder_s42.json
#   python -m Experiments.predict --adapter runs/coder_s42/checkpoints/checkpoint-300 --out ...
# Output: list of {index, nl, raw, parsed} — the format ~/nl2bash-eval/score.py expects.

import argparse, json, re, time
import torch
from peft import PeftModel

from Config import SYSTEM_PROMPT, GEN_BATCH_SIZE, MAX_NEW_TOKENS, MODEL_NAME
from dataset.data import load_splits
from Model.model import load_tokenizer, load_base

# The paper's Figure 8 prompt (single user message), for the reproduction row
FIG8 = ("Your task is to translate a natural language instruction to a Bash command. "
        "You will receive an instruction in English and output a Bash command that can be run in a Linux terminal. ")


def parse(text):
    """Paper's parser: first markdown code block if there is one, else the raw text."""
    m = re.search(r"```(?:bash|sh|shell)?\s*\n?(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


def build_prompt(tok, nl, style):
    if style == "fig8":
        msgs = [{"role": "user", "content": FIG8 + nl}]
    else:                                   # "system" = our training prompt
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": nl}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts):
    raws = []
    for i in range(0, len(prompts), GEN_BATCH_SIZE):
        enc = tok(prompts[i:i + GEN_BATCH_SIZE], return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.pad_token_id)        # greedy = paper's temperature 0
        raws += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true", help="no adapter (plain model)")
    ap.add_argument("--adapter", help="adapter folder or checkpoint folder")
    ap.add_argument("--prompt", choices=["system", "fig8"], default="system")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.base != bool(a.adapter), "give exactly one of --base or --adapter"

    tok = load_tokenizer()
    tok.padding_side = "left"               # left padding for generation
    _, test = load_splits()
    model = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    prompts = [build_prompt(tok, nl, a.prompt) for nl in test["nl"]]
    t0 = time.time()
    raws = generate(model, tok, prompts)
    secs = time.time() - t0

    preds = [{"index": i, "nl": nl, "raw": r, "parsed": parse(r)}
             for i, (nl, r) in enumerate(zip(test["nl"], raws))]
    json.dump(preds, open(a.out, "w"), indent=1)
    fences = sum("```" in r for r in raws)
    print(f"[predict] {MODEL_NAME} | {a.adapter or 'base'} | prompt={a.prompt} | "
          f"{len(preds)} preds in {secs:.1f}s | fences {fences} -> {a.out}")


if __name__ == "__main__":
    main()
