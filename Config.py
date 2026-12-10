# Config.py — every setting for the NL2Bash project lives here.
# Other files import from this. Change a value here, not in the code.
import os
from pathlib import Path

# ── Per-run overrides ─────────────────────────────────
# Any setting marked [env] can be changed for ONE run without editing this file:
#   RUN_NAME=coder_s43 TRAIN_SEED=43 python -m training.train
def _env(name, default, cast=str):
    """Read an environment variable, or fall back to the default."""
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)

# ── Paths ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent          # the folder this file is in
OUT_ROOT = Path(os.environ.get("NL2BASH_OUT" , ROOT))
RUN_NAME = _env("RUN_NAME", "")                 # [env] e.g. "coder_r16_s42"
if RUN_NAME:                                    # each named run gets its own folder
    RUN_DIR        = OUT_ROOT / "runs" / RUN_NAME
    ADAPTER_DIR    = RUN_DIR / "adapter"
    CHECKPOINT_DIR = RUN_DIR / "checkpoints"
    RESULTS_DIR    = RUN_DIR
else:                                           # old layout (runs 1-2)
    ADAPTER_DIR    = OUT_ROOT / "Adapter" / "lora-nl2bash"   # final trained adapter
    CHECKPOINT_DIR = OUT_ROOT / "Adapter" / "checkpoints"    # mid-training snapshots
    RESULTS_DIR    = OUT_ROOT / "Experiments" / "results"    # json results for graphs

# ── Model ─────────────────────────────────────────────
MODEL_NAME = _env("MODEL_NAME", "Qwen/Qwen2.5-Coder-0.5B-Instruct")   # [env] runs 1-2 used Qwen/Qwen2.5-0.5B-Instruct

# ── Data ──────────────────────────────────────────────
DATASET_NAME = _env("DATASET_NAME", "westenfelder/NL2SH-ALFA")   # [env] the paper's data; runs 1-2 used liontech/NL2Bash (reworded questions)
SYSTEM_PROMPT = ("You translate English requests into a single Linux bash command. "
                 "Reply with only the command.")
TOKEN_CUTOFF = 88           # keep rows where nl + bash <= 88 tokens (p99)
                            # MAX_LEN = TOKEN_CUTOFF + template overhead (measured in data.py)

# ── LoRA ──────────────────────────────────────────────
# Defaults = run-1 recipe (r16, scale 2, 5 matrices). Run 2 was r32/a96, all 7 matrices.
LORA_R = _env("LORA_R", 16, int)                 # [env] bottleneck width (rank) of A and B
LORA_ALPHA = _env("LORA_ALPHA", 32, int)         # [env] scale = LORA_ALPHA / LORA_R = 2
LORA_DROPOUT = _env("LORA_DROPOUT", 0.05, float) # [env] drop 5% of adapter inputs during training
LORA_TARGETS = _env("LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj",
                    lambda v: v.split(","))      # [env] comma list; add up_proj,down_proj for all 7

# ── Training ──────────────────────────────────────────
BATCH_SIZE = _env("BATCH_SIZE", 32, int)              # [env] run-1 recipe
LEARNING_RATE = _env("LEARNING_RATE", 2e-4, float)    # [env] typical for LoRA (paper used 1e-5)
LR_SCHEDULER = "cosine"     # decays smoothly to ~0
WARMUP = 0.03               # float < 1 = fraction of steps (transformers v5)
EPOCHS = _env("EPOCHS", 1, float)   # [env] run-1 recipe = 1 epoch
LOGGING_STEPS = 25
#SAVE_STEPS = 300            # checkpoint every 300 steps -- Now save at eval stage 
SAVE_LIMIT = _env("SAVE_LIMIT", 4, int)   # [env] keep 4 checkpoints = learning curve at 25/50/75/100%
FP16 = True                 # T4 has fast fp16, weak bf16

# ── Evaluation ────────────────────────────────────────
GEN_BATCH_SIZE = 50         # prompts per generate() call
MAX_NEW_TOKENS = 96         # safety cap on answer length

# ── Systems measurements ──────────────────────────────
SKIP_STEPS = 10             # ignore first steps (one-time setup cost)
SWEEP_BATCH_SIZES = [32, 64, 128, 256]
SWEEP_STEPS = 40
T4_PEAK_FLOPS = 65e12       # NVIDIA spec, fp16 tensor cores (approx)

# Validation set addition
VAL_FRAC = 0.05
SEED = 42                   # split seed: FIXED, so every run has the same train/val split
TRAIN_SEED = _env("TRAIN_SEED", 42, int)   # [env] training seed: LoRA init + data order (vary for seed runs)
EVAL_STEPS = _env("EVAL_STEPS", "quarter") # [env] "quarter" = eval + checkpoint at 25/50/75/100% of training
LENGTH_EDGES = [0, 5, 10, 15, 20, 30, 89]