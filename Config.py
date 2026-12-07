# Config.py — every setting for the NL2Bash project lives here.
# Other files import from this. Change a value here, not in the code.
import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent          # the folder this file is in
OUT_ROOT = Path(os.environ.get("NL2BASH_OUT" , ROOT))
ADAPTER_DIR    = OUT_ROOT / "Adapter" / "lora-nl2bash"   # final trained adapter
CHECKPOINT_DIR = OUT_ROOT / "Adapter" / "checkpoints"    # mid-training snapshots
RESULTS_DIR    = OUT_ROOT / "Experiments" / "results"    # json results for graphs

# ── Model ─────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# ── Data ──────────────────────────────────────────────
DATASET_NAME = "liontech/NL2Bash"
SYSTEM_PROMPT = ("You translate English requests into a single Linux bash command. "
                 "Reply with only the command.")
TOKEN_CUTOFF = 88           # keep rows where nl + bash <= 88 tokens (p99)
                            # MAX_LEN = TOKEN_CUTOFF + template overhead (measured in data.py)

# ── LoRA ──────────────────────────────────────────────
LORA_R = 16                 # bottleneck width (rank) of A and B
LORA_ALPHA = 32             # scale = LORA_ALPHA / LORA_R = 2
LORA_DROPOUT = 0.05         # drop 5% of adapter inputs during training
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]

# ── Training ──────────────────────────────────────────
BATCH_SIZE = 32             # fastest in our sweep
LEARNING_RATE = 2e-4        # typical for LoRA
LR_SCHEDULER = "cosine"     # decays smoothly to ~0
WARMUP = 0.03               # float < 1 = fraction of steps (transformers v5)
EPOCHS = 1
LOGGING_STEPS = 25
SAVE_STEPS = 300            # checkpoint every 300 steps
SAVE_LIMIT = 2              # keep only the 2 newest checkpoints
FP16 = True                 # T4 has fast fp16, weak bf16

# ── Evaluation ────────────────────────────────────────
GEN_BATCH_SIZE = 50         # prompts per generate() call
MAX_NEW_TOKENS = 96         # safety cap on answer length

# ── Systems measurements ──────────────────────────────
SKIP_STEPS = 10             # ignore first steps (one-time setup cost)
SWEEP_BATCH_SIZES = [32, 64, 128, 256]
SWEEP_STEPS = 40
T4_PEAK_FLOPS = 65e12       # NVIDIA spec, fp16 tensor cores (approx)
