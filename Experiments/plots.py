# Experiments/plots.py — turn the saved json results into PNG graphs for the README.
# Run from the project root:   python -m Experiments.plots
# Reads (whichever exist) from Experiments/results/:
#   train_stats.json or full_stats.json  -> loss curve + step-time plot
#   sweep.json                           -> throughput and memory vs batch size
#   eval.json                            -> before/after accuracy by difficulty
# Writes PNGs to Experiments/results/plots/

import json
import matplotlib
matplotlib.use("Agg")                       # no screen needed (Colab / servers)
import matplotlib.pyplot as plt

from Config import RESULTS_DIR

OUT = RESULTS_DIR / "plots"

# Colors: categorical slots 1-2 of a colorblind-checked palette; text in neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def load(name):
    path = RESULTS_DIR / name
    if not path.exists():
        print(f"[plots] skip: {name} not found")
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print(f"[plots] wrote {OUT / name}")


def plot_training(stats):
    """Loss curve, and wall time per step (shows the one-time first-step cost)."""
    logs = [e for e in stats["logs"] if "loss" in e]
    evals = [e for e in stats["logs"] if "eval_loss" in e]
    if logs:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([e["step"] for e in logs], [e["loss"] for e in logs], color=BLUE, lw=2,
                label="train")
        if evals:                           # validation loss, if the run had a val split
            ax.plot([e["step"] for e in evals], [e["eval_loss"] for e in evals], color=ORANGE,
                    lw=2, marker="o", label="validation")
            ax.legend(loc="upper right")
        ax.set_title("Training loss (LoRA SFT)")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("cross-entropy loss")
        save(fig, "loss_curve.png")

    steps = stats.get("steps", [])
    if steps:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r["step"] for r in steps], [r["sec"] for r in steps], color=BLUE, lw=1.5)
        ax.set_title("Time per training step")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("seconds")
        save(fig, "step_time.png")


def plot_sweep(rows):
    """Two separate charts (never one chart with two y-axes)."""
    rows = [r for r in rows if not r.get("oom")]
    bs = [str(r.get("batch_size", r.get("bs"))) for r in rows]
    samples = [r["samples_s"] for r in rows]
    mem = [r.get("peak_mem_gb", r.get("mem_gb")) for r in rows]

    for values, title, ylabel, fname, fmt in [
        (samples, "Training throughput vs batch size", "samples / second", "sweep_throughput.png", "{:.1f}"),
        (mem, "Peak GPU memory vs batch size", "GB (T4 has 15 GB)", "sweep_memory.png", "{:.2f}"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(bs, values, color=BLUE, width=0.55)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], color=TEXT, padding=3)
        ax.set_title(title)
        ax.set_xlabel("batch size")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.18)
        save(fig, fname)


def plot_eval(ev):
    """Before vs after, per difficulty, for both metrics (side-by-side panels)."""
    names = ["easy", "medium", "hard", "ALL"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric, title in [(axes[0], "exact", "Exact match"),
                              (axes[1], "same_cmd", "Same command name")]:
        before = [100 * ev["base_scores"][n][metric] for n in names]
        after = [100 * ev["tuned_scores"][n][metric] for n in names]
        x = range(len(names))
        w = 0.38
        b1 = ax.bar([i - w / 2 - 0.01 for i in x], before, w, color=BLUE, label="before (base)")
        b2 = ax.bar([i + w / 2 + 0.01 for i in x], after, w, color=ORANGE, label="after (LoRA)")
        for bars in (b1, b2):
            ax.bar_label(bars, labels=[f"{v:.0f}" for v in bars.datavalues],
                         color=TEXT, padding=2, fontsize=9)
        ax.set_xticks(list(x), names)
        ax.set_title(title)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% of 300 test questions")
    axes[1].legend(loc="upper left")
    save(fig, "before_after.png")


def main():
    stats = load("train_stats.json") or load("full_stats.json")
    if stats:
        plot_training(stats)
    sweep = load("sweep.json")
    if sweep:
        plot_sweep(sweep)
    ev = load("eval.json")
    if ev:
        plot_eval(ev)


if __name__ == "__main__":
    main()
