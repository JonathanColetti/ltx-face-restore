"""Draw docs/images/results-chart.png from the saved evaluation scores.

uvx --with matplotlib python scripts/make_results_chart.py
"""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/images/results-chart.png"

# Same 40 test clips in both files; KEEP was scored in a separate run.
first = json.loads((ROOT / "results/first-run/summary.json").read_text())
keep = json.loads((ROOT / "results/keep-vfhq/summary.json").read_text())
METHODS = [
    ("Degraded input", first["degraded"]),
    ("KEEP (VFHQ)", keep["keep-vfhq"]),
    ("Lightricks Restore", first["lightricks-restore"]),
    ("Ours", first["ours-step3000"]),
]
PANELS = [
    ("lpips", "LPIPS, lower is better", "{:.3f}"),
    ("identity", "Identity, higher is better", "{:.3f}"),
    ("flicker", "Flicker, lower is better", "{:.2f}"),
]
OURS, OTHER = "#257de0", "#a3a3a3"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 11})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 2.9), sharey=True)
    names = [name for name, _ in METHODS][::-1]
    for ax, (key, title, fmt) in zip(axes, PANELS, strict=True):
        values = [scores[key] for _, scores in METHODS][::-1]
        colors = [OURS if name == "Ours" else OTHER for name in names]
        ax.scatter(values, range(len(names)), s=110, c=colors, zorder=3, edgecolors="white", linewidths=2)
        lo, hi = min(values), max(values)
        pad = (hi - lo) * 0.18
        ax.set_xlim(lo - pad, hi + pad * 2.2)
        for y, (v, name) in enumerate(zip(values, names, strict=True)):
            weight = "bold" if name == "Ours" else "normal"
            ax.annotate(
                fmt.format(v),
                (v, y),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=TEXT,
                fontweight=weight,
                fontsize=10,
            )
        ax.set_title(title, loc="left", color=TEXT, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
        ax.tick_params(axis="y", length=0, colors=TEXT, labelsize=10.5)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(names)), names)
    for label in axes[0].get_yticklabels():
        if label.get_text() == "Ours":
            label.set_fontweight("bold")
    fig.text(
        0.01,
        0.01,
        "40 held-out test clips, 512x512, 49 frames. Identity: SFace cosine similarity to the "
        "clean face. Scores: results/first-run, results/keep-vfhq.",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    fig.savefig(OUT, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
