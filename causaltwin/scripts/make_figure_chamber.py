"""Slide figure: the Causal Chambers rule ablation.

Reads results/chamber_graph.json only, so the bars and the numbers on them are
the same values the docs quote.  Writes results/figures/chamber_rules.png.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_figure_chamber.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f6f9f"
GOOD = "#2e9e6b"
LIGHT = "#eef2f5"

ORDER = [
    ("legacy_welch_bh_fisher", "Welch + BH-FDR\n(previous)"),
    ("welch_bh_fdr", "Welch + BH-FDR\n(min-p rule)"),
    ("welch_bonferroni", "Welch +\nBonferroni"),
    ("ks_bh_fdr", "KS + BH-FDR"),
    ("ks_bonferroni", "KS + Bonferroni\n0.05/308 (shipped)"),
]


def main() -> int:
    data = json.loads((RESULTS / "chamber_graph.json").read_text())
    rules = data["ablation_rules"]
    metrics = data["metrics"]
    loo = data["uncertainty"]["leave_one_experiment_out"]["directed_f1_range"]
    null = data["uncertainty"]["permutation_null_30"]

    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    labels, values, colors = [], [], []
    for key, label in ORDER:
        labels.append(label)
        values.append(rules[key]["directed_f1"])
        colors.append(GOOD if key == "ks_bonferroni" else MUTED)

    bars = ax.bar(range(len(values)), values, color=colors, width=0.62,
                  edgecolor="none", zorder=3)
    for bar, value, label in zip(bars, values, labels):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                f"{value:.4f}", ha="center", va="bottom", fontsize=11,
                color=INK, fontweight="bold" if value == max(values) else "normal")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("directed F1 vs the authors' 42-edge graph", color=INK)
    ax.axhline(1.0, color=LIGHT, linewidth=1, zorder=1)
    ax.grid(axis="y", color=LIGHT, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)

    shipped = metrics["directed_f1"]
    ax.set_title(
        f"Causal Chambers wind tunnel: {metrics['n_learned_edges']} of "
        f"{metrics['n_true_edges']} true edges, zero spurious (F1 {shipped:.4f}, "
        f"SHD {metrics['shd']})",
        fontsize=12, color=INK, loc="left", pad=14)
    ax.text(
        0.0, -0.30,
        f"Leave-one-experiment-out F1 [{loo[0]:.4f}, {loo[1]:.4f}] over 28 fits   |   "
        f"label permutation: mean F1 {null['directed_f1_mean']:.4f}, "
        f"max {null['directed_f1_max']:.4f}\n"
        "Threshold is 0.05 divided by the number of tests; the ground truth "
        "never enters it.  Source: results/chamber_graph.json",
        transform=ax.transAxes, fontsize=8, color=MUTED, va="top")

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "chamber_rules.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
