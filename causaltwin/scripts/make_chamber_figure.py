"""Build the Causal Chambers slide figure.

Figure: causaltwin/results/figures/chamber_fix.png
  Left  - the microphone trim potentiometer. The two arms the experimenters
          actually ran, the failure threshold, and the arrow the correlation
          baseline points in (the wrong way).
  Right - the three methods: intervention cost on the left axis, and the
          true failure risk left by each proposal on the right axis, with the
          5 percent cap marked.

Everything is read from causaltwin/results/chamber_fix.json and the raw
dataset, so the figure cannot drift from the pipeline.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_chamber_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import load_experiments  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f6f9f"
GOOD = "#2e9e6b"
BAD = "#d1495b"
LIGHT = "#eef2f5"


def main() -> int:
    with open(RESULTS / "chamber_fix.json") as fh:
        fix = json.load(fh)
    threshold = fix["threshold"]

    experiments = load_experiments()
    exp = next(e for e in experiments if e.target == "v_mic")

    fig = plt.figure(figsize=(14.5, 7.0))
    ax1 = fig.add_axes((0.055, 0.175, 0.42, 0.60))
    ax2 = fig.add_axes((0.575, 0.235, 0.385, 0.54))

    # ---------------- left: the microphone trim potentiometer
    y = exp.frame["mic"].to_numpy(float)
    x = exp.frame["v_mic"].to_numpy(float)
    rng = np.random.default_rng(0)
    annotations = [
        (exp.x_low, BAD, 1.55, "left", 480),
        (exp.x_high, GOOD, 4.45, "right", 700),
    ]
    for value, colour, tx, align, ty in annotations:
        group = y[x == value]
        group = group[~np.isnan(group)]
        jitter = rng.normal(0, 0.04, size=len(group))
        ax1.scatter(np.full(len(group), value) + jitter, group, s=7,
                    alpha=0.25, color=colour, linewidths=0)
        rate = float(np.mean(group > threshold))
        ax1.plot([value], [group.mean()], "o", ms=11, color=colour,
                 markeredgecolor="white", markeredgewidth=1.6, zorder=5)
        ax1.annotate(f"v_mic = {value:g}\nmean {group.mean():.0f}\n"
                     f"{rate:.0%} of runs over the limit",
                     xy=(value, group.mean()), xytext=(tx, ty),
                     ha=align, va="center", fontsize=9.5, color=colour,
                     fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=colour, lw=1.2))
    ax1.axhline(threshold, color=INK, ls="--", lw=1.4)
    ax1.text(3.0, threshold - 48, f"failure threshold   mic > {threshold:.0f}",
             fontsize=9.5, color=INK, ha="center")
    # The direction the correlation baseline recommends, and it is the wrong way.
    ax1.annotate("", xy=(exp.x_low, 900), xytext=(exp.x_high, 900),
                 arrowprops=dict(arrowstyle="->", color=BAD, lw=2.2))
    ax1.text(3.05, 930, "the correlation baseline says turn the trim DOWN",
             ha="center", fontsize=10, color=BAD, fontweight="bold")
    ax1.set_xlabel("microphone trim potentiometer  v_mic", fontsize=10.5,
                   color=INK)
    ax1.set_ylabel("acoustic level  mic", fontsize=10.5, color=INK)
    ax1.set_title("The baseline's advice was actually run, and it failed "
                  "every time", fontsize=11.5, color=INK, pad=10, loc="left")
    ax1.set_xlim(0.8, 5.4)
    ax1.set_ylim(0, 1020)
    ax1.grid(axis="y", color=LIGHT, lw=1.0)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # ---------------- right: the three methods
    causal = fix["causal"]
    corr = fix["baselines"]["correlation"]
    ml = fix["baselines"]["ml_recourse"]
    names = ["causal\n(ours)", "correlation", "ML recourse"]
    costs = [causal["cost"], corr["cost"], ml["cost"]]
    risks = [causal["p_fail_sem"], corr["p_fail_sem"], ml["p_fail_sem"]]
    risk_colours = [GOOD, BAD, BAD]

    positions = np.arange(len(names))
    width = 0.34
    b1 = ax2.bar(positions - width / 2, costs, width=width, color=ACCENT,
                 zorder=3, edgecolor="white", linewidth=1.2)
    ax2.set_ylim(0, max(costs) * 1.30)
    ax2.set_ylabel("intervention cost\n(fraction of lever range)",
                   fontsize=9.5, color=ACCENT)
    ax2.tick_params(axis="y", colors=ACCENT)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(names, fontsize=10, color=INK)
    ax2.grid(axis="y", color=LIGHT, lw=1.0)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                 f"{bar.get_height():.3f}", ha="center", va="bottom",
                 fontsize=9, color=ACCENT, fontweight="bold")

    ax2b = ax2.twinx()
    b2 = ax2b.bar(positions + width / 2, risks, width=width, color=risk_colours,
                  zorder=3, edgecolor="white", linewidth=1.2)
    ax2b.set_ylim(0, max(risks) * 1.35)
    ax2b.set_ylabel("failure risk left behind", fontsize=9.5, color=INK)
    ax2b.axhline(fix["p_target"], color=INK, ls="--", lw=1.3)
    ax2b.text(2.5, fix["p_target"] + 0.004, "risk cap 0.05", fontsize=9,
              color=INK, ha="right")
    ax2b.spines["top"].set_visible(False)
    for bar in b2:
        ax2b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                  f"{bar.get_height():.3f}", ha="center", va="bottom",
                  fontsize=9, color=INK, fontweight="bold")

    ax2.set_title("Only the causal proposal is both cheap enough and "
                  "sufficient", fontsize=11.5, color=INK, pad=10, loc="left")

    fig.suptitle("CausalTwin on real hardware: the smallest change that "
                 "actually fixes it",
                 fontsize=14.5, color=INK, y=0.965)
    fig.text(0.055, 0.045,
             "Causal Chambers wind tunnel, a real physical testbed (Nature "
             "Machine Intelligence 2025). Left: the two arms the experimenters "
             "actually ran. Right: each method's recommendation, scored by the "
             "structural model.",
             fontsize=9.5, color=MUTED)

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "chamber_fix.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
