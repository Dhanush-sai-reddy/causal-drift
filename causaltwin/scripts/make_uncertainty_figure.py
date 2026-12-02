"""Figure: how much of the causRCA margin survives a change of recordings.

Draws the distribution of the directed F1 over recording-level resamples, for
each subsystem, with the full-set value and the published PC baseline marked.
Read from causaltwin/results/causrca_uncertainty.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

INK = "#1f2933"
MUTED = "#6b7785"
LIGHT = "#e4e7eb"
OURS = "#2f8f6f"
PAPER = "#7b6cd9"

ORDER = ["hydraulics", "coolant", "probe"]


def main() -> int:
    payload = json.loads((RESULTS / "causrca_uncertainty.json").read_text())
    subs = payload["subsystems"]
    names = [s for s in ORDER if s in subs]
    if not names:
        print("no subsystems in causrca_uncertainty.json")
        return 1

    fig, axes = plt.subplots(1, len(names), figsize=(13.0, 5.6), sharey=True)
    if len(names) == 1:
        axes = [axes]

    for ax, sub in zip(axes, names):
        row = subs[sub]
        scores = row["directed_f1_by_resample"]
        paper = row["published_pc_f1"]
        full = row["full_set_directed_f1"]
        n_above = row["n_at_or_above_published_pc"]
        n_total = row["n_resamples"]

        rng = range(1, n_total + 1)
        ax.axhline(paper, color=PAPER, linewidth=2.0, linestyle="--", zorder=1)
        ax.scatter(rng, scores, s=42, color=OURS, alpha=0.75, zorder=3,
                   edgecolors="white", linewidths=0.6)
        ax.axhline(full, color="#b45309", linewidth=2.0, zorder=2)
        ax.axhline(row["resample_directed_f1_mean"], color=MUTED, linewidth=1.4,
                   linestyle=":", zorder=2)

        ax.set_title(sub.capitalize(), fontsize=13, color=INK, pad=10)
        ax.set_xlabel(f"{row['n_recordings_per_resample']} of "
                      f"{row['n_recordings_available']} runs, "
                      f"{n_total} resamples", fontsize=9.5, color=MUTED)
        ax.set_ylim(0, max(0.75, max(scores) + 0.08))
        ax.grid(axis="y", color=LIGHT, linewidth=1.0, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(LIGHT)
        ax.spines["bottom"].set_color(LIGHT)
        ax.tick_params(colors=MUTED, labelsize=9)

        # The verdict, right on the panel.
        strong = n_above / n_total >= 0.75
        colour = "#1f6f4a" if strong else "#8a4b08"
        ax.text(
            0.5, 0.055,
            f"{n_above}/{n_total} at or above published PC",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=11, color=colour, fontweight="bold",
        )

    axes[0].set_ylabel("directed F1", fontsize=10, color=INK)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=OURS,
                   label="resampled directed F1 (80% of the fault runs)"),
        Line2D([], [], color="#b45309", linewidth=2.0,
                   label="full set (the published data, apples-to-apples)"),
        Line2D([], [], color=MUTED, linewidth=1.4, linestyle=":",
                   label="resample mean"),
        Line2D([], [], color=PAPER, linewidth=2.0, linestyle="--",
                   label="published PC baseline (authors' own CSV)"),
    ]
    fig.suptitle(
        "How much of the causRCA margin survives a change of recordings?",
        fontsize=14, color=INK, y=1.10,
    )
    # One row of legend entries, below the title and clear of it.
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, 1.045),
               columnspacing=1.6, handlelength=2.4)
    fig.text(
        0.5, 0.005,
        "Each point re-learns the graph from a different random 80% of the "
        "fault-injected runs. Coolant's margin holds in 20/20 resamples and "
        "hydraulics' in 17/20. Probe's full-set score is the single most "
        "optimistic draw: it holds in only 6/20, and the typical result is "
        "0.35 against a published 0.37.",
        ha="center", va="bottom", fontsize=9.5, color=MUTED, wrap=True,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))

    out = FIGURES / "causrca_uncertainty.png"
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    print("  sources: causrca_uncertainty.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
