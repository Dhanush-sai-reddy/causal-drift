"""Add the observational dead-zone figure to the slide set.

Reads results/observational_dead_zone.json and results/causrca_regimes.json.

Figure: results/figures/observational_dead_zone.png
  Left  - grouped bars: nodes that ever change value, per subsystem, in
          normal production vs in fault-injected runs. The gap is the finding.
  Right - for Hydraulics specifically: the 17 expert nodes split into
          never-recorded / constant / varying, with the outcome of each class
          for graph recovery.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_dead_zone_figure.py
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
BAD = "#d1495b"
LIGHT = "#eef2f5"

# Order the subsystems so the story reads left-to-right: the dead ones first.
SUBSYSTEM_ORDER = [
    ("Lathe/Hydraulics", "Hydraulics"),
    ("Lathe/Coolant", "Coolant"),
    ("Lathe/MeasuringProbe", "MeasuringProbe"),
    ("Lathe/WorkpieceSupply", "WorkpieceSupply"),
    ("Lathe/Spindle", "Spindle"),
    ("Lathe/Program", "Program"),
    ("Lathe/Monitoring", "Monitoring"),
]


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        print(f"MISSING {path}")
        return {}
    with open(path) as fh:
        return json.load(fh)


def main() -> int:
    dead = load("observational_dead_zone.json")
    if not dead:
        return 1
    rp = dead["per_subsystem"]["real_op"]
    dt = dead["per_subsystem"]["dig_twin"]

    fig = plt.figure(figsize=(14.5, 7.8))
    ax1 = fig.add_axes([0.055, 0.235, 0.55, 0.515])
    ax2 = fig.add_axes([0.655, 0.20, 0.32, 0.59])

    # ---------------- left: ever-vary counts, production vs fault
    labels = []
    prod = []
    fault = []
    for key, short in SUBSYSTEM_ORDER:
        if key not in rp or key not in dt:
            continue
        labels.append(short)
        prod.append(rp[key]["n_nodes_ever_vary"])
        fault.append(dt[key]["n_nodes_ever_vary"])

    x = range(len(labels))
    w = 0.38
    b1 = ax1.bar([i - w / 2 for i in x], prod, width=w, color=BAD,
                 label="normal production (real_op)", zorder=3,
                 edgecolor="white", linewidth=1.2)
    b2 = ax1.bar([i + w / 2 for i in x], fault, width=w, color=GOOD,
                 label="fault injected (dig_twin)", zorder=3,
                 edgecolor="white", linewidth=1.2)
    for bars in (b1, b2):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25,
                     f"{int(bar.get_height())}", ha="center", va="bottom",
                     fontsize=9, color=INK, fontweight="bold")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=9.5, color=INK)
    ax1.set_ylabel("variables that ever change value", fontsize=10, color=INK)
    ax1.set_title("During normal production, most of this machine does not move",
                  fontsize=12.5, color=INK, pad=32, loc="left")
    ax1.grid(axis="y", color=LIGHT, linewidth=1.0, zorder=0)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2,
               frameon=False, fontsize=9.5)

    # ---------------- right: the Hydraulics breakdown
    hyd = rp["Lathe/Hydraulics"]
    hyd_dt = dt["Lathe/Hydraulics"]
    n_present = hyd["n_nodes_present"]
    n_never = len(hyd["nodes_never_vary"])
    n_total = 17  # expert-graph nodes in the hydraulics subsystem
    n_absent = n_total - n_present

    ax2.axis("off")
    rows = [
        ("17 expert nodes in the subsystem", INK, 10.5, "bold"),
        (f"{n_absent}  never recorded in normal production", BAD, 10.5, "normal"),
        ("     incl. Hyd_Pressure and all 7 alarm nodes", MUTED, 9.0, "normal"),
        ("", INK, 0, ""),
        (f"{n_never}  recorded but constant in every recording", BAD, 10.5, "normal"),
        ("", INK, 0, ""),
        (f"{n_present - n_never}  ever vary", GOOD, 10.5, "normal"),
        ("", INK, 0, ""),
        ("", INK, 0, ""),
        ("In fault-injected runs:", INK, 10.5, "bold"),
        (f"{hyd_dt['n_nodes_present']} recorded, "
         f"{hyd_dt['n_nodes_ever_vary']} ever vary", GOOD, 10.5, "normal"),
        ("", INK, 0, ""),
        ("", INK, 0, ""),
        ("So 16 of the 18 expert edges are", INK, 10.0, "normal"),
        ("structurally unidentifiable from", INK, 10.0, "normal"),
        ("observational production data.", INK, 10.0, "normal"),
    ]
    y = 0.97
    for text, color, size, weight in rows:
        if text:
            ax2.text(0.0, y, text, transform=ax2.transAxes, fontsize=size,
                     color=color, va="top", fontweight=weight)
        y -= (size / 100.0 + 0.030) if size else 0.022
    ax2.set_title("Hydraulics, broken down", fontsize=12.5, color=INK,
                  pad=12, loc="left")

    fig.suptitle("The observational dead zone: why F1 = 0 on Hydraulics is the "
                 "correct answer, not a broken pipeline",
                 fontsize=14.5, color=INK, y=0.965)
    fig.text(0.055, 0.155,
             "A conditional-independence test on a variable that never changes has\n"
             "no signal. The published causRCA baselines are obtained in a regime that\n"
             "pools fault-injected data into structure learning; we reproduce that\n"
             "protocol and report it separately.",
             fontsize=9.5, color=MUTED, va="top")

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "observational_dead_zone.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}  (sources: observational_dead_zone.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
