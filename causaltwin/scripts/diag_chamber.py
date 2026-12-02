"""Diagnose the chamber graph errors.

For the missed and spurious pairs, print the per-experiment t statistic, p
value and effect size, plus the arm time structure (are the two randomisation
arms interleaved in time, or is one arm entirely first?).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    GROUND_TRUTH_EDGES, MEASURED, load_experiments, run_effect_tests,
)


def arm_time_structure(exp) -> tuple[float, float]:
    """Fraction of arm transitions and the lag-1 autocorrelation of the arm."""
    arm = (exp.frame[exp.target] >= exp.x_high).astype(int).to_numpy()
    transitions = float(np.mean(arm[1:] != arm[:-1]))
    a = arm - arm.mean()
    denom = float(np.sum(a * a))
    ac1 = float(np.sum(a[1:] * a[:-1]) / denom) if denom > 0 else 0.0
    return transitions, ac1


def main() -> int:
    experiments = load_experiments()
    truth = set(GROUND_TRUTH_EDGES)

    print("=== arm time structure ===")
    for exp in experiments:
        tr, ac1 = arm_time_structure(exp)
        flag = "  <-- ORDERED" if tr < 0.02 else ""
        print(f"  {exp.name:36s} transitions={tr:.4f} arm_lag1_ac={ac1:+.4f}{flag}")

    tests = run_effect_tests(experiments)
    by_pair: dict[tuple[str, str], list] = {}
    for t in tests:
        by_pair.setdefault((t.cause, t.effect), []).append(t)

    print("\n=== pairs: MISSED (true edge not detected) ===")
    for (cause, effect) in sorted(truth):
        group = by_pair.get((cause, effect))
        if not group:
            print(f"  {cause}->{effect}: NO TEST")
            continue
        best = max(group, key=lambda g: abs(g.t))
        print(f"  {cause:14s}->{effect:18s} n_exp={len(group)} "
              f"best_t={best.t:+8.2f} p={best.p:.2e} delta={best.delta:+10.3f} "
              f"[{best.experiment}]")

    print("\n=== pairs: SPURIOUS (detected but not a true edge) ===")
    for (cause, effect), group in sorted(by_pair.items()):
        if (cause, effect) in truth:
            continue
        best = max(group, key=lambda g: abs(g.t))
        if abs(best.t) < 2.0:
            continue
        print(f"  {cause:14s}->{effect:18s} n_exp={len(group)} "
              f"best_t={best.t:+8.2f} p={best.p:.2e} delta={best.delta:+10.3f} "
              f"[{best.experiment}]")

    print("\n=== effect-size scale of each sensor (pooled across all experiments) ===")
    for sensor in MEASURED:
        vals = []
        for exp in experiments:
            if sensor in exp.frame.columns:
                s = exp.frame[sensor].dropna()
                if len(s) > 1:
                    vals.append(float(s.max() - s.min()))
        if vals:
            print(f"  {sensor:20s} median range across experiments = "
                  f"{np.median(vals):12.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
