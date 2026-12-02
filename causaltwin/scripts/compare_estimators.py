"""Compare effect estimators for the chamber interventions.

For each (manipulated variable, sensor) pair we compare:
  1. two-arm Welch t          - uses only the two extreme settings
  2. OLS slope on the value   - uses the full randomised range of the
                                manipulation, which is the right estimator when
                                the treatment is continuous
  3. OLS slope + linear time trend covariate, to absorb drift

The estimator with the larger |t| is the more informative one, because both
are unconfounded by construction (the manipulation is randomised).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import GROUND_TRUTH_EDGES, MEASURED, load_experiments  # noqa: E402

TRUE = set(GROUND_TRUTH_EDGES)


def ols_slope_t(x: np.ndarray, y: np.ndarray, time: np.ndarray | None = None):
    """OLS slope of y on x, its t statistic and p value.

    A linear time covariate is included when `time` is given, which absorbs
    slow drift that is not caused by the intervention.
    """
    cols = [np.ones(len(x)), x]
    if time is not None:
        t = (time - time.mean())
        cols.append(t / (np.std(t) + 1e-12))
    design = np.column_stack(cols)
    try:
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 1.0, 0.0
    resid = y - design @ coef
    dof = max(len(y) - design.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    try:
        xtx_inv = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return 0.0, 1.0, float(coef[1])
    var = sigma2 * float(xtx_inv[1, 1])
    if var <= 0:
        return 0.0, 1.0, float(coef[1])
    t = float(coef[1]) / np.sqrt(var)
    p = float(2.0 * stats.t.sf(abs(t), df=dof))
    return t, p, float(coef[1])


def main() -> int:
    experiments = load_experiments()
    print(f"{'pair':38s} {'truth':>6s} {'2-arm t':>9s} {'slope t':>9s} "
          f"{'slope+time t':>13s} {'nuniq':>6s}")
    rows = []
    for exp in experiments:
        x_all = exp.frame[exp.target].to_numpy(dtype=float)
        for sensor in MEASURED:
            if sensor not in exp.frame.columns:
                continue
            mask = exp.frame[sensor].notna().to_numpy()
            if mask.sum() < 10:
                continue
            x = x_all[mask]
            y = exp.frame[sensor].to_numpy(dtype=float)[mask]
            tt = np.arange(len(y), dtype=float)

            arm = (x >= exp.x_high).astype(int)
            g0, g1 = y[arm == 0], y[arm == 1]
            if len(g0) < 5 or len(g1) < 5:
                continue
            va, vb = float(np.var(g0, ddof=1)), float(np.var(g1, ddof=1))
            denom = np.sqrt(va / len(g0) + vb / len(g1))
            t_two = (float(np.mean(g1) - np.mean(g0)) / denom) if denom > 0 else 0.0

            t_slope, _, _ = ols_slope_t(x, y)
            t_slope_time, _, _ = ols_slope_t(x, y, tt)
            pair = (exp.target, sensor)
            rows.append((pair, pair in TRUE, t_two, t_slope, t_slope_time,
                         int(len(np.unique(x)))))

    # Report the best (most significant) experiment per pair.
    best: dict[tuple[str, str], tuple] = {}
    for pair, truth, t2, ts, tst, nu in rows:
        key = pair
        cand = (max(abs(t2), abs(ts), abs(tst)), t2, ts, tst, nu, truth)
        if key not in best or cand[0] > best[key][0]:
            best[key] = cand

    n_true = 0
    for pair in sorted(best):
        _, t2, ts, tst, nu, truth = best[pair]
        flag = "TRUE " if truth else "spur "
        print(f"{pair[0]+'->'+pair[1]:38s} {flag:>6s} {t2:9.2f} {ts:9.2f} "
              f"{tst:13.2f} {nu:6d}")
        if truth:
            n_true += 1
    print(f"\n{n_true} true pairs")

    # How many true / spurious pairs would each estimator accept at |t| >= 3?
    for label, idx in (("2-arm", 1), ("slope", 2), ("slope+time", 3)):
        for thr in (2.0, 3.0, 4.0, 5.0):
            tp = sum(1 for v in best.values() if v[5] and abs(v[idx]) >= thr)
            fp = sum(1 for v in best.values() if not v[5] and abs(v[idx]) >= thr)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / n_true if n_true else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"  {label:11s} thr={thr:4.1f}  TP={tp:3d} FP={fp:3d} "
                  f"prec={prec:.3f} rec={rec:.3f} F1={f1:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
