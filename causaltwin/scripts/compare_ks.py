"""Compare Welch t against the two-sample Kolmogorov-Smirnov test for the
chamber interventions, and report the operating-point curve.

The Causal Chambers authors validate their ground truth with a KS test
(scipy.stats.ks_2samp) on the two randomisation arms.  KS is distribution
free, so it can pick up a shift that the mean-based t statistic misses.

For each (manipulated variable, sensor) pair we run the test in every
experiment that manipulates that variable, and keep the smallest p-value.
The threshold is then swept so the whole precision/recall curve is visible;
the operating point that we actually ship is chosen by an unsupervised rule,
not by looking at the ground truth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import GROUND_TRUTH_EDGES, MEASURED, load_experiments  # noqa: E402

TRUE = set(GROUND_TRUTH_EDGES)


def arm_split(exp) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for the two randomisation arms.

    The dataset ships an explicit `flag` column; we fall back to the
    manipulated value if the column is absent.
    """
    frame = exp.frame
    if "flag" in frame.columns:
        flag = frame["flag"].to_numpy()
        if len(np.unique(flag)) == 2:
            return flag == np.unique(flag)[0], flag == np.unique(flag)[1]
    x = frame[exp.target].to_numpy(dtype=float)
    return x < exp.x_high, x >= exp.x_high


def main() -> int:
    experiments = load_experiments()
    print(f"{'flag col present in':>22s} "
          f"{sum('flag' in e.frame.columns for e in experiments)}/{len(experiments)}")

    pairs: dict[tuple[str, str], dict] = {}
    for exp in experiments:
        m0, m1 = arm_split(exp)
        for sensor in MEASURED:
            if sensor not in exp.frame.columns:
                continue
            y = exp.frame[sensor].to_numpy(dtype=float)
            g0, g1 = y[m0], y[m1]
            g0 = g0[~np.isnan(g0)]
            g1 = g1[~np.isnan(g1)]
            if len(g0) < 5 or len(g1) < 5:
                continue
            ks_p = float(stats.ks_2samp(g0, g1).pvalue)
            va, vb = float(np.var(g0, ddof=1)), float(np.var(g1, ddof=1))
            denom = np.sqrt(va / len(g0) + vb / len(g1))
            t_two = (float(np.mean(g1) - np.mean(g0)) / denom) if denom > 0 else 0.0
            from scipy import stats as st
            t_p = float(2.0 * st.t.sf(abs(t_two), df=len(g0) + len(g1) - 2))

            key = (exp.target, sensor)
            rec = pairs.setdefault(key, {"ks": 1.0, "t": 1.0, "t_stat": 0.0,
                                         "n_exp": 0, "experiments": []})
            rec["n_exp"] += 1
            rec["experiments"].append(exp.name)
            if ks_p < rec["ks"]:
                rec["ks"] = ks_p
            if t_p < rec["t"]:
                rec["t"] = t_p
                rec["t_stat"] = t_two

    n_true = sum(1 for k in pairs if k in TRUE)
    print(f"{len(pairs)} pairs, {n_true} true, {len(pairs)-n_true} non-edges")

    # Sorted log p-values, to expose the natural gap.
    print("\n=== 25 largest KS p-values (least significant) ===")
    for key, rec in sorted(pairs.items(), key=lambda kv: -kv[1]["ks"])[:25]:
        print(f"  {key[0]+'->'+key[1]:36s} {'TRUE' if key in TRUE else 'spur'} "
              f"ks_p={rec['ks']:.3e} t_p={rec['t']:.3e}")

    print("\n=== operating-point curves ===")
    for label, field in (("KS", "ks"), ("Welch t", "t")):
        for pthr in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10):
            tp = sum(1 for k, r in pairs.items() if k in TRUE and r[field] <= pthr)
            fp = sum(1 for k, r in pairs.items() if k not in TRUE and r[field] <= pthr)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / n_true if n_true else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(f"  {label:9s} p<={pthr:8.0e}  TP={tp:3d} FP={fp:3d} "
                  f"prec={prec:.4f} rec={rec:.4f} F1={f1:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
