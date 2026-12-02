"""Regime-aware twin + held-out scoreboard (prereg: docs/prereg_regime.md).

Static SEM: one global slope per lever.
Regime-aware SEM: for each lever, pool within-experiment unconfounded slopes
with weights based on how close the training experiment's configuration is to
the prediction target's configuration (median of the OTHER manipulable vars).

The hatch sign-flip is the motivating case: a single slope cannot represent it.
Strict LOEO, all fits inside each fold, isolation asserted. Ship rule in prereg.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from src import chamber
from src.chamber_sem import fit_target_sem, within_experiment_slope

OUT = ROOT / "results" / "regime_holdout.json"
TARGET = "mic"
REFERENCE = "validate_load_in_mic"
REFERENCE_ARM = "high"
SEED = 0
N_BOOT = 1000
BANDWIDTH = 1.0  # fixed before run: distance weighting scale on standardized config


def threshold_of(experiments):
    vals = np.concatenate([
        e.frame[TARGET].dropna().to_numpy(float)
        for e in experiments if TARGET in e.frame.columns])
    return float(np.percentile(vals, 90.0))


def config_vector(e, exclude, cols):
    """Median of the OTHER manipulable variables in an experiment."""
    return np.array([float(np.nanmedian(e.frame[c].to_numpy(float)))
                     if c in e.frame.columns else 0.0 for c in cols])


def assert_isolated(held, train):
    assert held.name not in {e.name for e in train}, "LEAK"


def local_slopes(experiments, lever):
    """(slope, config_vector, n_low*n_high) for each experiment on `lever`."""
    out = []
    for e in experiments:
        if e.target != lever or TARGET not in e.frame.columns:
            continue
        x = e.frame[lever].to_numpy(float)
        y = e.frame[TARGET].to_numpy(float)
        slope, p = within_experiment_slope(x, y, e.x_low, e.x_high)
        if p >= 1.0 and slope == 0.0:
            continue
        out.append((slope, e, float(e.n_low * e.n_high)))
    return out


def fit_static(train, held, threshold):
    learned = chamber.learn_graph(train, statistic="ks", correction="bonferroni")
    parents = sorted({a for a, b in learned["edges"] if b == TARGET})
    ref = REFERENCE if any(e.name == REFERENCE for e in train) else train[0].name
    sem = fit_target_sem(train, TARGET, parents,
                         reference_experiment=ref, reference_arm=REFERENCE_ARM)
    return [sem.p_fail({held.target: v}, threshold=threshold)
            for v in (held.x_low, held.x_high)]


def fit_regime_aware(train, held, threshold):
    """Like static, but re-estimate the held lever's slope using configuration weighting."""
    learned = chamber.learn_graph(train, statistic="ks", correction="bonferroni")
    parents = sorted({a for a, b in learned["edges"] if b == TARGET})
    ref = REFERENCE if any(e.name == REFERENCE for e in train) else train[0].name
    sem = fit_target_sem(train, TARGET, parents,
                         reference_experiment=ref, reference_arm=REFERENCE_ARM)

    lever = held.target
    ls = local_slopes(train, lever)
    if len(ls) >= 2:
        cols = [c for c in chamber.MANIPULABLE if c != lever]
        target_cfg = config_vector(held, lever, cols)
        mats = np.array([config_vector(e, lever, cols) for _, e, _ in ls])
        # standardize by pooled training spread (fixed, no tuning)
        scale = np.std(mats, axis=0) + 1e-9
        d = np.linalg.norm((mats - target_cfg) / scale, axis=1)
        w = np.exp(-d / BANDWIDTH) * np.array([n for _, _, n in ls])
        if w.sum() > 0 and lever in sem.effects:
            slope = float(np.average([s for s, _, _ in ls], weights=w))
            # overwrite the lever's slope in the SEM (same reference point)
            sem.effects[lever].slope = slope

    return [sem.p_fail({lever: v}, threshold=threshold)
            for v in (held.x_low, held.x_high)]


def main():
    experiments = chamber.load_experiments()
    threshold = threshold_of(experiments)
    print(f"28 experiments, threshold={threshold:.2f}, prereg docs/prereg_regime.md", flush=True)

    rows = []
    for i, held in enumerate(experiments):
        train = [e for e in experiments if e.name != held.name]
        assert_isolated(held, train)

        p_static = fit_static(train, held, threshold)
        p_regime = fit_regime_aware(train, held, threshold)

        x = held.frame[held.target].to_numpy(float)
        y = held.frame[TARGET].to_numpy(float)
        for j, (arm, mask, val) in enumerate((
            ("low", x < held.x_high, held.x_low),
            ("high", x >= held.x_high, held.x_high),
        )):
            g = y[mask]
            g = g[~np.isnan(g)]
            rows.append({
                "experiment": held.name,
                "lever": held.target,
                "arm": arm,
                "observed": float(np.mean(g > threshold)) if len(g) else 0.0,
                "n": int(len(g)),
                "static": round(float(p_static[j]), 4),
                "regime_aware": round(float(p_regime[j]), 4),
            })
        if (i + 1) % 7 == 0:
            print(f"  fold {i+1}/28", flush=True)

    obs = np.array([r["observed"] for r in rows])
    static = np.array([r["static"] for r in rows])
    regime = np.array([r["regime_aware"] for r in rows])

    def summ(p, name):
        return {
            "mae": round(float(np.mean(np.abs(p - obs))), 4),
            "brier": round(float(np.mean((p - obs) ** 2)), 4),
            "spearman": round(float(stats.spearmanr(p, obs).statistic), 4)
            if len(np.unique(p)) > 1 and len(np.unique(obs)) > 1 else 0.0,
        }

    metrics = {"static": summ(static, "static"), "regime_aware": summ(regime, "regime")}
    # Paired bootstrap on MAE(static) - MAE(regime), positive means regime better
    rng = np.random.default_rng(SEED)
    es, er = np.abs(static - obs), np.abs(regime - obs)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(obs), len(obs))
        diffs.append(float(np.mean(es[idx] - er[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ci = [round(float(lo), 4), round(float(hi), 4)]
    ship = lo > 0  # fixed in prereg: CI entirely above 0

    # Per-lever MAE (hatch is the declared risk)
    lever = {}
    for name in sorted({r["lever"] for r in rows}):
        rs = [r for r in rows if r["lever"] == name]
        lever[name] = {
            "static_mae": round(float(np.mean([abs(r["static"] - r["observed"]) for r in rs])), 4),
            "regime_mae": round(float(np.mean([abs(r["regime_aware"] - r["observed"]) for r in rs])), 4),
        }

    payload = {
        "dataset": "Causal Chambers wt_validate_v1",
        "prereg": "docs/prereg_regime.md",
        "protocol": "strict LOEO; KS structure + SEM re-fit inside each fold; isolation asserted",
        "n_experiments": 28, "n_predictions": len(rows),
        "threshold": round(threshold, 4), "bandwidth": BANDWIDTH, "n_boot": N_BOOT,
        "metrics": metrics,
        "paired_mae_static_minus_regime_ci95": ci,
        "ship_rule_passed": bool(ship),
        "placement": "headline" if ship else "limitation",
        "lever_mae": lever,
        "arms": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nstatic:      {metrics['static']}")
    print(f"regime-aware:{metrics['regime_aware']}")
    print(f"paired MAE(static-regime) CI95={ci} -> ship={ship}")
    for name, d in sorted(lever.items()):
        print(f"  {name:10s} static {d['static_mae']:.4f} -> regime {d['regime_mae']:.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
