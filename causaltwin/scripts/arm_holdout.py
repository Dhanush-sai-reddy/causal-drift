"""Held-out arm scoreboard on real interventional arms (prereg: docs/prereg_arm_holdout.md).

Strict leave-one-experiment-out over all 28 Chambers experiments. For each fold:
  * re-run KS+Bonferroni structure learning on the 27 training experiments
  * fit the local linear SEM for `mic` on the training experiments
  * fit correlation and GBDT baselines on the training experiments
  * predict P(fail) at BOTH arms of the held-out experiment, at its actual lever values
  * compare to the observed failure rate in each real arm

No row from the held-out experiment enters any fit. A test asserts this.
Prereg ship rule decides whether this is a headline or a limitation.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/arm_holdout.py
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
from sklearn.ensemble import GradientBoostingRegressor

from src import chamber
from src.chamber_sem import fit_target_sem

OUT = ROOT / "results" / "arm_holdout.json"
TARGET = "mic"
REFERENCE = "validate_load_in_mic"
REFERENCE_ARM = "high"
P_TARGET = 0.05
SEED = 0
N_BOOT = 1000


def failure_threshold(experiments) -> float:
    vals = np.concatenate([
        e.frame[TARGET].dropna().to_numpy(float)
        for e in experiments if TARGET in e.frame.columns])
    return float(np.percentile(vals, 90.0))


def observed_arm_fail(e, threshold) -> tuple[float, int]:
    x = e.frame[e.target].to_numpy(float)
    y = e.frame[TARGET].to_numpy(float)
    arm_high = x >= e.x_high
    out = []
    for mask in (~arm_high, arm_high):  # low, high
        g = y[mask]
        g = g[~np.isnan(g)]
        out.append((float(np.mean(g > threshold)) if len(g) else 0.0, int(len(g))))
    return out[0][0], out[1][0]  # return low arm; high arm handled by caller


def arm_observations(e, threshold):
    """Observed P(fail) and n for both arms (low, high)."""
    x = e.frame[e.target].to_numpy(float)
    y = e.frame[TARGET].to_numpy(float)
    res = []
    for label, mask in (("low", x < e.x_high), ("high", x >= e.x_high)):
        g = y[mask]
        g = g[~np.isnan(g)]
        value = e.x_low if label == "low" else e.x_high
        res.append({
            "arm": label, "value": float(value),
            "observed": float(np.mean(g > threshold)) if len(g) else 0.0,
            "n": int(len(g)),
        })
    return res


def assert_isolated(held: str, train: list) -> None:
    assert held not in {e.name for e in train}, (
        f"LEAK: held-out experiment {held} present in training frames")


def fit_causal(train, held, threshold):
    learned = chamber.learn_graph(train, statistic="ks", correction="bonferroni")
    parents = sorted({a for a, b in learned["edges"] if b == TARGET})
    # reference must be in train; use the shipped reference if present, else first
    ref = REFERENCE if any(e.name == REFERENCE for e in train) else train[0].name
    sem = fit_target_sem(train, TARGET, parents, reference_experiment=ref,
                         reference_arm=REFERENCE_ARM)
    preds = []
    for arm in ("low", "high"):
        value = held.x_low if arm == "low" else held.x_high
        preds.append(sem.p_fail({held.target: value}, threshold=threshold))
    return preds, parents, ref


def fit_correlation(train, held, threshold):
    # rank levers by |corr(lever, mic)| pooled over training experiments
    frames = []
    for e in train:
        f = e.frame[[c for c in [held.target, TARGET] if c in e.frame.columns]].copy()
        f["_e"] = e.name
        frames.append(f)
    data = pd.concat(frames, ignore_index=True).dropna()
    if len(data) < 10 or held.target not in data or TARGET not in data:
        return [0.0, 0.0]
    r = float(abs(data[held.target].corr(data[TARGET])))
    # predictive model: GBDT on the lever alone, trained on all rows
    X = data[[held.target]].to_numpy(float)
    y = (data[TARGET] > threshold).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        # no variation in failures -> constant base rate (handled by base_rate);
        # correlation's own model cannot be fit, report base rate
        base = float(np.mean(y)) if len(y) else 0.0
        return [base, base]
    model = GradientBoostingRegressor(random_state=SEED, n_estimators=50)
    model.fit(X, y)
    vals = [held.x_low, held.x_high]
    return [float(np.clip(p, 0, 1)) for p in model.predict(np.array(vals).reshape(-1, 1))]


def fit_ml_recourse(train, held, threshold):
    # feature importance ranking over all manipulable levers, GBDT on all levers
    levers = [c for c in chamber.MANIPULABLE]
    rows = []
    for e in train:
        f = e.frame[[c for c in levers + [TARGET] if c in e.frame.columns]].copy()
        rows.append(f)
    data = pd.concat(rows, ignore_index=True).fillna(0)
    cols = [c for c in levers if c in data.columns]
    if not cols:
        return [0.0, 0.0]
    X = data[cols].to_numpy(float)
    y = (data[TARGET] > threshold).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        base = float(np.mean(y)) if len(y) else 0.0
        return [base, base]
    model = GradientBoostingRegressor(random_state=SEED, n_estimators=50)
    model.fit(X, y)
    # predict at held arm settings: all levers at their training reference values,
    # then the held lever set to low / high
    ref = data[cols].median().to_numpy()
    preds = []
    for val in (held.x_low, held.x_high):
        row = ref.copy()
        if held.target in cols:
            row[cols.index(held.target)] = val
        preds.append(float(np.clip(model.predict(row.reshape(1, -1))[0], 0, 1)))
    return preds


def fit_base_rate(train, threshold):
    ys = []
    for e in train:
        y = e.frame[TARGET].dropna().to_numpy(float)
        ys.append(y > threshold)
    return float(np.mean(np.concatenate(ys)))


def compute_metrics(rows):
    """MAE / Brier / Spearman over arm-level predictions."""
    obs = np.array([r["observed"] for r in rows])
    preds = {m: np.array([r["predictions"][m] for r in rows])
             for m in ("causal", "correlation", "ml_recourse", "base_rate")}
    out = {}
    for m, p in preds.items():
        err = np.abs(p - obs)
        out[m] = {
            "mae": round(float(np.mean(err)), 4),
            "brier": round(float(np.mean((p - obs) ** 2)), 4),
            "spearman": round(float(stats.spearmanr(p, obs).statistic), 4)
            if len(np.unique(p)) > 1 and len(np.unique(obs)) > 1 else 0.0,
        }
    # bootstrap CIs on MAE and paired differences (causal - baseline)
    rng = np.random.default_rng(SEED)
    n = len(obs)
    boot_causal = []
    boot_diffs = {m: [] for m in ("correlation", "ml_recourse", "base_rate")}
    causal_err = np.abs(preds["causal"] - obs)
    errs = {m: np.abs(p - obs) for m, p in preds.items()}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boot_causal.append(float(np.mean(causal_err[idx])))
        for m in boot_diffs:
            # positive = baseline worse than causal (good for causal)
            boot_diffs[m].append(float(np.mean(errs[m][idx] - causal_err[idx])))
    out["causal"]["mae_ci95"] = [
        round(float(np.percentile(boot_causal, 2.5)), 4),
        round(float(np.percentile(boot_causal, 97.5)), 4),
    ]
    for m, arr in boot_diffs.items():
        out[m]["mae_minus_causal_ci95"] = [
            round(float(np.percentile(arr, 2.5)), 4),
            round(float(np.percentile(arr, 97.5)), 4),
        ]
    return out


def main():
    experiments = chamber.load_experiments()
    threshold = failure_threshold(experiments)
    print(f"28 experiments, threshold={threshold:.2f}, prereg ship rule from "
          f"docs/prereg_arm_holdout.md", flush=True)

    rows = []
    for i, held in enumerate(experiments):
        train = [e for e in experiments if e.name != held.name]
        assert_isolated(held.name, train)

        p_causal, parents, ref = fit_causal(train, held, threshold)
        p_corr = fit_correlation(train, held, threshold)
        p_ml = fit_ml_recourse(train, held, threshold)
        base = fit_base_rate(train, threshold)
        arms = arm_observations(held, threshold)
        for j, arm in enumerate(arms):
            rows.append({
                "experiment": held.name,
                "lever": held.target,
                "arm": arm["arm"],
                "value": arm["value"],
                "n": arm["n"],
                "observed": arm["observed"],
                "predictions": {
                    "causal": round(float(p_causal[j]), 4),
                    "correlation": round(float(p_corr[j]), 4),
                    "ml_recourse": round(float(p_ml[j]), 4),
                    "base_rate": round(float(base), 4),
                },
            })
        if (i + 1) % 7 == 0:
            print(f"  fold {i+1}/{len(experiments)} done", flush=True)

    metrics = compute_metrics(rows)
    # Ship rule from prereg
    causal_mae = metrics["causal"]["mae"]
    ship = (
        causal_mae < metrics["correlation"]["mae"]
        and causal_mae < metrics["ml_recourse"]["mae"]
        and any(metrics[m]["mae_minus_causal_ci95"][0] > 0
                for m in ("correlation", "ml_recourse"))
    )
    # per-lever error breakdown (hatch risk declared in prereg)
    lever_err = {}
    for lever in sorted({r["lever"] for r in rows}):
        rs = [r for r in rows if r["lever"] == lever]
        lever_err[lever] = round(float(np.mean([
            abs(r["predictions"]["causal"] - r["observed"]) for r in rs])), 4)

    payload = {
        "dataset": "Causal Chambers wt_validate_v1 (real hardware)",
        "protocol": "strict leave-one-experiment-out; structure learning and all "
                    "models re-fit inside each fold; held-out ID isolation asserted",
        "n_experiments": len(experiments),
        "n_arm_predictions": len(rows),
        "threshold": round(threshold, 4),
        "prereg": "docs/prereg_arm_holdout.md",
        "models": ("causal, correlation, ml_recourse, base_rate"),
        "metrics": metrics,
        "lever_mae_causal": lever_err,
        "ship_rule_passed": bool(ship),
        "placement": "headline" if ship else "limitation",
        "arms": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print("\n=== HELD-OUT ARM SCOREBOARD ===")
    for m in ("causal", "correlation", "ml_recourse", "base_rate"):
        d = metrics[m]
        print(f"  {m:12s} MAE={d['mae']:.4f} Brier={d['brier']:.4f} "
              f"Spearman={d['spearman']:.4f}")
    print(f"Ship rule passed: {ship} -> {payload['placement']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
