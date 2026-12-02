"""Statement-format lever-effect table (prereg: docs/prereg_lever_effects.md).

For each controllable lever, change it by -10% and -20% from its reference
value and report the predicted change in P(fail) with a bootstrap CI.
A lever is flagged "negligible" if the 95% CI includes 0 OR the mean change
is below epsilon (0.01, fixed in the prereg before this run).

All thresholds fixed before the run. Ground truth not used for selection.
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
from src.chamber_sem import fit_target_sem

OUT = ROOT / "results" / "lever_effects.json"
TARGET = "mic"
REFERENCE = "validate_load_in_mic"
REFERENCE_ARM = "high"
THRESHOLD_Q = 0.90
CHANGES = (-0.10, -0.20)
EPSILON = 0.01
N_BOOT = 200
SEED = 0

# Levers the fix engine actually considers (ancestors of mic we discovered).
# Read from chamber_fix.json rather than hardcoded, so the table follows the model.
FIX = ROOT / "results" / "chamber_fix.json"


def threshold_of(experiments):
    vals = np.concatenate([
        e.frame[TARGET].dropna().to_numpy(float)
        for e in experiments if TARGET in e.frame.columns])
    return float(np.percentile(vals, 100 * THRESHOLD_Q))


def reference_state(experiments):
    ref_exp = next(e for e in experiments if e.name == REFERENCE)
    ref_df = ref_exp.frame[ref_exp.frame[ref_exp.target] >= ref_exp.x_high]
    return {p: float(ref_df[p].mean()) for p in chamber.MANIPULABLE if p in ref_df}


def fit_and_predict(experiments, threshold, ref_state, levers, changes):
    learned = chamber.learn_graph(experiments, statistic="ks", correction="bonferroni")
    parents = sorted({a for a, b in learned["edges"] if b == TARGET})
    sem = fit_target_sem(experiments, TARGET, parents,
                         reference_experiment=REFERENCE, reference_arm=REFERENCE_ARM)
    p0 = sem.p_fail({}, threshold=threshold)
    out = {}
    for lever in levers:
        if lever not in parents:
            out[lever] = {"in_discovered_graph": False, "changes": {}}
            continue
        base = ref_state.get(lever, 0.0)
        out[lever] = {"in_discovered_graph": True, "reference_value": round(base, 4),
                      "changes": {}}
        for ch in changes:
            value = base * (1.0 + ch)
            p1 = sem.p_fail({lever: value}, threshold=threshold)
            out[lever]["changes"][str(ch)] = {
                "value": round(value, 4),
                "p0": round(p0, 4),
                "p1": round(p1, 4),
                "delta": round(p1 - p0, 4),
            }
    return out


def main():
    experiments = chamber.load_experiments()
    threshold = threshold_of(experiments)
    ref_state = reference_state(experiments)

    # Follow the levers the shipped fix engine uses (discovered ancestors).
    fix = json.loads(FIX.read_text())
    levers = sorted(fix["levers"]["discovered_parents"])
    print(f"Chambers: {len(experiments)} experiments, {len(levers)} levers, "
          f"threshold={threshold:.2f}", flush=True)

    point = fit_and_predict(experiments, threshold, ref_state, levers, CHANGES)
    p0_base = point[levers[0]]["changes"][str(CHANGES[0])]["p0"] if levers else 0.0

    # Bootstrap over experiments: resample experiments with replacement, re-fit.
    rng = np.random.default_rng(SEED)
    boot = {lev: {str(ch): [] for ch in CHANGES} for lev in levers}
    for b in range(N_BOOT):
        sample = [experiments[i] for i in rng.integers(0, len(experiments), len(experiments))]
        try:
            rep = fit_and_predict(sample, threshold, ref_state, levers, CHANGES)
        except Exception:
            continue
        for lev in levers:
            for ch in CHANGES:
                cell = rep.get(lev, {}).get("changes", {}).get(str(ch))
                if cell:
                    boot[lev][str(ch)].append(cell["delta"])
        if (b + 1) % 50 == 0:
            print(f"  bootstrap {b+1}/{N_BOOT}", flush=True)

    result = {}
    for lev in levers:
        result[lev] = {"in_discovered_graph": point[lev]["in_discovered_graph"],
                       "reference_value": point[lev].get("reference_value"),
                       "changes": {}}
        for ch in CHANGES:
            cell = point[lev]["changes"].get(str(ch), {})
            arr = np.array(boot[lev][str(ch)])
            if len(arr) >= 10:
                lo, hi = np.percentile(arr, [2.5, 97.5])
            else:
                lo = hi = cell.get("delta", 0.0)
            delta = cell.get("delta", 0.0)
            negligible = bool((lo <= 0 <= hi) or abs(delta) < EPSILON)
            result[lev]["changes"][str(ch)] = {
                **cell,
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "negligible": negligible,
            }

    # Prereg ship-rule checks (qualitative, fixed before run)
    def delta(lev, ch):
        return result[lev]["changes"][str(ch)]["delta"]
    checks = {
        "load_in_nontrivial": abs(delta("load_in", -0.20)) >= EPSILON,
        "load_out_nontrivial": abs(delta("load_out", -0.20)) >= EPSILON,
        "v_mic_nontrivial": abs(delta("v_mic", -0.20)) >= EPSILON,
        "hatch_visible": ("hatch" in result and
                          abs(result["hatch"]["changes"][str(-0.20)]["ci_high"] -
                              result["hatch"]["changes"][str(-0.20)]["ci_low"]) > 0.05),
    }
    ship = all(checks.values())

    payload = {
        "dataset": "Causal Chambers wt_validate_v1",
        "prereg": "docs/prereg_lever_effects.md",
        "failure_threshold": round(threshold, 4),
        "changes": list(CHANGES),
        "epsilon": EPSILON,
        "n_boot": N_BOOT,
        "seed": SEED,
        "levers": result,
        "ship_rule_checks": checks,
        "placement": "fix_tab" if ship else "limitation",
        "notes": ["Statements generated from this JSON only",
                  "bootstrap re-fits structure and SEM inside each resample"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print("\n=== LEVER EFFECTS (change -20%) ===")
    for lev, d in result.items():
        c = d["changes"][str(-0.20)]
        print(f"  {lev:10s} P(fail) {c['p0']:.4f} -> {c['p1']:.4f} "
              f"delta={c['delta']:+.4f} CI[{c['ci_low']:+.4f},{c['ci_high']:+.4f}] "
              f"{'negligible' if c['negligible'] else ''}")
    print(f"Ship checks: {checks} -> {payload['placement']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
