"""The CausalTwin fix engine, run on real Causal Chambers wind-tunnel data.

The demo question: the wind tunnel's acoustic output (the `mic` sensor) is
above its acceptable level.  Which controllable knob should we move, how far,
and is that the smallest change that works?

Everything here is derived from the randomised interventions in the dataset.
No ground-truth edge is used to pick a lever: the levers come from the graph
we DISCOVERED (src/chamber.py), and the effect sizes come from the
randomised contrasts in the experiments.

Fair comparison
---------------
Each method uses ONLY its own information, and every proposal is then judged
by BOTH evaluators, so neither side can be accused of being graded on its
own homework:

  causal        levers from the discovered graph, effect sizes from the
                randomised contrasts, evaluated with the structural equation
                model it built.
  correlation  levers from pooled correlation with the target, evaluated
                with a gradient-boosted regressor on the pooled data.
  ml_recourse  levers from that regressor's feature importances, evaluated
                with the same regressor.

The causal proposal is also scored with the regressor and the baseline
proposals are also scored with the structural model, so the table shows
whether a ranking survives being judged by the other side's yardstick.

The final section is the part that matters: we check the engine's predicted
effect sizes against the arms of the dataset that were actually run, so the
causal model is verified on real physical data rather than on itself.

Writes causaltwin/results/chamber_fix.json.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber_fix.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    AUTHORS_THRESHOLD, GROUND_TRUTH_EDGES, MANIPULABLE, learn_graph,
    load_experiments,
)
from src.chamber_sem import fit_target_sem  # noqa: E402

RESULTS = ROOT / "results"

TARGET = "mic"
P_TARGET = 0.05          # the risk we are willing to accept
REFERENCE = "validate_load_in_mic"
REFERENCE_ARM = "high"   # the tunnel is running at load_in = 1
FAILURE_QUANTILE = 0.90  # failure = mic above the 90th percentile of all data
SETTINGS_PER_LEVER = 21
MAX_LEVERS = 2


# ----------------------------------------------------------------- data helpers
def failure_threshold(experiments) -> float:
    """The acoustic level above which we call the run a failure.

    Defined as the 90th percentile of every observed mic value, so the
    threshold is read off the data rather than chosen by hand.
    """
    values = np.concatenate([
        e.frame[TARGET].dropna().to_numpy(float)
        for e in experiments if TARGET in e.frame.columns])
    return float(np.percentile(values, 100.0 * FAILURE_QUANTILE))


def pooled_frame(experiments) -> pd.DataFrame:
    """All the sensor readings in one frame, for the predictive baselines."""
    frames = [e.frame for e in experiments if TARGET in e.frame.columns]
    return pd.concat(frames, ignore_index=True)


def candidate_settings(low: float, high: float) -> list[float]:
    """Candidate new values for a lever, over the span it was randomised over."""
    if high < low:
        low, high = high, low
    if high == low:
        return [low]
    return [float(v) for v in np.linspace(low, high, SETTINGS_PER_LEVER)]


def lever_settings(experiments, name: str) -> tuple[float, float]:
    """The span over which a lever was randomised, from the experiments."""
    spans = [(e.x_low, e.x_high) for e in experiments if e.target == name]
    if not spans:
        return 0.0, 1.0
    return spans[0]


# ------------------------------------------------------- predictive (baseline)
class PredictiveModel:
    """A gradient-boosted regressor on the pooled data, with recourse support.

    This is what a practitioner has when they have no causal model: a good
    predictor of the outcome, no knowledge of which variable is a cause.
    """

    def __init__(self, frame: pd.DataFrame, seed: int = 0):
        from sklearn.ensemble import GradientBoostingRegressor
        cols = [c for c in MANIPULABLE if c in frame.columns]
        joint = frame[cols + [TARGET]].dropna()
        self.cols = cols
        self.X = joint[cols].reset_index(drop=True)
        self.y = joint[TARGET].to_numpy(float)
        self.model = GradientBoostingRegressor(random_state=seed, n_estimators=200)
        self.model.fit(self.X, self.y)
        self.importances = self.model.feature_importances_

    def importance_ranking(self) -> list[tuple[str, float]]:
        order = np.argsort(-self.importances)
        return [(self.cols[i], float(self.importances[i])) for i in order]

    def p_fail(self, interventions: dict[str, float], threshold: float) -> float:
        """P(target > threshold) if the given levers were set to new values.

        Standard recourse evaluation: copy the observed rows, overwrite the
        intervened columns, predict the outcome for every row, and report the
        fraction of predictions above the threshold.
        """
        frame = self.X.copy()
        for name, value in interventions.items():
            if name in frame.columns:
                frame[name] = value
        predictions = self.model.predict(frame)
        return float(np.mean(predictions > threshold))


def pooled_correlation_ranking(frame: pd.DataFrame) -> list[tuple[str, float]]:
    """Rank every manipulable variable by correlation with the target.

    The correlation is computed on the pooled data, which is exactly what a
    practitioner without a causal model has: no knowledge of which
    experiments intervened on what, and no direction information.
    """
    scores: list[tuple[str, float]] = []
    for name in MANIPULABLE:
        if name not in frame.columns:
            continue
        joint = frame[[name, TARGET]].dropna()
        if len(joint) < 10 or joint[name].std() <= 0:
            continue
        scores.append((name, float(joint[name].corr(joint[TARGET]))))
    scores.sort(key=lambda kv: -abs(kv[1]))
    return scores


# --------------------------------------------------------------- search helpers
class CostModel:
    """cost = sum over i of c_i * |delta_i| / range_i

    A lever moved across its whole randomised range costs 1.  The range is
    the span the lever was actually randomised over, so the cost is in
    units of "fraction of the usable range moved".
    """

    def __init__(self, settings: dict[str, list[float]],
                 reference_values: dict[str, float]):
        self.settings = settings
        self.reference_values = reference_values

    def __call__(self, interventions: dict[str, float]) -> float:
        total = 0.0
        for name, value in interventions.items():
            options = self.settings.get(name)
            if not options:
                continue
            span = max(options) - min(options)
            if span <= 0:
                continue
            ref = self.reference_values.get(name, 0.0)
            total += abs(value - ref) / span
        return float(total)


def search_fix(evaluate, levers: list[str],
               settings: dict[str, list[float]],
               cost_model: CostModel,
               reference_values: dict[str, float],
               threshold: float,
               p_target: float = P_TARGET,
               max_levers: int = MAX_LEVERS) -> dict | None:
    """Cheapest intervention set that brings the evaluated risk under target.

    `evaluate` maps a candidate intervention dict to a failure probability.
    """
    options = [(name, settings[name]) for name in levers if name in settings]
    best: dict | None = None
    for size in range(1, max_levers + 1):
        for combo in itertools.combinations(options, size):
            for values in itertools.product(*[o[1] for o in combo]):
                interventions = {o[0]: v for o, v in zip(combo, values)}
                if all(abs(v - reference_values.get(o[0], 0.0)) < 1e-12
                       for o, v in zip(combo, values)):
                    continue
                p = evaluate(interventions)
                if p >= p_target:
                    continue
                cost = cost_model(interventions)
                if best is None or cost < best["cost"] - 1e-12:
                    best = {"interventions": interventions, "cost": cost,
                            "p_fail": p, "n_levers": size}
        if best is not None and size == 1:
            break
    return best


def verify_proposal_against_real_arms(experiments, sem, proposal: dict,
                                      reference_values: dict[str, float],
                                      threshold: float) -> list[dict]:
    """Check a proposal against the real arms in the direction it moved.

    The experimenters ran each lever at two settings.  If a method says
    "turn the lever down", the dataset contains an arm with the lever at its
    lower setting, and we can report what actually happened there: the
    observed failure rate and the observed mean.  This turns "our model says
    the baseline is wrong" into "the baseline's own recommendation was run,
    and here is what happened".
    """
    checks = []
    for lever, value in proposal.items():
        ref = reference_values.get(lever)
        if ref is None:
            continue
        if abs(value - ref) < 1e-12:
            continue
        direction = "low" if value < ref else "high"
        for exp in experiments:
            if exp.target != lever or TARGET not in exp.frame.columns:
                continue
            y = exp.frame[TARGET].to_numpy(float)
            x = exp.frame[exp.target].to_numpy(float)
            mask = x < exp.x_high if direction == "low" else x >= exp.x_high
            group = y[mask]
            group = group[~np.isnan(group)]
            if len(group) < 5:
                continue
            arm_value = exp.x_low if direction == "low" else exp.x_high
            predicted_mu = sem.mu({lever: arm_value})
            predicted_rate = (
                float(1.0 - stats.norm.cdf((threshold - predicted_mu) / sem.sigma))
                if sem.sigma > 0 else 0.0)
            checks.append({
                "lever": lever,
                "recommended_value": round(float(value), 4),
                "reference_value": round(float(ref), 4),
                "direction": direction,
                "experiment": exp.name,
                "arm_value": float(arm_value),
                "n_rows": int(len(group)),
                "observed_mean": round(float(np.mean(group)), 3),
                "observed_p_fail": round(float(np.mean(group > threshold)), 4),
                "sem_predicted_mean": round(float(predicted_mu), 3),
                "sem_predicted_p_fail": round(predicted_rate, 4),
            })
    return checks


def main() -> int:
    print("loading experiments and discovering the graph ...")
    experiments = load_experiments()
    graph = learn_graph(experiments, threshold=AUTHORS_THRESHOLD)
    learned = set(graph["edges"])
    print(f"  graph: {len(learned)} edges discovered")

    threshold = failure_threshold(experiments)
    print(f"  failure threshold (mic above p{FAILURE_QUANTILE:.0%} of all data): "
          f"{threshold:.2f}")

    parents = sorted({a for a, b in learned if b == TARGET})
    true_parents = sorted({a for a, b in GROUND_TRUTH_EDGES if b == TARGET})
    print(f"  discovered parents of {TARGET}: {parents}")
    print(f"  ground-truth parents of {TARGET}: {true_parents}")

    print("\nfitting the local linear SEM (causal method's own model) ...")
    sem = fit_target_sem(experiments, TARGET, parents,
                          reference_experiment=REFERENCE,
                          reference_arm=REFERENCE_ARM)
    print(f"  reference: {REFERENCE} arm={REFERENCE_ARM}, "
          f"mu_ref={sem.mu_ref:.2f}, sigma={sem.sigma:.2f}")
    for name, effect in sem.effects.items():
        print(f"    {name:14s} slope={effect.slope:+10.4f} per unit   "
              f"(x in [{effect.x_low:g}, {effect.x_high:g}], "
              f"p={effect.p_value:.2e})")

    p0 = sem.p_fail(None, threshold)
    print(f"\n  P({TARGET} > {threshold:.1f}) at the reference point: {p0:.4f}")

    # Settings available for every manipulable lever.
    all_settings = {name: candidate_settings(*lever_settings(experiments, name))
                    for name in MANIPULABLE}
    # The SEM's reference point values, for levers the SEM knows about.
    reference_values = dict(sem.reference_values)
    for name in MANIPULABLE:
        reference_values.setdefault(name, float(np.median(all_settings[name])))
    cost_model = CostModel(all_settings, reference_values)

    print("\nbuilding the predictive baseline model ...")
    frame = pooled_frame(experiments)
    predictive = PredictiveModel(frame)
    corr_ranking = pooled_correlation_ranking(frame)
    ml_ranking = predictive.importance_ranking()
    print(f"  correlation top 3  : {[(n, round(c, 4)) for n, c in corr_ranking[:3]]}")
    print(f"  ml importance top 3: {[(n, round(v, 4)) for n, v in ml_ranking[:3]]}")

    # --- the causal method -------------------------------------------------
    print("\ncausal method (levers = discovered ancestors, SEM evaluation) ...")
    causal_fix = search_fix(
        evaluate=lambda iv: sem.p_fail(iv, threshold),
        levers=parents, settings=all_settings, cost_model=cost_model,
        reference_values=reference_values, threshold=threshold)
    if causal_fix is None:
        print("  !! no one or two lever intervention reaches the target risk")
        return 1
    print(f"  fix: {causal_fix['interventions']}")
    print(f"  cost={causal_fix['cost']:.4f}  "
          f"P(fail)={causal_fix['p_fail']:.4f}")

    # --- the baselines -----------------------------------------------------
    def run_baseline(ranking: list[tuple[str, float]]) -> dict:
        candidates = [n for n, _ in ranking[:MAX_LEVERS]]
        fix = search_fix(
            evaluate=lambda iv: predictive.p_fail(iv, threshold),
            levers=candidates, settings=all_settings, cost_model=cost_model,
            reference_values=reference_values, threshold=threshold)
        out = {"ranking_top": [(n, round(v, 4)) for n, v in ranking[:6]],
               "candidates_allowed": candidates}
        if fix is None:
            out["found_fix"] = False
            out["cost"] = None
            out["p_fail_predictive"] = None
            out["p_fail_sem"] = None
        else:
            out["found_fix"] = True
            out["interventions"] = fix["interventions"]
            out["cost"] = round(fix["cost"], 4)
            out["p_fail_predictive"] = round(fix["p_fail"], 4)
            out["p_fail_sem"] = round(
                sem.p_fail(fix["interventions"], threshold), 4)
            out["n_levers"] = fix["n_levers"]
        return out

    print("\nbaselines (own information only, GBDT evaluation) ...")
    corr = run_baseline(corr_ranking)
    ml = run_baseline(ml_ranking)
    for label, res in (("correlation", corr), ("ml_recourse", ml)):
        print(f"  {label:12s} found_fix={res['found_fix']} "
              f"cost={res.get('cost')} "
              f"P(fail|predictive)={res.get('p_fail_predictive')} "
              f"P(fail|sem)={res.get('p_fail_sem')}")

    # Judge every proposal with both evaluators.
    causal_scored = {
        "interventions": causal_fix["interventions"],
        "cost": round(causal_fix["cost"], 4),
        "p_fail_sem": round(causal_fix["p_fail"], 4),
        "p_fail_predictive": round(
            predictive.p_fail(causal_fix["interventions"], threshold), 4),
    }
    print("\nall proposals, judged by BOTH evaluators:")
    print(f"  causal        cost={causal_scored['cost']:.4f} "
          f"P|sem={causal_scored['p_fail_sem']:.4f} "
          f"P|predictive={causal_scored['p_fail_predictive']:.4f}")
    for label, res in (("correlation", corr), ("ml_recourse", ml)):
        if res.get("found_fix"):
            print(f"  {label:12s} cost={res['cost']:.4f} "
                  f"P|sem={res['p_fail_sem']:.4f} "
                  f"P|predictive={res['p_fail_predictive']:.4f}")

    print("\nvalidation: estimated effect size vs what the experiments showed")
    effect_checks = validate_effect_sizes(sem, experiments)
    for c in effect_checks:
        print(f"  {c['experiment']:34s} {c['lever']:10s} "
              f"observed delta={c['observed_delta']:9.2f}  "
              f"predicted delta={c['predicted_delta']:9.2f}  "
              f"rel err={c['relative_error']:.4f}")

    print("\nvalidation: the recommendation against the real arms")
    real_arm_checks = validate_fix_against_real_arm(
        sem, experiments, causal_fix["interventions"], threshold)
    for c in real_arm_checks:
        print(f"  {c['experiment']:34s} {c['lever']:10s} {c['arm']:5s} "
              f"observed P(fail)={c['observed_p_fail']:.4f} "
              f"predicted={c['predicted_p_fail']:.4f}")

    print("\nDECISIVE CHECK: each method's recommendation against the real arm "
          "in the direction it moved")
    proposals = {
        "causal": causal_fix["interventions"],
        "correlation": corr.get("interventions") or {},
        "ml_recourse": ml.get("interventions") or {},
    }
    arm_verification = {}
    for name, proposal in proposals.items():
        checks = verify_proposal_against_real_arms(
            experiments, sem, proposal, reference_values, threshold)
        arm_verification[name] = checks
        if not checks:
            print(f"  {name:12s} no real arm in that direction")
            continue
        obs = [c["observed_p_fail"] for c in checks]
        print(f"  {name:12s} proposal={proposal}")
        for c in checks:
            print(f"      {c['experiment']:34s} {c['lever']:10s} "
                  f"{c['direction']:5s} arm={c['arm_value']:g} n={c['n_rows']:4d} "
                  f"observed P(fail)={c['observed_p_fail']:.4f}  "
                  f"SEM predicted={c['sem_predicted_p_fail']:.4f}")

    rel_errors = [c["relative_error"] for c in effect_checks
                  if c["observed_delta"] != 0]
    median_rel = float(np.median(rel_errors)) if rel_errors else None
    within_20 = sum(1 for e in rel_errors if e <= 0.20)

    payload = {
        "dataset": "Causal Chambers - wind tunnel standard (wt_validate_v1)",
        "target": TARGET,
        "failure_definition": f"{TARGET} above the {FAILURE_QUANTILE:.0%} "
                              f"percentile of all observed values "
                              f"({threshold:.2f})",
        "p_target": P_TARGET,
        "threshold": round(threshold, 4),
        "reference": {
            "experiment": REFERENCE,
            "arm": REFERENCE_ARM,
            "mu_ref": round(sem.mu_ref, 4),
            "sigma": round(sem.sigma, 4),
            "p_fail_at_reference": round(p0, 4),
            "n_rows": sem.n_reference_rows,
            "reference_values": sem.reference_values,
        },
        "levers": {
            "source": "ancestors of the target in the graph we discovered, "
                      "not from the ground truth",
            "discovered_parents": parents,
            "ground_truth_parents": true_parents,
            "missing_vs_truth": sorted(set(true_parents) - set(parents)),
        },
        "effects": {
            name: {
                "slope": round(effect.slope, 6),
                "x_low": effect.x_low,
                "x_high": effect.x_high,
                "n_experiments": effect.n_experiments,
                "experiments": effect.experiments,
                "p_value": float(f"{effect.p_value:.6g}"),
            }
            for name, effect in sem.effects.items()
        },
        "causal": causal_scored,
        "baselines": {"correlation": corr, "ml_recourse": ml},
        "validation": {
            "note": "these arms were run by the experimenters, not by us",
            "effect_size_checks": effect_checks,
            "median_relative_effect_error": (
                round(median_rel, 4) if median_rel is not None else None),
            "n_checks_within_20pct": within_20,
            "n_checks": len(rel_errors),
            "real_arm_checks": real_arm_checks,
            "arm_verification": arm_verification,
        },
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "chamber_fix.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {out}")
    return 0


def validate_effect_sizes(sem, experiments) -> list[dict]:
    """Check the estimated causal effect of every lever against real arms.

    For each experiment that randomises a lever of the target, we compare
    the observed difference in the target between the two arms with the
    difference the SEM predicts from the estimated slope.  The arms were run
    by the experimenters, not by us.
    """
    checks = []
    for exp in experiments:
        if exp.target not in sem.effects:
            continue
        if TARGET not in exp.frame.columns:
            continue
        y = exp.frame[TARGET].to_numpy(float)
        x = exp.frame[exp.target].to_numpy(float)
        low = x < exp.x_high
        a, b = y[low], y[~low]
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if len(a) < 5 or len(b) < 5:
            continue
        observed_delta = float(np.mean(b) - np.mean(a))
        predicted_delta = sem.effects[exp.target].slope * (exp.x_high - exp.x_low)
        checks.append({
            "experiment": exp.name,
            "lever": exp.target,
            "x_low": exp.x_low,
            "x_high": exp.x_high,
            "n_low": int(len(a)),
            "n_high": int(len(b)),
            "observed_delta": round(observed_delta, 3),
            "predicted_delta": round(predicted_delta, 3),
            "abs_error": round(abs(predicted_delta - observed_delta), 3),
            "relative_error": round(
                abs(predicted_delta - observed_delta)
                / max(abs(observed_delta), 1e-9), 4),
        })
    return checks


def validate_fix_against_real_arm(sem, experiments,
                                   interventions: dict[str, float],
                                   threshold: float) -> list[dict]:
    """Check the recommended fix against the real arms nearest to it.

    For each lever we moved, we look at the experiments that randomised it
    and report the observed exceedance rate in each arm next to what the SEM
    predicts for that setting.
    """
    checks = []
    for exp in experiments:
        if exp.target not in interventions:
            continue
        if TARGET not in exp.frame.columns:
            continue
        y = exp.frame[TARGET].to_numpy(float)
        x = exp.frame[exp.target].to_numpy(float)
        for label, mask in (("low", x < exp.x_high),
                            ("high", x >= exp.x_high)):
            group = y[mask]
            group = group[~np.isnan(group)]
            if len(group) < 5:
                continue
            value = exp.x_low if label == "low" else exp.x_high
            predicted_mu = sem.mu({exp.target: value})
            predicted_rate = (
                float(1.0 - stats.norm.cdf((threshold - predicted_mu) / sem.sigma))
                if sem.sigma > 0 else 0.0)
            checks.append({
                "experiment": exp.name,
                "lever": exp.target,
                "arm": label,
                "arm_value": float(value),
                "n_rows": int(len(group)),
                "observed_mean": round(float(np.mean(group)), 3),
                "predicted_mean": round(float(predicted_mu), 3),
                "observed_p_fail": round(float(np.mean(group > threshold)), 4),
                "predicted_p_fail": round(predicted_rate, 4),
            })
    return checks


if __name__ == "__main__":
    sys.exit(main())
