"""Tests for the Causal Chambers fix engine.

These run against the real dataset, so they are the check that the demo
numbers in the pitch are reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import AUTHORS_THRESHOLD, GROUND_TRUTH_EDGES, learn_graph, load_experiments  # noqa: E402
from src.chamber_sem import fit_target_sem  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_chamber_fix import (  # noqa: E402
    REFERENCE, REFERENCE_ARM, TARGET, failure_threshold, search_fix,
)


@pytest.fixture(scope="module")
def experiments():
    return load_experiments()


@pytest.fixture(scope="module")
def sem(experiments):
    graph = learn_graph(experiments, threshold=AUTHORS_THRESHOLD)
    parents = sorted({a for a, b in graph["edges"] if b == TARGET})
    return fit_target_sem(experiments, TARGET, parents,
                           reference_experiment=REFERENCE,
                           reference_arm=REFERENCE_ARM), parents


def test_discovered_parents_match_the_ground_truth(sem):
    """The levers the engine is allowed to touch are exactly the real causes."""
    _, parents = sem
    truth = sorted({a for a, b in GROUND_TRUTH_EDGES if b == TARGET})
    assert parents == truth, f"discovered {parents}, truth {truth}"


def test_every_causal_effect_is_validated_by_a_real_arm(sem, experiments):
    """The estimated slope must match what the experiments actually showed.

    A lever's effect is confirmed when at least one randomised arm shows the
    same direction and a significant difference.  We also record the arms
    where the direction flips: that happens when the effect depends on the
    rest of the configuration, which is a real limitation of a single-slope
    model and is asserted on below so it cannot be forgotten.
    """
    import numpy as np
    from scipy import stats as st
    model, _ = sem
    flipped: list[str] = []
    for name, effect in model.effects.items():
        matching = [e for e in experiments if e.target == name]
        assert matching, f"{name} has no experiment to validate it against"
        confirmed = False
        for exp in matching:
            y = exp.frame[TARGET].to_numpy(float)
            x = exp.frame[name].to_numpy(float)
            low = x < exp.x_high
            a, b = y[low], y[~low]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) < 5 or len(b) < 5:
                continue
            observed = float(np.mean(b) - np.mean(a))
            predicted = effect.slope * (exp.x_high - exp.x_low)
            p = float(st.ks_2samp(a, b).pvalue)
            if p > 0.05:
                continue  # arm shows no effect, so it cannot contradict us
            if np.sign(observed) != np.sign(predicted):
                flipped.append(f"{name} in {exp.name}")
            else:
                confirmed = True
                assert abs(predicted) <= 3.0 * abs(observed) + 5.0, (
                    f"{name} in {exp.name}: observed {observed:.2f} vs "
                    f"predicted {predicted:.2f}")
        assert confirmed, f"{name}: no randomised arm confirmed its direction"
    # The one configuration-dependent case we know about is hatch, whose
    # effect on the microphone flips sign when the fan runs at speed.
    assert len(flipped) <= 2, f"unexpected direction flips: {flipped}"


def test_the_load_bearing_levers_have_no_direction_flips(sem, experiments):
    """The levers the recommendation actually uses must be unambiguous."""
    import numpy as np
    from scipy import stats as st
    model, _ = sem
    for name in ("load_in", "load_out", "v_mic", "pot_1", "osr_mic"):
        effect = model.effects[name]
        for exp in [e for e in experiments if e.target == name]:
            y = exp.frame[TARGET].to_numpy(float)
            x = exp.frame[name].to_numpy(float)
            low = x < exp.x_high
            a, b = y[low], y[~low]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) < 5 or len(b) < 5:
                continue
            if float(st.ks_2samp(a, b).pvalue) > 0.05:
                continue
            observed = float(np.mean(b) - np.mean(a))
            predicted = effect.slope * (exp.x_high - exp.x_low)
            assert np.sign(observed) == np.sign(predicted), (
                f"{name} in {exp.name}: observed {observed:.2f} vs "
                f"predicted {predicted:.2f}")


def test_the_recommended_fix_meets_the_risk_target(sem, experiments):
    """The causal proposal must bring the risk under 5 percent."""
    model, parents = sem
    threshold = failure_threshold(experiments)
    settings = {}
    for name in parents:
        effect = model.effects[name]
        settings[name] = [effect.x_low, effect.x_high]
    reference = dict(model.reference_values)

    def cost(interventions):
        total = 0.0
        for name, value in interventions.items():
            span = max(settings[name]) - min(settings[name])
            total += abs(value - reference.get(name, 0.0)) / span
        return total

    fix = search_fix(lambda iv: model.p_fail(iv, threshold), parents, settings,
                     cost, reference, threshold)
    assert fix is not None, "the engine found no fix"
    assert fix["p_fail"] < 0.05, f"risk {fix['p_fail']} is not under target"
    assert fix["n_levers"] == 1, "expected a single-lever fix"


def test_the_correlation_baseline_direction_is_wrong_in_the_real_data(
        sem, experiments):
    """The baseline that turns the mic trim down is caught by the data.

    This is the headline of the chamber demo: the observational ranking
    points at v_mic, the randomised experiment says v_mic must go UP, and
    the arm where it was turned down failed every single time.
    """
    import numpy as np
    model, _ = sem
    effect = model.effects["v_mic"]
    assert effect.slope < 0, "v_mic should reduce mic as it is turned up"

    exp = [e for e in experiments if e.target == "v_mic"][0]
    y = exp.frame[TARGET].to_numpy(float)
    x = exp.frame["v_mic"].to_numpy(float)
    low = y[x < exp.x_high]
    high = y[x >= exp.x_high]
    low, high = low[~np.isnan(low)], high[~np.isnan(high)]
    assert low.mean() > high.mean(), (
        "turning v_mic down must make the tunnel louder")
