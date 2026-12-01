"""Tests for the fix engine (src/fix.py) + simulator interface (src/simulator.py).

Covers the spec's required checks:
  * learned fixes never include fan_rpm (controllable decoy, not an ancestor of failure)
  * cost monotonicity
  * evidence rule: conditioning on a descendant of an intervened node is rejected
  * fix result dict shape
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import synth, simulator, fix


def _fitted_sim():
    frame, _ = synth.sample(n=3000, seed=0)
    sim = simulator.ContinuousSimulator(seed=0)
    sim.controllable = set(synth.CONTROLLABLE)
    sim.fit(frame, synth.true_dag())
    return sim, frame


def test_fix_never_uses_fan_rpm():
    sim, frame = _fitted_sim()
    fail_rows = frame.index[frame["failure"] == 1].tolist()
    current = {v: float(frame.loc[fail_rows[0], v]) for v in synth.ORDER}
    fr = fix.find_fix(sim, current, threshold=0.05, max_levers=2, seed=0)
    if fr.best is not None:
        used = {a.variable for a in fr.best.actions}
        assert "fan_rpm" not in used, f"fix used decoy lever fan_rpm: {used}"
    # runner up too
    if fr.runner_up is not None:
        used = {a.variable for a in fr.runner_up.actions}
        assert "fan_rpm" not in used


def test_candidates_are_ancestors_of_failure():
    sim, frame = _fitted_sim()
    current = {v: float(frame.iloc[0][v]) for v in synth.ORDER}
    fr = fix.find_fix(sim, current, threshold=0.05, max_levers=2, seed=0)
    ancestors = sim.ancestors_of("failure")
    for cand in [fr.best, fr.runner_up]:
        if cand is not None:
            for a in cand.actions:
                assert a.variable in ancestors, f"{a.variable} is not an ancestor of failure"


def test_fan_rpm_has_no_effect():
    sim, frame = _fitted_sim()
    p0 = sim.p_fail(interventions=None, evidence=None)
    p_fan = sim.p_fail(interventions={"fan_rpm": 2400.0})
    assert abs(p_fan - p0) < 0.02, "fan_rpm is a decoy: changing it must not move P(fail)"


def test_cost_monotonicity():
    sim, frame = _fitted_sim()
    cur = 1500.0
    # bigger change -> bigger cost
    c_small = sim.cost("speed", 1510.0, cur)
    c_big = sim.cost("speed", 1600.0, cur)
    assert c_big > c_small > 0.0
    # no change -> zero cost
    assert sim.cost("speed", cur, cur) == 0.0


def test_evidence_rule_rejects_descendant():
    sim, frame = _fitted_sim()
    # vibration is a descendant of speed (speed -> vibration)
    with pytest.raises(ValueError):
        sim.p_fail(interventions={"speed": 1400.0}, evidence={"vibration": 3.0})


def test_evidence_rule_allows_non_descendant():
    sim, frame = _fitted_sim()
    # load is not a descendant of speed
    p = sim.p_fail(interventions={"speed": 1400.0}, evidence={"load": 110.0})
    assert 0.0 <= p <= 1.0


def test_fix_result_shape():
    sim, frame = _fitted_sim()
    fail_rows = frame.index[frame["failure"] == 1].tolist()
    current = {v: float(frame.loc[fail_rows[0], v]) for v in synth.ORDER}
    fr = fix.find_fix(sim, current, threshold=0.05, max_levers=2, seed=0)
    d = fr.to_dict()
    assert set(d) >= {
        "best", "runner_up", "p_fail_before", "threshold",
        "lever_effect_alone", "n_candidates_evaluated", "message",
    }
    assert 0.0 <= fr.threshold <= 1.0
    # every lever_effect row flags fan_rpm as no-effect / non-ancestor
    fan = [r for r in d["lever_effect_alone"] if r["variable"] == "fan_rpm"][0]
    assert fan["no_effect"] is True
    assert fan["is_ancestor_of_failure"] is False
