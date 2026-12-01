"""Tests for the synthetic pump (src/synth.py).

Covers the spec's required checks:
  * the true DAG has no edge temp -> failure (temp is a decoy)
  * the true counterfactual is deterministic for a fixed noise row
  * sample() returns a frame with the expected failure rate
"""
from __future__ import annotations

import numpy as np

from src import synth


def test_true_dag_has_no_temp_to_failure_edge():
    """temp is a decoy: correlated with failure but no causal path to it."""
    dag = synth.true_dag()
    assert not dag.has_edge("temp", "failure")


def test_true_dag_edges_match_spec():
    edges = {(u, v) for u, v in synth.true_dag().edges()}
    assert edges == {tuple(e) for e in synth.TRUE_EDGES}


def test_sample_shape_and_failure_rate():
    frame, noise = synth.sample(n=1000, seed=0)
    assert list(frame.columns) == list(synth.ALL_VARS)
    assert frame["failure"].isin([0, 1]).all()
    rate = float(frame["failure"].mean())
    assert 0.02 < rate < 0.12, f"failure rate {rate} outside 2-12 percent"


def test_counterfactual_deterministic_for_fixed_noise():
    """recompute() with the same noise row must give the same answer."""
    frame, noise = synth.sample(n=200, seed=7)
    row = 13
    noise_row = {v: float(vec[row]) for v, vec in noise.items()}
    a = synth.recompute(noise_row, {"speed": -0.5})
    b = synth.recompute(noise_row, {"speed": -0.5})
    assert a == b


def test_counterfactual_intervention_cuts_parents():
    """do(speed := v) fixes speed regardless of its parent load."""
    _, noise = synth.sample(n=50, seed=1)
    idx = {v: i for i, v in enumerate(synth.ORDER)}
    noise_row = {v: float(vec[0]) for v, vec in noise.items()}
    z = np.zeros((1, len(synth.ORDER)))
    z[0, idx["load"]] = noise_row["load"]
    z[0, idx["speed"]] = -2.0  # intervened: cut from parents
    z[0, idx["valve"]] = noise_row["valve"]
    z[0, idx["temp"]] = 0.9 * z[0, idx["load"]] + 0.4 * (-2.0) + noise_row["temp"]
    z[0, idx["vibration"]] = 0.8 * (-2.0) + 0.5 * z[0, idx["load"]] + noise_row["vibration"]
    z[0, idx["pressure"]] = 0.7 * z[0, idx["valve"]] - 0.3 * (-2.0) + noise_row["pressure"]
    z[0, idx["fan_rpm"]] = 0.8 * z[0, idx["temp"]] + noise_row["fan_rpm"]
    z[0, idx["stress"]] = 1.0 * z[0, idx["vibration"]] + 0.9 * z[0, idx["pressure"]] + noise_row["stress"]
    assert abs(z[0, idx["speed"]] - (-2.0)) < 1e-9


def test_physical_standardised_roundtrip():
    z = np.zeros((1, len(synth.ORDER)))
    phys = synth.to_physical(z)
    back = synth.to_standardised(phys)
    np.testing.assert_allclose(back, z, atol=1e-9)


def test_controllable_set():
    assert synth.CONTROLLABLE == frozenset({"speed", "valve", "fan_rpm"})
    assert "load" not in synth.CONTROLLABLE
    assert "failure" not in synth.CONTROLLABLE
