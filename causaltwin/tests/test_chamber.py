"""Tests for the Causal Chambers loader/effect-test learner.

Uses a tiny in-memory randomised experiment, so it does not depend on the
6.5 MB downloaded dataset. The full benchmark is reproduced by
`scripts/run_chamber.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    Experiment, GROUND_TRUTH_EDGES, learn_graph, verify_ground_truth_shape,
)


def _experiment(rng: np.random.Generator, target: str, effects: dict[str, float],
                n: int = 400) -> Experiment:
    """One randomised two-arm experiment. `effects` maps sensor -> mean shift."""
    arm = rng.integers(0, 2, n)
    frame = pd.DataFrame({target: np.where(arm == 1, 10.0, 5.0)})
    for sensor in ("rpm_in", "mic", "current_in"):
        shift = effects.get(sensor, 0.0)
        frame[sensor] = rng.normal(0.0, 1.0, n) + arm * shift
    return Experiment(
        name=f"validate_{target}", target=target,
        x_low=5.0, x_high=10.0, frame=frame,
        n_low=int((arm == 0).sum()), n_high=int((arm == 1).sum()),
    )


def test_effect_test_finds_real_effect_and_rejects_null() -> None:
    rng = np.random.default_rng(0)
    experiments = [
        _experiment(rng, "hatch", {"rpm_in": 3.0}),
        _experiment(rng, "load_in", {"current_in": 3.0}),
    ]
    result = learn_graph(experiments, alpha=0.05)
    learned = {tuple(e) for e in result["edges"]}
    assert ("hatch", "rpm_in") in learned
    assert ("load_in", "current_in") in learned
    # The null sensor must not survive FDR at this sample size.
    assert ("hatch", "mic") not in learned
    assert ("load_in", "mic") not in learned
    # The shipped rule is the authors' own KS statistic with FWER control, and
    # its threshold is derived from the test count rather than the ground truth.
    assert result["method"]["statistic"] == "ks"
    assert result["method"]["correction"] == "bonferroni"
    assert abs(result["method"]["pair_threshold"]
               - 0.05 / result["n_tests"]) < 1e-12


def test_ground_truth_is_source_sink_shaped() -> None:
    shape = verify_ground_truth_shape()
    assert shape["n_edges"] == 42
    assert shape["sources_are_manipulable"] is True
    assert shape["sinks_are_measured"] is True


def test_ground_truth_has_no_duplicate_or_self_edges() -> None:
    edges = GROUND_TRUTH_EDGES
    assert len(edges) == len(set(edges))
    assert all(a != b for a, b in edges)
