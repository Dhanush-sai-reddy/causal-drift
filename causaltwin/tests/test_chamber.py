"""Tests for the Causal Chambers wind-tunnel pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    AUTHORS_THRESHOLD, GROUND_TRUTH_EDGES, MANIPULABLE, MEASURED,
    learn_graph, load_experiments, parse_target, verify_ground_truth_shape,
)


@pytest.fixture(scope="module")
def experiments():
    return load_experiments()


def test_dataset_loads():
    exps = load_experiments()
    assert len(exps) == 28, f"expected 28 experiments, got {len(exps)}"
    assert sum(e.n_low + e.n_high for e in exps) == 23449
    assert len({e.target for e in exps}) == 21


def test_parse_target():
    assert parse_target("validate_hatch_mic") == "hatch"
    assert parse_target("validate_hatch_pressures") == "hatch"
    assert parse_target("validate_pot_1") == "pot_1"
    assert parse_target("validate_load_out_pressure_intake") == "load_out"
    assert parse_target("validate_v_mic") == "v_mic"
    assert parse_target("validate_osr_ambient") == "osr_ambient"
    assert parse_target("not_an_experiment") is None


def test_ground_truth_shape():
    """The effect test identifies DIRECT edges only if the ground truth is
    source-sink shaped.  Verify that rather than assume it."""
    shape = verify_ground_truth_shape()
    assert shape["sources_are_manipulable"], shape
    assert shape["sinks_are_measured"], shape
    assert shape["n_edges"] == 42


def test_graph_discovery_beats_published_baselines():
    """Directed F1 on a real physical system with an expert graph."""
    result = learn_graph(load_experiments(), threshold=AUTHORS_THRESHOLD)
    learned = set(result["edges"])
    truth = set(GROUND_TRUTH_EDGES)
    tp = len(learned & truth)
    fp = len(learned - truth)
    fn = len(truth - learned)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    assert precision >= 0.95, f"precision dropped to {precision}"
    assert recall >= 0.85, f"recall dropped to {recall}"
    assert f1 >= 0.90, f"F1 dropped to {f1}"


def test_every_candidate_pair_is_tested():
    result = learn_graph(load_experiments(), threshold=AUTHORS_THRESHOLD)
    assert result["n_pairs"] == len(MANIPULABLE) * len(MEASURED) == 231


def test_no_spurious_edges_at_the_shipped_threshold():
    result = learn_graph(load_experiments(), threshold=AUTHORS_THRESHOLD)
    truth = set(GROUND_TRUTH_EDGES)
    spurious = [e for e in result["edges"] if tuple(e) not in truth]
    assert not spurious, f"spurious edges at p<={AUTHORS_THRESHOLD}: {spurious}"
