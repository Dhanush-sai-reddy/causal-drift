"""Tests for regime-aware twin, drift, and coverage artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_regime_holdout_structure():
    d = json.loads((ROOT / "results" / "regime_holdout.json").read_text())
    assert d["n_experiments"] == 28
    assert d["n_predictions"] == 56
    assert d["prereg"] == "docs/prereg_regime.md"
    assert "static" in d["metrics"] and "regime_aware" in d["metrics"]
    assert len(d["paired_mae_static_minus_regime_ci95"]) == 2
    assert d["placement"] == ("headline" if d["ship_rule_passed"] else "limitation")


def test_regime_isolation_assertion():
    src = (ROOT / "scripts" / "regime_aware.py").read_text()
    assert "def assert_isolated" in src and "LEAK" in src
    assert "assert_isolated(held, train)" in src


def test_drift_structure():
    d = json.loads((ROOT / "results" / "regime_drift.json").read_text())
    assert d["n_steps"] == 28
    assert len(d["steps"]) == 28
    assert "NOT real-time" in d["note"]
    for s in d["steps"]:
        assert "edge_stability" in s
        assert "edges_added" in s and "edges_removed" in s


def test_coverage_status_from_json():
    d = json.loads((ROOT / "results" / "coverage.json").read_text())
    statuses = {r["check"]: r["status"] for r in d["checks"]}
    assert statuses["dynamic causal graph"] == "done"  # regime_drift.json now exists
    assert statuses["continuous graph updating"] == "done"  # regime_drift.json now exists
