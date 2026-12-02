"""Tests for the held-out arm scoreboard: isolation, keys, determinism.

The isolation assertion lives in arm_holdout.py itself (assert_isolated), so a
leak fails the run before any score is written. These tests check the artifact's
structure and that the prereg ship rule was applied honestly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULT = ROOT / "results" / "arm_holdout.json"


def test_arm_holdout_artifact_structure():
    assert RESULT.exists(), "run scripts/arm_holdout.py first"
    d = json.loads(RESULT.read_text())
    assert d["n_experiments"] == 28
    assert d["n_arm_predictions"] == 56  # 2 arms x 28 experiments
    assert d["prereg"] == "docs/prereg_arm_holdout.md"
    for m in ("causal", "correlation", "ml_recourse", "base_rate"):
        assert m in d["metrics"]
        for key in ("mae", "brier", "spearman"):
            assert key in d["metrics"][m]
    assert "ship_rule_passed" in d and "placement" in d


def test_every_arm_has_all_models():
    d = json.loads(RESULT.read_text())
    for arm in d["arms"]:
        assert set(arm["predictions"]) == {
            "causal", "correlation", "ml_recourse", "base_rate"}, arm
        assert 0.0 <= arm["observed"] <= 1.0
        assert arm["n"] > 0


def test_ship_rule_was_applied():
    """Placement must match the ship rule evaluated on the stored metrics."""
    d = json.loads(RESULT.read_text())
    m = d["metrics"]
    ship = (
        m["causal"]["mae"] < m["correlation"]["mae"]
        and m["causal"]["mae"] < m["ml_recourse"]["mae"]
        and any(m[x]["mae_minus_causal_ci95"][0] > 0
                for x in ("correlation", "ml_recourse"))
    )
    assert d["ship_rule_passed"] == ship, "placement disagrees with prereg rule"
    assert d["placement"] == ("headline" if ship else "limitation")


def test_isolation_assertion_exists():
    src = (ROOT / "scripts" / "arm_holdout.py").read_text()
    assert "def assert_isolated" in src
    assert "LEAK" in src
    assert "assert_isolated(held.name, train)" in src
