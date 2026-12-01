"""pytest entry point for the Phase 0 smoke test.

Run:  PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from smoke_phase0 import check_causal_learn, check_pgmpy  # noqa: E402


def test_causal_learn_pc_runs():
    """causal-learn pc() recovers a planted chain adjacency and a collider direction."""
    assert "recovered" not in check_causal_learn()  # function raises on failure
    assert "collider" in check_causal_learn()


def test_pgmpy_builds_and_infers():
    """pgmpy builds a 3-node chain and VariableElimination returns the hand-computed value."""
    assert "exact" in check_pgmpy()
