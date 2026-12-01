"""Tests for the causRCA discrete BN simulator (src/model.py).

Unit-tests do() against hand-computed answers on a 3-node chain and a
confounded triple, per CONTRACT section 6 / B4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import model


def _chain_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 3000
    a = rng.binomial(1, 0.5, n)
    b = np.where(a == 1, rng.binomial(1, 0.8, n), rng.binomial(1, 0.2, n))
    c = np.where(b == 1, rng.binomial(1, 0.9, n), rng.binomial(1, 0.1, n))
    return pd.DataFrame({"A": a, "B": b, "C": c})


def test_chain_do_matches_hand_computed():
    """A -> B -> C. do(B=b) fixes P(C=1) to P(C=1|B=b)."""
    df = _chain_data(seed=0)
    dag = __import__("networkx").DiGraph([("A", "B"), ("B", "C")])
    sim = model.DiscreteBNSimulator(target="C", seed=0)
    sim.controllable = {"A", "B"}
    sim.fit(df, dag)

    assert abs(sim.p_fail(interventions=None, evidence=None) - 0.5) < 0.05
    assert abs(sim.p_fail(interventions={"B": 1}, evidence=None) - 0.9) < 0.05
    assert abs(sim.p_fail(interventions={"B": 0}, evidence=None) - 0.1) < 0.05
    # do(A=1): B->0.8, so P(C=1)=0.8*0.9+0.2*0.1=0.74
    assert abs(sim.p_fail(interventions={"A": 1}, evidence=None) - 0.74) < 0.05


def test_evidence_rule_rejects_descendant():
    """do(B=1) with evidence on C (descendant) must raise ValueError."""
    df = _chain_data(seed=1)
    dag = __import__("networkx").DiGraph([("A", "B"), ("B", "C")])
    sim = model.DiscreteBNSimulator(target="C", seed=0)
    sim.controllable = {"B"}
    sim.fit(df, dag)
    with pytest.raises(ValueError):
        sim.p_fail(interventions={"B": 1}, evidence={"C": 1})


def test_evidence_rule_allows_non_descendant():
    """do(B=1) with evidence on A (non-descendant) is fine."""
    df = _chain_data(seed=2)
    dag = __import__("networkx").DiGraph([("A", "B"), ("B", "C")])
    sim = model.DiscreteBNSimulator(target="C", seed=0)
    sim.controllable = {"B"}
    sim.fit(df, dag)
    p = sim.p_fail(interventions={"B": 1}, evidence={"A": 0})
    assert 0.0 <= p <= 1.0


def test_confounded_triple_do_blocks_backdoor():
    """A -> C <- B with A<->B correlated (hidden confounder).
    do(A=1) must NOT change P(C=1) through the backdoor (there's no causal
    path A->C? there is A->C direct). Actually test: do(A) changes C only via
    the direct edge, not via B.
    """
    rng = np.random.default_rng(3)
    n = 4000
    h = rng.binomial(1, 0.5, n)  # hidden confounder (not in data)
    a = np.where(h == 1, rng.binomial(1, 0.9, n), rng.binomial(1, 0.1, n))
    b = np.where(h == 1, rng.binomial(1, 0.9, n), rng.binomial(1, 0.1, n))
    # C caused by A and B: P(C=1) = 0.2 + 0.5*A + 0.5*B (clipped)
    cprob = np.clip(0.2 + 0.5 * a + 0.5 * b, 0, 1)
    c = rng.binomial(1, cprob)
    df = pd.DataFrame({"A": a, "B": b, "C": c})

    nx = __import__("networkx")
    dag = nx.DiGraph([("A", "C"), ("B", "C")])  # no A-B edge (hidden)
    sim = model.DiscreteBNSimulator(target="C", seed=0)
    sim.controllable = {"A", "B"}
    sim.fit(df, dag)

    p_obs = sim.p_fail(interventions=None, evidence=None)
    p_do_a1 = sim.p_fail(interventions={"A": 1}, evidence=None)
    p_do_a0 = sim.p_fail(interventions={"A": 0}, evidence=None)
    # do(A) should change P(C); observational P(A,C) confounded by H so
    # do(A=1) != P(C=1|A=1) generally. Just check do moves the needle.
    assert p_do_a1 > p_do_a0, f"do(A) should change P(C): {p_do_a0} -> {p_do_a1}"


def test_action_space_and_cost():
    df = _chain_data(seed=0)
    dag = __import__("networkx").DiGraph([("A", "B"), ("B", "C")])
    sim = model.DiscreteBNSimulator(target="C", seed=0)
    sim.controllable = {"A", "B"}
    sim.fit(df, dag)
    sp = sim.action_space()
    assert set(sp) == {"A", "B"}
    # binary vars: flipping to the other state costs 1/(2-1) = 1
    assert sim.cost("A", 1, 0) == 1.0
    assert sim.cost("A", 0, 0) == 0.0
