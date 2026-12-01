"""Smoke test for Phase 0: does causal-learn PC run, and does pgmpy do inference?

Run:  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/smoke_phase0.py
"""
from __future__ import annotations

import sys

import numpy as np

SEED = 0


def _edges_from_matrix(graph: np.ndarray) -> tuple[set, set]:
    """causal-learn convention: graph[j, i] == 1 and graph[i, j] == -1 means i -> j.

    Returns (directed_pairs, undirected_pairs) as index pairs.
    """
    directed: set[tuple[int, int]] = set()
    undirected: set[tuple[int, int]] = set()
    n = graph.shape[0]
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            if graph[j, i] == 1 and graph[i, j] == -1:
                directed.add((i, j))
            elif graph[j, i] == -1 and graph[i, j] == -1:
                undirected.add((min(i, j), max(i, j)))
    return directed, undirected


def check_causal_learn() -> str:
    """causal-learn pc() on random data with planted structure.

    Two cases, because a plain chain is Markov-equivalent to its reverse:
      - chain x -> y -> z  : adjacency must be found, direction is NOT identifiable.
      - collider x -> y <- z: adjacency AND direction must be found (v-structure).
    """
    from causallearn.search.ConstraintBased.PC import pc

    rng = np.random.default_rng(SEED)
    n = 400

    # case 1: chain (adjacency only)
    x = rng.normal(size=n)
    y = 0.9 * x + rng.normal(scale=0.3, size=n)
    z = 0.8 * y + rng.normal(scale=0.3, size=n)
    cg = pc(np.column_stack([x, y, z]), alpha=0.05, indep_test="fisherz",
            stable=True, show_progress=False)
    directed, undirected = _edges_from_matrix(cg.G.graph)
    adj = {frozenset(e) for e in directed} | {frozenset(e) for e in undirected}
    assert frozenset((0, 1)) in adj, f"x-y adjacency missed, got {sorted(adj)}"
    assert frozenset((1, 2)) in adj, f"y-z adjacency missed, got {sorted(adj)}"

    # case 2: collider (direction identifiable)
    rng2 = np.random.default_rng(SEED)
    a = rng2.normal(size=n)
    b = rng2.normal(size=n)
    c = 1.0 * a + 1.0 * b + rng2.normal(scale=0.3, size=n)
    cg2 = pc(np.column_stack([a, b, c]), alpha=0.05, indep_test="fisherz",
             stable=True, show_progress=False)
    directed2, undirected2 = _edges_from_matrix(cg2.G.graph)
    assert (0, 2) in directed2, f"a->c not oriented, directed={sorted(directed2)}"
    assert (1, 2) in directed2, f"b->c not oriented, directed={sorted(directed2)}"

    return (
        "causal-learn pc(): chain adjacency ok; "
        "collider a->c<-b oriented correctly (2 directed edges)"
    )


def check_pgmpy() -> str:
    """pgmpy: build a 3-node chain, fit CPTs from data, run VariableElimination.

    NOTE pgmpy 1.1.2 API (verified on this machine):
      - classes live in pgmpy.models, NOT the pgmpy top level.
      - TabularCPD values must be 2D: shape (variable_card, prod(evidence_card)).
      - DiscreteBayesianEstimator(prior_type=..., equivalent_sample_size=...) takes
        NO model/data positionally; pass it to model.fit(data, estimator=...).
      - query(...) returns a DiscreteFactor; read .values and .state_names.
    """
    import pandas as pd
    import pgmpy
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator

    # hand-built chain with known CPDs, so we can check inference by hand
    model = DiscreteBayesianNetwork([("A", "B"), ("B", "C")])
    cpd_a = TabularCPD("A", 2, np.array([[0.5], [0.5]]))
    cpd_b = TabularCPD(
        "B", 2, np.array([[0.7, 0.4], [0.3, 0.6]]), evidence=["A"], evidence_card=[2]
    )
    cpd_c = TabularCPD(
        "C", 2, np.array([[0.8, 0.3], [0.2, 0.7]]), evidence=["B"], evidence_card=[2]
    )
    model.add_cpds(cpd_a, cpd_b, cpd_c)
    model.check_model()

    infer = VariableElimination(model)
    q = infer.query(["C"], evidence={"B": 1}, show_progress=False)
    # P(C=1 | B=1) = P(C=1 | B=1) read straight from the CPD = 0.7
    p_c1 = float(np.asarray(q.values).ravel()[1])
    assert abs(p_c1 - 0.7) < 1e-9, f"expected 0.7, got {p_c1}"

    # fitted chain from data: A -> B -> C
    rng = np.random.default_rng(SEED)
    n = 500
    a = rng.binomial(1, 0.5, n)
    b = np.where(a == 1, rng.binomial(1, 0.8, n), rng.binomial(1, 0.2, n))
    c = np.where(b == 1, rng.binomial(1, 0.9, n), rng.binomial(1, 0.1, n))
    df = pd.DataFrame({"A": a, "B": b, "C": c})
    fitted = DiscreteBayesianNetwork([("A", "B"), ("B", "C")])
    est = DiscreteBayesianEstimator(prior_type="BDeu", equivalent_sample_size=5)
    fitted.fit(df, estimator=est)
    assert len(fitted.get_cpds()) == 3, fitted.get_cpds()

    q2 = VariableElimination(fitted).query(
        ["C"], evidence={"B": 1}, show_progress=False
    )
    p_c1_fit = float(np.asarray(q2.values).ravel()[1])
    assert 0.8 < p_c1_fit < 0.95, p_c1_fit

    return (
        f"pgmpy {pgmpy.__version__}: DiscreteBayesianNetwork ok, "
        f"hand-built P(C=1|B=1)={p_c1:.3f} exact, "
        f"fitted-from-data P(C=1|B=1)={p_c1_fit:.3f}"
    )


def main() -> int:
    print(f"python {sys.version.split()[0]}")
    for fn in (check_causal_learn, check_pgmpy):
        try:
            print("OK  ", fn())
        except Exception as exc:  # noqa: BLE001
            print("FAIL", fn.__name__, type(exc).__name__, exc)
            return 1
    print("PHASE 0 SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
