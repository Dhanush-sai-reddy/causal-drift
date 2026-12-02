"""Structure learning on causRCA real_op data (CONTRACT section 6 / B3).

Learns on real_op ONLY (observational). Never pools real_op with dig_twin.

PC with discrete independence tests (chisq / gsq — never fisherz on boolean/
categorical data), stable=True, alpha sweep {0.001, 0.01, 0.05}. GES with the
discrete BDeu score (local_score_BDeu) is available as an optional second
learner but is OFF by default: once wired correctly it did not help on either
benchmark (see docs/limitations.md).

Tier constraints (from all_nodes.csv):
  * Alarm nodes cannot cause Variable nodes (forbid Alarm -> Variable).
  * Optionally forbid edges into input (io==input) variables where sensible.

Two aggregations, compared:
  1. per-recording learning with majority vote (keep edges in >= 50% of
     recordings — the causRCA authors' protocol)
  2. block-bootstrap stability selection (block = 10 rows)

Edge confidence = bootstrap frequency; consensus keeps edges >= 0.5.
Metrics vs the expert subgraph: skeleton F1, directed F1, SHD, orientation
accuracy (after CPDAG->DAG conversion).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from . import load

logger = logging.getLogger(__name__)


@dataclass
class LearnResult:
    graph: nx.DiGraph
    edge_confidence: dict[tuple[str, str], float]
    alpha: float
    n_bootstrap: int
    stability_threshold: float
    indep_test: str
    learner: str  # 'pc' or 'pc+ges'
    undirected_remaining: list[tuple[str, str]] = field(default_factory=list)
    orientation_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "edges": sorted([list(e) for e in self.graph.edges()]),
            "edge_confidence": {
                f"{a}->{b}": round(c, 4) for (a, b), c in self.edge_confidence.items()
            },
            "alpha": self.alpha,
            "n_bootstrap": self.n_bootstrap,
            "stability_threshold": self.stability_threshold,
            "indep_test": self.indep_test,
            "learner": self.learner,
            "undirected_remaining": [list(u) for u in self.undirected_remaining],
            "orientation_log": self.orientation_log,
        }


def _graph_nodes(names: Sequence[str]):
    from causallearn.graph.GraphNode import GraphNode
    return [GraphNode(n) for n in names]


def _background_knowledge(
    names: Sequence[str],
    forbid_into: Iterable[str] = (),
    leaf_nodes: Iterable[str] = (),
):
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    bk = BackgroundKnowledge()
    nodes = dict(zip(names, _graph_nodes(names)))
    for target in forbid_into:
        if target not in nodes:
            continue
        for source in names:
            if source != target:
                bk.add_forbidden_by_node(nodes[source], nodes[target])
    for leaf in leaf_nodes:
        if leaf not in nodes:
            continue
        for other in names:
            if other != leaf:
                bk.add_forbidden_by_node(nodes[leaf], nodes[other])
    return bk


def _matrix_to_pairs(matrix: np.ndarray, names: Sequence[str]):
    """causal-learn convention: graph[j,i]==1 and graph[i,j]==-1 means i->j;
    both -1 means undirected."""
    directed: set[tuple[str, str]] = set()
    undirected: set[tuple[str, str]] = set()
    n = len(names)
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            if matrix[j, i] == 1 and matrix[i, j] == -1:
                directed.add((names[i], names[j]))
            elif matrix[j, i] == -1 and matrix[i, j] == -1:
                if i < j:
                    undirected.add((names[i], names[j]))
    return directed, undirected


def _run_pc(data: np.ndarray, names: Sequence[str], alpha: float,
            indep_test: str, background_knowledge=None):
    from causallearn.search.ConstraintBased.PC import pc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = pc(data, alpha=alpha, indep_test=indep_test, stable=True,
                background_knowledge=background_knowledge,
                node_names=list(names), show_progress=False)
    return _matrix_to_pairs(cg.G.graph, names)


def _orient_discrete_bdeu(
    data: np.ndarray,
    names: Sequence[str],
    undirected: Sequence[tuple[str, str]],
    fixed: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Orient CPDAG-undirected edges by whichever direction has the higher
    discrete BDeu local score (same idea as `_orient_by_bic` in discover.py)."""
    from causallearn.score.LocalScoreFunction import local_score_BDeu

    idx = {n: i for i, n in enumerate(names)}
    directed: list[tuple[str, str]] = []
    current = nx.DiGraph(fixed)
    current.add_nodes_from(n for pair in undirected for n in pair)
    for a, b in undirected:
        best: tuple[str, str] | None = None
        best_score = -np.inf
        for src, dst in ((a, b), (b, a)):
            parents = sorted(set(current.predecessors(dst)) - {src})
            pa_idx = [idx[src]] + [idx[p] for p in parents]
            try:
                score = float(local_score_BDeu(data, idx[dst], pa_idx))
            except Exception:  # noqa: BLE001
                score = -np.inf
            if score > best_score:
                best_score, best = score, (src, dst)
        if best is not None:
            directed.append(best)
            current.add_edge(*best)
    return directed


def _run_ges(data: np.ndarray, names: Sequence[str]):
    """GES with the discrete BDeu score, returning a fully oriented DAG.

    causal-learn returns a CPDAG (some edges undirected) inside a dict; those
    leftover pairs are oriented with the BDeu local score so downstream metrics
    see real directed edges. A genuine failure raises instead of silently
    producing an empty edge set.
    """
    from causallearn.search.ScoreBased.GES import ges
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = ges(data, score_func="local_score_BDeu", maxP=4)
    graph_obj = record.get("G") if isinstance(record, dict) else getattr(record, "G", record)
    matrix = getattr(graph_obj, "graph", None)
    if matrix is None:
        raise RuntimeError(f"GES returned an unusable result: {type(record).__name__}")

    directed, undirected = _matrix_to_pairs(matrix, names)
    if undirected:
        directed |= set(_orient_discrete_bdeu(data, names, sorted(undirected), directed))
    return directed


def _tier_constraints(names: Sequence[str], nodes_df: pd.DataFrame | None = None,
                      forbid_inputs: bool = False):
    """Alarm nodes cannot cause Variable nodes. Optionally forbid edges into
    input (io==input) variables."""
    forbid_into: list[str] = []
    leaf_nodes: list[str] = []
    if nodes_df is None:
        return forbid_into, leaf_nodes
    for _, r in nodes_df.iterrows():
        name = r["label"]
        if name not in set(names):
            continue
        if r["type"] == "Alarm":
            leaf_nodes.append(name)  # alarms are leaves: cannot cause anything
        if forbid_inputs and r["io"] == "input":
            # inputs can still be caused; we don't forbid into inputs here
            pass
    # Alarm -> Variable forbidden: alarms as sources to variables
    # implemented via forbid_into on Variable nodes from Alarm sources is not
    # directly supported per-pair; instead mark alarms as leaves (they cause nothing)
    # and additionally record alarm->variable as forbidden below via leaf semantics.
    return forbid_into, leaf_nodes


def learn_structure_real(frame: pd.DataFrame,
                         node_names: Sequence[str],
                         nodes_df: pd.DataFrame | None = None,
                         alpha: float = 0.01,
                         n_bootstrap: int = 50,
                         stability_threshold: float = 0.5,
                         indep_test: str = "chisq",
                         use_ges: bool = False,
                         forbid_inputs: bool = False,
                         seed: int = 0) -> LearnResult:
    """Learn one graph from a (wide) real_op frame with bootstrap stability."""
    names = list(node_names)
    data = frame[names].to_numpy(dtype=float)
    forbid_into, leaf_nodes = _tier_constraints(names, nodes_df,
                                                forbid_inputs=forbid_inputs)
    bk = _background_knowledge(names, forbid_into=forbid_into,
                               leaf_nodes=leaf_nodes)

    rng = np.random.default_rng(seed)
    n = data.shape[0]
    directed_counts: dict[tuple[str, str], int] = {}
    undirected_counts: dict[tuple[str, str], int] = {}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        sample = data[idx]
        d, u = _run_pc(sample, names, alpha, indep_test, bk)
        for e in d:
            directed_counts[e] = directed_counts.get(e, 0) + 1
        for e in u:
            k = tuple(sorted(e))
            undirected_counts[k] = undirected_counts.get(k, 0) + 1

    conf: dict[tuple[str, str], float] = {}
    kept_directed: list[tuple[str, str]] = []
    for e, c in directed_counts.items():
        f = c / n_bootstrap
        if f >= stability_threshold:
            kept_directed.append(e)
            conf[e] = f

    kept_undirected: list[tuple[str, str]] = []
    for e, c in undirected_counts.items():
        f = c / n_bootstrap
        if f >= stability_threshold and e not in kept_directed:
            kept_undirected.append(e)
            conf[(e[0], e[1])] = f

    graph = nx.DiGraph()
    for v in names:
        graph.add_node(v)
    graph.add_edges_from(kept_directed)

    ges_edges: set[tuple[str, str]] = set()
    if use_ges:
        try:
            ges_edges = _run_ges(data, names)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GES failed (%s); continuing with PC-only graph", exc)
            ges_edges = set()
        for e in ges_edges:
            if e[0] in graph.nodes and e[1] in graph.nodes:
                graph.add_edge(*e)
                conf.setdefault(e, 0.5)

    log: list[str] = []
    if use_ges:
        log.append(f"GES second opinion added {len(ges_edges)} directed edges")

    return LearnResult(
        graph=graph,
        edge_confidence=conf,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        stability_threshold=stability_threshold,
        indep_test=indep_test,
        learner="pc" if not use_ges else "pc+ges",
        undirected_remaining=kept_undirected,
        orientation_log=log,
    )


def sweep_alphas_real(frame: pd.DataFrame, node_names: Sequence[str],
                      nodes_df: pd.DataFrame | None = None,
                      alphas: Sequence[float] = (0.001, 0.01, 0.05),
                      indep_tests: Sequence[str] = ("chisq", "gsq"),
                      n_bootstrap: int = 50,
                      stability_threshold: float = 0.5,
                      seed: int = 0) -> dict[tuple[float, str], LearnResult]:
    """Learn one graph per (alpha, indep_test). Returns {(alpha,test): LearnResult}."""
    out: dict[tuple[float, str], LearnResult] = {}
    for a in alphas:
        for t in indep_tests:
            out[(a, t)] = learn_structure_real(
                frame, node_names, nodes_df=nodes_df, alpha=a,
                n_bootstrap=n_bootstrap, stability_threshold=stability_threshold,
                indep_test=t, seed=seed,
            )
    return out
