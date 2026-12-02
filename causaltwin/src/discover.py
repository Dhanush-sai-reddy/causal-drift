"""Structure learning: bootstrap PC with stability selection and tier constraints.

Three things distinguish this from a plain `pc()` call:

1. **Tiers / forbidden edges** are supplied as background knowledge, so the learner
   cannot propose `failure -> anything` or `anything -> load`.
2. **Bootstrap stability selection** (Meinshausen & Buhlmann style): run PC on B
   resamples, keep only edges that appear in at least `stability_threshold` of
   them, and report the frequency as an edge confidence.
3. **The binary failure node is handled explicitly.** Fisher-Z is invalid on a
   binary variable, so we learn the continuous subgraph with Fisher-Z and then
   attach `failure` as a leaf using a classifier over the continuous variables.
   We report this choice rather than hiding it.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from . import synth

logger = logging.getLogger(__name__)

DEFAULT_SEED = 0
ALPHAS: tuple[float, ...] = (0.01, 0.05, 0.1)


@dataclass
class LearnResult:
    """Output of a structure-learning run."""

    graph: nx.DiGraph
    edge_confidence: dict[tuple[str, str], float]
    alpha: float
    n_bootstrap: int
    stability_threshold: float
    indep_test: str
    failure_parents: list[str]
    failure_method: str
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
            "failure_parents": self.failure_parents,
            "failure_method": self.failure_method,
            "undirected_remaining": [list(u) for u in self.undirected_remaining],
            "orientation_log": self.orientation_log,
        }


# --------------------------------------------------------------------- helpers
def _graph_nodes(names: Sequence[str]):
    """Build causal-learn GraphNode objects with our own names."""
    from causallearn.graph.GraphNode import GraphNode

    return [GraphNode(n) for n in names]


def _matrix_to_pairs(
    matrix: np.ndarray, names: Sequence[str]
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Convert a causal-learn adjacency matrix to directed and undirected pairs.

    causal-learn convention: matrix[j, i] == 1 and matrix[i, j] == -1 means i -> j;
    both entries -1 means the pair is undirected.
    """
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
                if i < j:  # undirected pair is symmetric; add once (canonical order)
                    undirected.add((names[i], names[j]))
    return directed, undirected


def _background_knowledge(
    names: Sequence[str],
    forbid_into: Iterable[str] = (),
    leaf_nodes: Iterable[str] = (),
):
    """Build a causal-learn BackgroundKnowledge object.

    forbid_into: no variable may be a cause of these.
    leaf_nodes: these may not cause any other variable.
    """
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


def _run_pc(
    data: np.ndarray,
    names: Sequence[str],
    alpha: float,
    indep_test: str,
    background_knowledge=None,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """One PC run. Returns (directed pairs, undirected pairs)."""
    from causallearn.search.ConstraintBased.PC import pc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cg = pc(
            data,
            alpha=alpha,
            indep_test=indep_test,
            stable=True,
            background_knowledge=background_knowledge,
            node_names=list(names),
            show_progress=False,
        )
    return _matrix_to_pairs(cg.G.graph, names)


# ------------------------------------------------------------------ failure node
def _select_failure_parents(
    frame: pd.DataFrame,
    continuous: Sequence[str],
    threshold: float = 0.5,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """Pick the parents of the binary failure node by classifier feature importance.

    Fisher-Z cannot be used on a binary target, so we use a gradient-boosted
    classifier's permutation importance over the continuous variables. Only
    variables whose importance clears `threshold` become parents.
    """
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    x = frame[list(continuous)]
    y = frame["failure"].astype(int)
    model = GradientBoostingClassifier(random_state=seed, n_estimators=120, max_depth=3)
    model.fit(x, y)
    result = permutation_importance(
        model, x, y, n_repeats=10, random_state=seed, scoring="roc_auc"
    )
    scores = dict(zip(continuous, result.importances_mean))
    return [v for v in continuous if scores[v] >= threshold]


# ------------------------------------------------------------------- orientation
def _orient_by_bic(
    frame: pd.DataFrame,
    undirected: Sequence[tuple[str, str]],
    fixed: Sequence[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Orient leftover undirected edges by lower BIC of the two directions.

    For a pair (a, b) we compare the Gaussian BIC of `a ~ b + other parents`
    against `b ~ a + other parents` and keep the better direction. Every decision
    is logged.
    """
    import statsmodels.api as sm

    directed: list[tuple[str, str]] = []
    log: list[str] = []
    current = nx.DiGraph(fixed)
    current.add_nodes_from(n for pair in undirected for n in pair)
    for a, b in undirected:
        best: tuple[str, str] | None = None
        best_bic = np.inf
        scores: dict[str, float] = {}
        for src, dst in ((a, b), (b, a)):
            parents = sorted(set(current.predecessors(dst)) - {src})
            cols = [src] + parents
            if not cols:
                continue
            try:
                x = sm.add_constant(frame[cols].to_numpy(), has_constant="add")
                y = frame[dst].to_numpy()
                fit = sm.OLS(y, x).fit()
                bic = float(fit.bic)
            except Exception:  # noqa: BLE001
                bic = np.inf
            scores[f"{src}->{dst}"] = bic
            if bic < best_bic:
                best_bic = bic
                best = (src, dst)
        if best is None:
            log.append(f"{a}-{b}: could not score either direction, left out")
            continue
        directed.append(best)
        log.append(
            f"{a}-{b}: BIC {scores.get(f'{a}->{b}', float('inf')):.2f} vs "
            f"{scores.get(f'{b}->{a}', float('inf')):.2f} -> {best[0]}->{best[1]}"
        )
    return directed, log


# --------------------------------------------------------------------- public API
def learn_structure(
    frame: pd.DataFrame,
    continuous: Sequence[str] = synth.CONTINUOUS_VARS,
    failure_var: str = "failure",
    alpha: float = 0.05,
    n_bootstrap: int = 50,
    stability_threshold: float = 0.8,
    indep_test: str = "fisherz",
    forbid_into: Iterable[str] = (),
    leaf_nodes: Iterable[str] = (),
    seed: int = DEFAULT_SEED,
    use_failure_parents: bool = True,
    failure_importance_threshold: float = 0.02,
) -> LearnResult:
    """Learn the causal graph with bootstrap stability selection.

    `continuous` are the variables the PC step runs on. The binary failure node
    is attached afterwards as a leaf (see `failure_method` in the result).
    """
    names = list(continuous)
    data = frame[names].to_numpy(dtype=float)
    bk = _background_knowledge(names, forbid_into=forbid_into, leaf_nodes=leaf_nodes)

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
            key = tuple(sorted(e))
            undirected_counts[key] = undirected_counts.get(key, 0) + 1

    conf: dict[tuple[str, str], float] = {}
    kept_directed: list[tuple[str, str]] = []
    for e, c in directed_counts.items():
        freq = c / n_bootstrap
        if freq >= stability_threshold:
            kept_directed.append(e)
            conf[e] = freq

    kept_undirected: list[tuple[str, str]] = []
    for e, c in undirected_counts.items():
        freq = c / n_bootstrap
        if freq >= stability_threshold and e not in kept_directed:
            kept_undirected.append(e)
            conf[(e[0], e[1])] = freq

    graph = nx.DiGraph()
    for v in names:
        graph.add_node(v)
    graph.add_edges_from(kept_directed)

    oriented, log = _orient_by_bic(frame, kept_undirected, list(graph.edges()))
    graph.add_edges_from(oriented)
    for e in oriented:
        conf.setdefault(e, 0.5)

    failure_parents: list[str] = []
    failure_method = "not attached"
    if use_failure_parents and failure_var in frame.columns:
        failure_parents = _select_failure_parents(
            frame,
            names,
            threshold=failure_importance_threshold,
            seed=seed,
        )
        graph.add_node(failure_var)
        for p in failure_parents:
            graph.add_edge(p, failure_var)
            conf.setdefault((p, failure_var), 1.0)
        failure_method = (
            "binary failure node attached as leaf by gradient-boosting permutation "
            "importance (Fisher-Z is invalid on binary variables)"
        )

    return LearnResult(
        graph=graph,
        edge_confidence=conf,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        stability_threshold=stability_threshold,
        indep_test=indep_test,
        failure_parents=failure_parents,
        failure_method=failure_method,
        undirected_remaining=kept_undirected,
        orientation_log=log,
    )


def sweep_alphas(
    frame: pd.DataFrame,
    alphas: Sequence[float] = ALPHAS,
    n_bootstrap: int = 50,
    seed: int = DEFAULT_SEED,
    **kwargs,
) -> dict[float, LearnResult]:
    """Run the learner once per alpha. Returns {alpha: LearnResult}."""
    out: dict[float, LearnResult] = {}
    for a in alphas:
        out[a] = learn_structure(frame, alpha=a, n_bootstrap=n_bootstrap, seed=seed, **kwargs)
    return out


# ------------------------------------------------------------------ score-based
def _run_ges(
    data: np.ndarray,
    names: Sequence[str],
    score: str = "bic",
    max_p: int = 4,
) -> set[tuple[str, str]]:
    """Run causal-learn's GES and return the directed edges it finds.

    GES searches over DAG equivalence classes with a likelihood score instead of
    pairwise conditional-independence tests. It is exposed as an optional
    ablation: enabling it degraded both benchmarks, so the headline learner is
    PC stability selection without GES.

    causal-learn's API differs between releases: newer versions want
    ``score_func='local_score_BIC'`` plus ``maxP`` and return a ``dict`` whose
    ``"G"`` entry is the learned graph; older ones accept ``max_p`` and may
    return the graph object directly. Both spellings are handled, and a real
    failure is logged instead of being silently swallowed into "no edges".
    """
    from causallearn.search.ScoreBased.GES import ges

    score_map = {
        "bic": "local_score_BIC",
        "bdeu": "local_score_BDeu",
        "local_score_BIC": "local_score_BIC",
        "local_score_BDeu": "local_score_BDeu",
    }
    score_name = score_map.get(str(score).lower(), str(score))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            record = ges(data, score_func=score_name, maxP=max_p)
        except TypeError:  # older causal-learn: positional/legacy kwargs
            record = ges(data, score_func=score_name)

    graph_obj = record.get("G") if isinstance(record, dict) else getattr(record, "G", record)
    matrix = getattr(graph_obj, "graph", None)
    if matrix is None:
        logger.warning(
            "GES returned an unusable result (%s); continuing without GES edges",
            type(record).__name__,
        )
        return set()

    directed: set[tuple[str, str]] = set()
    undirected: list[tuple[str, str]] = []
    n = len(names)
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            if matrix[j, i] == 1 and matrix[i, j] == -1:
                directed.add((names[i], names[j]))
            elif i < j and matrix[i, j] == -1 and matrix[j, i] == -1:
                undirected.append((names[i], names[j]))

    if undirected:
        # GES returns a CPDAG: some edges are only oriented as a class. Resolve
        # the remaining undirected pairs with the same BIC rule the ensemble
        # uses for PC's undirected edges, so the output is a real DAG.
        frame = pd.DataFrame(np.asarray(data, dtype=float), columns=list(names))
        oriented, _ = _orient_by_bic(frame, undirected, list(directed))
        directed.update(oriented)
    return directed


def learn_structure_ensemble(
    frame: pd.DataFrame,
    continuous: Sequence[str] = synth.CONTINUOUS_VARS,
    failure_var: str = "failure",
    alpha: float = 0.1,
    n_bootstrap: int = 50,
    stability_threshold: float = 0.5,
    indep_test: str = "fisherz",
    forbid_into: Iterable[str] = (),
    leaf_nodes: Iterable[str] = (),
    seed: int = DEFAULT_SEED,
    use_ges: bool = False,
    ges_score: str = "bic",
    ges_max_p: int = 4,
    use_failure_parents: bool = True,
    failure_importance_threshold: float = 0.02,
) -> LearnResult:
    """PC with bootstrap stability selection and BIC orientation.

    Stability selection keeps only edges (and orientations) that recur across
    bootstrap resamples, which suppresses PC's unstable orientations, then any
    leftover undirected edges are oriented by lower Gaussian BIC.

    GES is available as an optional second opinion (`use_ges`) but is OFF by
    default: with a working GES implementation it added spurious edges on both
    benchmarks (synthetic SHD 0 -> 4; Sachs SHD 24 -> 47), so unioning it is
    not part of the headline method. `scripts/run_sachs.py` keeps a GES-only and
    a GES-union row as an explicit ablation.
    """
    names = list(continuous)
    data = frame[names].to_numpy(dtype=float)
    bk = _background_knowledge(names, forbid_into=forbid_into, leaf_nodes=leaf_nodes)

    rng = np.random.default_rng(seed)
    n = data.shape[0]
    directed_counts: dict[tuple[str, str], int] = {}
    undirected_counts: dict[tuple[str, str], int] = {}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        d, u = _run_pc(data[idx], names, alpha, indep_test, bk)
        for e in d:
            directed_counts[e] = directed_counts.get(e, 0) + 1
        for e in u:
            key = tuple(sorted(e))
            undirected_counts[key] = undirected_counts.get(key, 0) + 1

    conf: dict[tuple[str, str], float] = {}
    kept_directed: list[tuple[str, str]] = []
    for e, c in directed_counts.items():
        freq = c / n_bootstrap
        if freq >= stability_threshold:
            kept_directed.append(e)
            conf[e] = freq

    kept_undirected: list[tuple[str, str]] = []
    for e, c in undirected_counts.items():
        freq = c / n_bootstrap
        if freq >= stability_threshold and e not in kept_directed:
            kept_undirected.append(e)
            conf[(e[0], e[1])] = freq

    graph = nx.DiGraph()
    for v in names:
        graph.add_node(v)
    graph.add_edges_from(kept_directed)

    ges_edges: set[tuple[str, str]] = set()
    if use_ges:
        try:
            ges_edges = _run_ges(data, names, score=ges_score, max_p=ges_max_p)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GES failed (%s); continuing with PC-only graph", exc)
            ges_edges = set()
        for e in ges_edges:
            if e[0] in graph.nodes and e[1] in graph.nodes:
                graph.add_edge(*e)
                conf.setdefault(e, 0.5)

    oriented, log = _orient_by_bic(frame, kept_undirected, list(graph.edges()))
    graph.add_edges_from(oriented)
    for e in oriented:
        conf.setdefault(e, 0.5)

    failure_parents: list[str] = []
    failure_method = "not attached"
    if use_failure_parents and failure_var in frame.columns:
        failure_parents = _select_failure_parents(
            frame, names, threshold=failure_importance_threshold, seed=seed
        )
        graph.add_node(failure_var)
        for p in failure_parents:
            graph.add_edge(p, failure_var)
            conf.setdefault((p, failure_var), 1.0)
        failure_method = (
            "binary failure node attached as leaf by gradient-boosting permutation "
            "importance (Fisher-Z is invalid on binary variables)"
        )

    return LearnResult(
        graph=graph,
        edge_confidence=conf,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        stability_threshold=stability_threshold,
        indep_test=indep_test,
        failure_parents=failure_parents,
        failure_method=failure_method,
        undirected_remaining=kept_undirected,
        orientation_log=log + [f"GES second opinion added {len(ges_edges)} directed edges"],
    )
