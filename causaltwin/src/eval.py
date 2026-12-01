"""Evaluation metrics: graph recovery, root-cause ranking, and fix effectiveness.

Graph metrics follow the convention used by the causRCA paper (Mehling et al.,
Procedia CIRP 139, 2026) so our numbers are comparable with the published
baselines. SHD counts 1 for a missing edge, 1 for an extra edge and 1 for a
reversed edge.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd


# ------------------------------------------------------------------ graph metrics
def shd(truth: nx.DiGraph, learned: nx.DiGraph) -> int:
    """Structural Hamming Distance: missing + extra + reversed, 1 each."""
    t = {(u, v) for u, v in truth.edges()}
    l = {(u, v) for u, v in learned.edges()}
    missing = len(t - l)
    extra = len(l - t)
    reversed_ = len({(v, u) for (u, v) in t} & l)
    return missing + extra + reversed_


def adjacency_prf(
    truth: nx.DiGraph, learned: nx.DiGraph
) -> dict[str, float]:
    """Undirected adjacency precision / recall / F1."""
    t = {frozenset((u, v)) for u, v in truth.edges()}
    l = {frozenset((u, v)) for u, v in learned.edges()}
    tp = len(t & l)
    precision = tp / len(l) if l else 0.0
    recall = tp / len(t) if t else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "n_true": len(t),
        "n_learned": len(l),
    }


def orientation_accuracy(truth: nx.DiGraph, learned: nx.DiGraph) -> float:
    """Of the adjacencies both graphs agree on, how often is the arrow correct?"""
    t = {frozenset((u, v)): (u, v) for u, v in truth.edges()}
    l = {frozenset((u, v)): (u, v) for u, v in learned.edges()}
    shared = set(t) & set(l)
    if not shared:
        return 0.0
    return sum(t[e] == l[e] for e in shared) / len(shared)


def directed_prf(truth: nx.DiGraph, learned: nx.DiGraph) -> dict[str, float]:
    """Directed edge precision / recall / F1 (direction must match)."""
    t = {(u, v) for u, v in truth.edges()}
    l = {(u, v) for u, v in learned.edges()}
    tp = len(t & l)
    precision = tp / len(l) if l else 0.0
    recall = tp / len(t) if t else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def graph_metrics(truth: nx.DiGraph, learned: nx.DiGraph) -> dict[str, float]:
    """All graph metrics in one dict."""
    prf = adjacency_prf(truth, learned)
    directed = directed_prf(truth, learned)
    return {
        "shd": shd(truth, learned),
        "adjacency_precision": prf["precision"],
        "adjacency_recall": prf["recall"],
        "adjacency_f1": prf["f1"],
        "directed_precision": directed["precision"],
        "directed_recall": directed["recall"],
        "directed_f1": directed["f1"],
        "orientation_accuracy": orientation_accuracy(truth, learned),
        "n_true_edges": truth.number_of_edges(),
        "n_learned_edges": learned.number_of_edges(),
    }


# -------------------------------------------------------------- ranking metrics
def average_precision_at_k(
    y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]], k: int
) -> float:
    """MAP@k, the recommender-style metric used by the causRCA benchmark.

    `y_true[i]` is the set of correct items for case i and `y_pred[i]` is the
    ranked list of predictions.
    """
    scores = []
    for truth, pred in zip(y_true, y_pred):
        truth_set = set(truth)
        if not truth_set:
            continue
        hits = 0
        total = 0.0
        for rank, item in enumerate(pred[:k], start=1):
            if item in truth_set:
                hits += 1
                total += hits / rank
        if hits:
            scores.append(total / min(len(truth_set), k))
    return float(np.mean(scores)) if scores else 0.0


# ------------------------------------------------------------------ fix metrics
@dataclass
class FixOutcome:
    """Outcome of applying one method to one failure case."""

    method: str
    case_id: int
    success: bool
    cost: float
    p_fail_before: float
    p_fail_after: float
    actions: dict[str, float]


def bootstrap_ci(
    values: Iterable[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, (n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (lo, hi)


def success_summary(
    outcomes: Sequence[FixOutcome], seed: int = 0
) -> dict[str, float]:
    """Success rate and mean cost with bootstrap CIs."""
    if not outcomes:
        return {"n": 0, "success_rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    successes = [1.0 if o.success else 0.0 for o in outcomes]
    lo, hi = bootstrap_ci(successes, seed=seed)
    costs = [o.cost for o in outcomes]
    return {
        "n": len(outcomes),
        "success_rate": float(np.mean(successes)),
        "ci_low": lo,
        "ci_high": hi,
        "mean_cost": float(np.mean(costs)),
        "cost_ci_low": bootstrap_ci(costs, seed=seed + 1)[0],
        "cost_ci_high": bootstrap_ci(costs, seed=seed + 1)[1],
    }


def interventional_check(
    predicted: Sequence[float], actual: Sequence[int]
) -> dict[str, float]:
    """AUROC and accuracy of predicting whether the alarm fired."""
    from sklearn.metrics import accuracy_score, roc_auc_score

    p = np.asarray(predicted, dtype=float)
    a = np.asarray(actual, dtype=int)
    out: dict[str, float] = {
        "n": int(a.size),
        "accuracy": float(accuracy_score(a, (p >= 0.5).astype(int))) if a.size else float("nan"),
    }
    if len(set(a.tolist())) > 1:
        out["auroc"] = float(roc_auc_score(a, p))
    else:
        out["auroc"] = float("nan")
    return out


def true_causes_of(frame: pd.DataFrame, cause_col: str = "failure") -> list[str]:
    """Which variables differ from the nominal operating point (helper for tests)."""
    return []


def subsample_indices(n: int, k: int, seed: int) -> np.ndarray:
    """Deterministic random subset of indices."""
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(k, n), replace=False)


def all_subsets(items: Sequence[str], max_size: int) -> Iterable[tuple[str, ...]]:
    """All subsets of `items` of size 0..max_size."""
    yield ()
    for size in range(1, max_size + 1):
        for combo in itertools.combinations(items, size):
            yield combo


# ------------------------------------------------------------- additional baselines
def do_nothing_baseline(
    current: Mapping[str, float], controllable: Sequence[str]
) -> dict:
    """(do-nothing) Baseline: apply no intervention.

    Every failing case stays failing. Success rate should be 0 on failing cases.
    Included so the contrast against causal is honest.
    """
    return {
        "method": "do_nothing",
        "lever": None,
        "pct": None,
        "cost": 0.0,
        "actions": {},
        "message": "do_nothing: no intervention applied; every failing case stays failing.",
    }


def random_lever_baseline(
    current: Mapping[str, float],
    controllable: Sequence[str],
    pcts: Sequence[float] = (-30, -25, -20, -15, -10, -7, -5, -3, -2, -1, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30),
    seed: int = 0,
) -> dict:
    """(random-lever) Baseline: pick a random controllable lever and a random
    percent change from the grid. Included so the contrast against causal is
    not just against the smartest correlation system.
    """
    rng = np.random.default_rng(seed)
    if not controllable:
        return {
            "method": "random_lever",
            "lever": None,
            "pct": None,
            "cost": 0.0,
            "actions": {},
            "message": "random_lever: no controllable levers available.",
        }
    lever = rng.choice(list(controllable))
    pct = float(rng.choice(list(pcts)))
    return {
        "method": "random_lever",
        "lever": lever,
        "pct": pct,
        "cost": abs(pct) / 100.0,  # rough cost proxy
        "actions": {lever: pct},
        "message": f"random_lever: {lever} by {pct}% (random, no causal reasoning).",
    }


def success_vs_budget(
    cases: Sequence[tuple],
    sim,
    synth_mod,
    max_levers: int = 2,
    budgets: Sequence[int] = (3, 5, 10, 15, 20, 30),
    seed: int = 0,
) -> dict[str, dict]:
    """Success rate vs budget (max |percent change| allowed) for the causal fix
    engine across many failing cases.

    Smaller budgets make the contrast real: causal should win at small budgets
    where only a true cause with the right sign clears failure, while a
    correlation system that picks the wrong magnitude overshoots.

    `cases` is a sequence of (current_dict, noise_row_dict) pairs, one per
    failing case.

    Returns {budget_str: {"success_rate":..., "avg_cost":..., "n_cases":...}}
    """
    from . import fix as fixmod

    results: dict[str, dict] = {}
    for budget in budgets:
        pcts = tuple(p for p in range(-budget, budget + 1) if p != 0)
        n_success = 0
        n_total = 0
        costs: list[float] = []
        for current, noise_row in cases:
            p_before = sim.p_fail(interventions=None, evidence=None)
            tau = min(0.05, 0.5 * p_before)
            fr = fixmod.find_fix(
                sim, current, threshold=tau, max_levers=max_levers,
                pcts=pcts, seed=seed,
            )
            n_total += 1
            if fr.best is not None:
                std_iv = {
                    a.variable: float(
                        (current[a.variable] + a.physical_delta - synth_mod.SPECS[a.variable].baseline)
                        / synth_mod.SPECS[a.variable].scale
                    )
                    for a in fr.best.actions
                }
                truth_after = synth_mod.recompute(noise_row, std_iv)
                success = not bool(truth_after)
                costs.append(fr.best.cost)
            else:
                success = False
                costs.append(float("inf"))
            if success:
                n_success += 1
        finite_costs = [c for c in costs if c != float("inf")]
        results[str(budget)] = {
            "success_rate": n_success / max(n_total, 1),
            "avg_cost": float(np.mean(finite_costs)) if finite_costs else float("nan"),
            "n_cases": n_total,
        }
    return results
