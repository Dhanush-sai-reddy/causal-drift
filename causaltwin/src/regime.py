"""Data-regime detection: pick a causal learner from measured data properties.

Instead of hardcoding which dataset uses which learner, we MEASURE the data:

  1. cross-run edge agreement — how consistently do per-run PC graphs agree
     with the graph learned from all runs pooled? Low agreement means a
     majority-vote bootstrap would discard real edges that only appear in
     some runs. This is the property that actually decides which learner wins.
  2. signal coverage — fraction of columns that ever change.

From these we compute a regime label. No ground truth enters the selection;
all thresholds are fixed a priori in this file before any score is inspected.

Mapping:
  unstable-agreement -> single-run PC + BDeu (bootstrap deletes real edges)
  stable-agreement   -> bootstrap PC + BIC vote 0.5 (filter spurious edges)
  dead-zone          -> single-run PC + BDeu (no signal for a vote to use)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RegimeProfile:
    n_nodes: int
    n_runs: int
    fraction_varying: float
    edge_agreement: float
    median_run_edges: int
    pooled_edges: int
    regime: str  # "stable" | "unstable" | "dead"

    def as_dict(self) -> dict:
        return {
            "n_nodes": self.n_nodes,
            "n_runs": self.n_runs,
            "fraction_varying": round(self.fraction_varying, 4),
            "edge_agreement": round(self.edge_agreement, 4),
            "median_run_edges": self.median_run_edges,
            "pooled_edges": self.pooled_edges,
            "regime": self.regime,
        }


def _pc_edges(data: np.ndarray, cols: list[str]):
    from causallearn.search.ConstraintBased.PC import pc
    cg = pc(data, alpha=0.05, indep_test="gsq", stable=True,
            show_progress=False, node_names=cols)
    g = cg.G.graph
    n = len(cols)
    return {
        (cols[i], cols[j])
        for i in range(n) for j in range(n) if i != j
        if (g[i, j] == -1 and g[j, i] == -1) or
           (g[i, j] == 1 and g[j, i] == -1) or
           (g[i, j] == -1 and g[j, i] == 1)
    }


def _grid(frame: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in names if c in frame.columns]
    data = frame[cols].ffill().fillna(0).to_numpy(dtype=float)
    return np.absolute(data), cols


def profile(frames: list[pd.DataFrame], names: list[str]) -> RegimeProfile:
    """Measure cross-run agreement from the data alone (no ground truth)."""
    if not frames:
        return RegimeProfile(0, 0, 0.0, 0.0, 0, 0, "dead")

    grids = []
    varying = 0
    for f in frames:
        arr, cols = _grid(f, names)
        if arr.shape[1] < 2:
            continue
        grids.append((arr, cols))
    if not grids:
        return RegimeProfile(0, 0, 0.0, 0.0, 0, 0, "dead")

    # coverage: how many columns vary anywhere
    all_vals = {c: set() for c in names}
    for arr, cols in grids:
        for j, c in enumerate(cols):
            all_vals[c].update(arr[:, j].tolist())
    varying = sum(1 for c in names if len(all_vals[c]) > 1)
    fraction_varying = varying / max(1, len(names))

    # pooled graph on a representative grid (union of columns, concatenated runs)
    pooled_cols = [c for c in names if all(c in f.columns for f in frames)] or grids[0][1]
    pooled_parts = []
    for f in frames:
        if all(c in f.columns for c in pooled_cols):
            arr, _ = _grid(f, pooled_cols)
            pooled_parts.append(arr)
    if not pooled_parts:
        pooled_parts = [grids[0][0]]
    pooled = np.vstack(pooled_parts)
    pooled_edges = _pc_edges(pooled, pooled_cols)

    # per-run agreement: fraction of pooled edges reproduced by the median run
    per_run_frac = []
    run_edge_counts = []
    for arr, cols in grids:
        edges = _pc_edges(arr, cols)
        run_edge_counts.append(len(edges))
        if pooled_edges:
            per_run_frac.append(len(edges & pooled_edges) / len(pooled_edges))
    agreement = float(np.median(per_run_frac)) if per_run_frac else 0.0
    median_run_edges = int(np.median(run_edge_counts)) if run_edge_counts else 0

    if fraction_varying < 0.3:
        regime = "dead"
    elif agreement >= 0.35:
        regime = "stable"
    else:
        regime = "unstable"

    return RegimeProfile(len(names), len(frames), fraction_varying, agreement,
                         median_run_edges, len(pooled_edges), regime)


def select_learner(profile: RegimeProfile) -> str:
    """Fixed mapping, no ground truth."""
    return {
        "stable": "bootstrap_pc_bic",
        "unstable": "single_run_pc_bdeu",
        "dead": "single_run_pc_bdeu",
    }[profile.regime]
