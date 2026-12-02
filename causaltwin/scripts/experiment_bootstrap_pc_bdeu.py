"""Bootstrap PC skeleton + BDeu orientation for causRCA dig_twin.

Hypothesis: our current method uses BIC orientation; BDeu (Bayesian score
designed for discrete data) might orient edges better on the discrete
causRCA data. Bootstrap stability gives the skeleton, BDeu gives direction.

No ground truth used for selection.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import warnings as _warnings
_warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import networkx as nx  # noqa: E402
from causallearn.score.LocalScoreFunction import local_score_BDeu  # noqa: E402

from src import discover_real, load  # noqa: E402
from scripts.run_regimes import expert_edges, graph_metrics, learn_pc_one  # noqa: E402

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
ALPHA = 0.05
CROSS_RUN_VOTE = 0.5
N_BOOT = 20
OUT = ROOT / "results" / "bootstrap_pc_bdeu.json"


def vote_skeleton(frames, names, alpha, threshold):
    """Bootstrap PC: return skeleton edges present in >= threshold of runs."""
    s_votes = collections.defaultdict(lambda: [0.0, 0.0])
    for frame in frames:
        cols = [c for c in names if c in frame.columns]
        if len(cols) < 2:
            continue
        edges = learn_pc_one(frame, cols)
        present = set(cols)
        ordered = sorted(present)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                rec = s_votes[(a, b)]
                rec[0] += 1.0 if ((a, b) in edges or (b, a) in edges) else 0.0
                rec[1] += 1.0
    return {p for p, (c, t) in s_votes.items() if t and c / t >= threshold}


def bdeu_scores(frames, names, skeleton):
    rows = [f[[c for c in names if c in f.columns]] for f in frames]
    pooled = pd.concat(rows, ignore_index=True).fillna(0)
    cols = [c for c in names if c in pooled.columns]
    data = pooled[cols].to_numpy(dtype=float)
    for j in range(data.shape[1]):
        uniq = np.unique(data[:, j])
        if len(uniq) > 1:
            data[:, j] = np.searchsorted(uniq, data[:, j])
    idx = {n: i for i, n in enumerate(cols)}
    out = {}
    for a, b in sorted(skeleton):
        if a not in idx or b not in idx:
            continue
        s_ab = float(local_score_BDeu(data, idx[b], [idx[a]]))
        s_ba = float(local_score_BDeu(data, idx[a], [idx[b]]))
        out[(a, b)] = (s_ab, s_ba, s_ab - s_ba)
    return out


def orient_bdeu(edge, scores):
    a, b = edge
    if edge not in scores:
        return edge
    s_ab, s_ba, _ = scores[edge]
    return (a, b) if s_ab >= s_ba else (b, a)


def acyclic(edges, names):
    g = nx.DiGraph()
    g.add_nodes_from(names)
    out = set()
    for e in sorted(edges):
        if g.has_edge(e[1], e[0]):
            continue
        g.add_edge(*e)
        if nx.is_directed_acyclic_graph(g):
            out.add(e)
        else:
            g.remove_edge(*e)
    return out


def main():
    result = {"protocol": {
        "alpha": ALPHA,
        "cross_run_vote": CROSS_RUN_VOTE,
        "n_boot": N_BOOT,
        "method": "bootstrap PC skeleton + BDeu orientation (replaces BIC orientation)",
    }, "subsystems": {}}

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} truth edges, "
              f"{len(frames)} runs ===", flush=True)

        # Bootstrap PC skeleton
        skeleton = vote_skeleton(frames, names, ALPHA, CROSS_RUN_VOTE)
        print(f"  bootstrap PC skeleton: {len(skeleton)} edges", flush=True)

        # BDeu orientation
        scores = bdeu_scores(frames, names, skeleton)
        oriented = set()
        for edge in sorted(skeleton):
            oriented.add(orient_bdeu(edge, scores))
        directed = acyclic(oriented, names)
        m = graph_metrics(directed, truth)
        print(f"  bootstrap PC + BDeu    : dirF1={m['directed_f1']:.4f} "
              f"SHD={m['shd']} edges={len(directed)}", flush=True)

        result["subsystems"][sub] = {
            "n_true": len(truth),
            "skeleton_size": len(skeleton),
            "bootstrap_pc_bdeu": m,
            "edges": sorted([list(e) for e in directed]),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
