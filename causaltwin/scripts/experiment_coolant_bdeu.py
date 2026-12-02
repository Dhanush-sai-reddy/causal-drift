"""causRCA coolant improvement: bootstrap PC skeleton + BDeu orientation with higher vote threshold.

Coolant: bootstrap PC + BIC gives 0.3333 / SHD 28 / 32 edges (too many extras).
Published: 0.2927 / SHD 14 / nnz 30.
Hypothesis: higher vote threshold + BDeu orientation → fewer edges, higher precision,
better SHD while keeping competitive F1.

No ground truth used for selection.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import warnings as _warnings
_warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import networkx as nx  # noqa: E402
from causallearn.score.LocalScoreFunction import local_score_BDeu  # noqa: E402
from causallearn.search.ConstraintBased.PC import pc  # noqa: E402

from src import load  # noqa: E402
from scripts.run_regimes import expert_edges, graph_metrics, learn_pc_one  # noqa: E402

SUBSYSTEM = "coolant"
ALPHA = 0.05
VOTE_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
OUT = ROOT / "results" / "coolant_bdeu_vote_sweep.json"


def vote_skeleton(frames, names, threshold):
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
    names = load.subsystem_nodes(SUBSYSTEM)
    truth = expert_edges(SUBSYSTEM)
    frames = list(load.load_subsystem_fault_runs(SUBSYSTEM).values())
    print(f"{SUBSYSTEM}: {len(names)} nodes, {len(truth)} truth edges, "
          f"{len(frames)} runs")

    result = {"subsystem": SUBSYSTEM, "n_true": len(truth), "n_nodes": len(names),
              "variants": {}}

    for th in VOTE_THRESHOLDS:
        skeleton = vote_skeleton(frames, names, th)
        scores = bdeu_scores(frames, names, skeleton)
        oriented = set(orient_bdeu(e, scores) for e in sorted(skeleton))
        directed = acyclic(oriented, names)
        m = graph_metrics(directed, truth)
        print(f"  vote={th}: skeleton={len(skeleton)} directed={len(directed)} "
              f"dirF1={m['directed_f1']:.4f} SHD={m['shd']} "
              f"n_learned={m['n_learned']} missing={m['missing']} extra={m['extra']}")
        result["variants"][f"vote_{th}"] = {
            **m, "skeleton_size": len(skeleton),
            "edges": sorted([list(e) for e in directed]),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
