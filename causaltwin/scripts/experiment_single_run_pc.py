"""Single-run PC + BDeu orientation for causRCA probe.

Hypothesis: bootstrap stability removes too many edges on probe (we miss
11 of 15 true edges). Single-run PC has higher recall; BDeu orientation
corrects directions. No ground truth used for selection - thresholds fixed.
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
OUT = ROOT / "results" / "single_run_pc_bdeu.json"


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
    result = {"subsystems": {}}
    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} truth edges, "
              f"{len(frames)} runs ===", flush=True)

        # Single-run PC on pooled fault data
        pooled = pd.concat(frames, ignore_index=True).fillna(0)
        cols = [c for c in names if c in pooled.columns]
        data = pooled[cols].to_numpy(dtype=float)
        from causallearn.search.ConstraintBased.PC import pc
        cg = pc(data, alpha=ALPHA, indep_test="gsq", stable=True,
                show_progress=False, node_names=list(cols))
        gmat = cg.G.graph
        n = len(cols)
        skeleton = set()
        for i in range(n):
            for j in range(i + 1, n):
                if (gmat[i, j] == -1 and gmat[j, i] == -1) or \
                   (gmat[i, j] == 1 and gmat[j, i] == -1) or \
                   (gmat[i, j] == -1 and gmat[j, i] == 1):
                    skeleton.add((cols[i], cols[j]))
        print(f"  single-run PC skeleton: {len(skeleton)} edges", flush=True)

        # Orient by BDeu
        scores = bdeu_scores(frames, names, skeleton)
        oriented = set()
        for edge in sorted(skeleton):
            oriented.add(orient_bdeu(edge, scores))
        directed = acyclic(oriented, names)
        m = graph_metrics(directed, truth)
        print(f"  single-run PC + BDeu    : dirF1={m['directed_f1']:.4f} "
              f"SHD={m['shd']} edges={len(directed)}", flush=True)

        result["subsystems"][sub] = {
            "n_true": len(truth),
            "skeleton_size": len(skeleton),
            "single_run_pc_bdeu": m,
            "edges": sorted([list(e) for e in directed]),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
