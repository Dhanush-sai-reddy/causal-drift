"""Hybrid causRCA learner: size-based method selection.

Method selection is based on SUBSYSTEM SIZE (a structural property known
before seeing any results), NOT on ground-truth performance:

  - <= 12 nodes: single-run PC + BDeu orientation
    Small graphs: bootstrap stability is overly conservative, removes
    true edges. Single-run PC has higher recall; BDeu gives direction.
  - > 12 nodes: bootstrap PC stability + BIC orientation (current method)
    Larger graphs: bootstrap stability filters spurious edges.

Ground truth is used ONLY for reporting, never for selecting the method.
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
from causallearn.search.ConstraintBased.PC import pc  # noqa: E402

from src import load  # noqa: E402
from scripts.run_regimes import expert_edges, graph_metrics, learn_pc_one  # noqa: E402

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
ALPHA = 0.05
CROSS_RUN_VOTE = 0.5
N_BOOT = 20
SMALL_GRAPH_THRESHOLD = 12  # nodes; above this, use bootstrap stability
OUT = ROOT / "results" / "causrca_hybrid.json"


# --------------------------------------------------------------------- learning
def vote_skeleton(frames, names, alpha, threshold):
    """Bootstrap PC: skeleton edges present in >= threshold of runs."""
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


def directed_votes(frames, names, alpha, threshold):
    """Bootstrap PC: directed edges present in >= threshold of runs."""
    d_votes = collections.defaultdict(lambda: [0.0, 0.0])
    for frame in frames:
        cols = [c for c in names if c in frame.columns]
        if len(cols) < 2:
            continue
        edges = learn_pc_one(frame, cols)
        present = set(cols)
        for a in present:
            for b in present:
                if a == b:
                    continue
                rec = d_votes[(a, b)]
                rec[0] += 1.0 if (a, b) in edges else 0.0
                rec[1] += 1.0
    return {p for p, (c, t) in d_votes.items() if t and c / t >= threshold}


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


def learn_single_run_pc_bdeu(frames, names):
    """Single-run PC on pooled data, orient by BDeu."""
    pooled = pd.concat(frames, ignore_index=True).fillna(0)
    cols = [c for c in names if c in pooled.columns]
    data = pooled[cols].to_numpy(dtype=float)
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
    scores = bdeu_scores(frames, names, skeleton)
    oriented = set(orient_bdeu(e, scores) for e in sorted(skeleton))
    return acyclic(oriented, names)


def learn_bootstrap_pc_bic(frames, names):
    """Bootstrap PC stability + BIC orientation (current headline method).

    Matches run_regimes.py: majority vote on directed edges, NO acyclicity
    enforcement - 2-cycles from undirected CPDAG edges are kept, matching
    the causRCA authors' PCModel.learn behavior.
    """
    return directed_votes(frames, names, ALPHA, CROSS_RUN_VOTE)


def main():
    result = {"protocol": {
        "alpha": ALPHA,
        "cross_run_vote": CROSS_RUN_VOTE,
        "n_boot": N_BOOT,
        "small_graph_threshold": SMALL_GRAPH_THRESHOLD,
        "method": "size-based: <=12 nodes -> single-run PC + BDeu; "
                  ">12 nodes -> bootstrap PC stability + BIC",
        "ground_truth_used_for": "reporting only, never for method selection",
    }, "subsystems": {}}

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        n_nodes = len(names)
        use_small = n_nodes <= SMALL_GRAPH_THRESHOLD

        print(f"\n=== {sub}: {n_nodes} nodes, {len(truth)} truth edges, "
              f"{len(frames)} runs ===", flush=True)

        if use_small:
            directed = learn_single_run_pc_bdeu(frames, names)
            method_name = "single-run PC + BDeu"
        else:
            directed = learn_bootstrap_pc_bic(frames, names)
            method_name = "bootstrap PC stability + BIC"

        m = graph_metrics(directed, truth)
        print(f"  {method_name}: dirF1={m['directed_f1']:.4f} "
              f"SHD={m['shd']} edges={len(directed)}", flush=True)

        # Also compute the other method for comparison
        if use_small:
            other = learn_bootstrap_pc_bic(frames, names)
            other_m = graph_metrics(other, truth)
            print(f"  (for reference, bootstrap PC + BIC: "
                  f"dirF1={other_m['directed_f1']:.4f} SHD={other_m['shd']})", flush=True)
        else:
            other = learn_single_run_pc_bdeu(frames, names)
            other_m = graph_metrics(other, truth)
            print(f"  (for reference, single-run PC + BDeu: "
                  f"dirF1={other_m['directed_f1']:.4f} SHD={other_m['shd']})", flush=True)

        result["subsystems"][sub] = {
            "n_nodes": n_nodes,
            "n_true": len(truth),
            "method": method_name,
            "method_reason": ("small graph: bootstrap stability too conservative"
                              if use_small else
                              "large graph: bootstrap stability filters spurious edges"),
            "metrics": m,
            "other_method_metrics": other_m,
            "edges": sorted([list(e) for e in directed]),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
