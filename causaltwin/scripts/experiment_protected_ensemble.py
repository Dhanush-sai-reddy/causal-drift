"""Protected-intersection ensemble for causRCA dig_twin.

Strategy (NO ground truth used for selection):
  1. Lock intersection edges (A skeleton ∩ C skeleton) first - these are
     edges both methods agree on, inherently more reliable.
  2. Add A-only skeleton edges sorted by cross-run vote, oriented by BDeu,
     only if they keep the graph acyclic.
  3. Add C-only skeleton edges not in A, oriented by C's BDeu choice,
     only if they keep the graph acyclic.

This protects agreement edges from being blocked by cycles from later-added
edges - the flaw in the previous ensemble (F processed A's edges before
locking intersection, so intersection edges got dropped).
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
OUT = ROOT / "results" / "protected_ensemble.json"


def vote(frames, names, alpha):
    d_votes = collections.defaultdict(lambda: [0.0, 0.0])
    s_votes = collections.defaultdict(lambda: [0.0, 0.0])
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
        ordered = sorted(present)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                rec = s_votes[(a, b)]
                rec[0] += 1.0 if ((a, b) in edges or (b, a) in edges) else 0.0
                rec[1] += 1.0
    directed = {p for p, (c, t) in d_votes.items() if t and c / t >= CROSS_RUN_VOTE}
    skeleton = {p for p, (c, t) in s_votes.items() if t and c / t >= CROSS_RUN_VOTE}
    return directed, skeleton, d_votes, s_votes


def directed_fraction(d_votes, a, b):
    ca, ta = d_votes.get((a, b), [0.0, 0.0])
    return ca / ta if ta else 0.0


def acyclic(edges, names):
    """Greedily drop edges that close a cycle."""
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
    (a, b) = edge
    if edge not in scores:
        return edge  # no opinion, keep as-is
    s_ab, s_ba, margin = scores[edge]
    return (a, b) if s_ab >= s_ba else (b, a)


def acyclic_add(g, edge, names):
    """Add edge to g if acyclic, return new set or None."""
    g2 = nx.DiGraph(g)
    if g2.has_edge(edge[1], edge[0]):
        return None
    g2.add_edge(*edge)
    if nx.is_directed_acyclic_graph(g2):
        return g2.edges()
    return None


def main():
    result = {"protocol": {
        "alpha": ALPHA,
        "cross_run_vote": CROSS_RUN_VOTE,
        "n_boot": N_BOOT,
        "strategy": "protected-intersection: lock A∩C skeleton first, then add "
                    "A-only by vote and C-only by BDeu margin, acyclicity-checked",
    }, "subsystems": {}}

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} truth edges, "
              f"{len(frames)} runs ===", flush=True)

        A_dir, A_skel, d_votes, s_votes = vote(frames, names, ALPHA)
        A_m = graph_metrics(A_dir, truth)
        print(f"  A  authors PC vote        : dirF1={A_m['directed_f1']:.4f} "
              f"SHD={A_m['shd']} edges={len(A_dir)}", flush=True)

        C_dir = None  # compute C skeleton+BDeu
        C_skel_for_bdeu = A_skel  # C uses same skeleton as A for BDeu scoring
        C_oriented = None

        # Compute C: skeleton + BDeu orientation (from previous experiment logic)
        from causallearn.score.LocalScoreFunction import local_score_BDeu as _lsb
        rows = [f[[c for c in names if c in f.columns]] for f in frames]
        pooled = pd.concat(rows, ignore_index=True).fillna(0)
        cols = [c for c in names if c in pooled.columns]
        data = pooled[cols].to_numpy(dtype=float)
        for j in range(data.shape[1]):
            uniq = np.unique(data[:, j])
            if len(uniq) > 1:
                data[:, j] = np.searchsorted(uniq, data[:, j])
        idx = {n: i for i, n in enumerate(cols)}
        C_edges = set()
        for a, b in sorted(A_skel):
            if a not in idx or b not in idx:
                continue
            s_ab = float(_lsb(data, idx[b], [idx[a]]))
            s_ba = float(_lsb(data, idx[a], [idx[b]]))
            C_edges.add((a, b) if s_ab >= s_ba else (b, a))
        C_dir = acyclic(C_edges, names)
        C_m = graph_metrics(C_dir, truth)
        print(f"  C  skeleton+BDeu          : dirF1={C_m['directed_f1']:.4f} "
              f"SHD={C_m['shd']} edges={len(C_dir)}", flush=True)

        # --- Protected ensemble P ---
        # Step 1: lock intersection skeleton edges
        intersection = A_skel & C_dir  # C_dir edges are directed; use their undirected pairs
        # Actually C_dir is directed edges; get undirected skeleton
        C_skel = {tuple(sorted(e)) for e in C_dir}
        intersection_skel = A_skel & C_skel

        g = nx.DiGraph()
        g.add_nodes_from(names)
        locked = set()

        # Step 2: orient intersection edges by BDeu, lock if acyclic
        scores = bdeu_scores(frames, names, A_skel)
        for edge in sorted(intersection_skel):
            oriented = orient_bdeu(edge, scores)
            res = acyclic_add(g, oriented, names)
            if res is not None:
                g = nx.DiGraph(res)
                locked.add(oriented)
        print(f"  P  locked intersection    : {len(locked)} edges", flush=True)

        # Step 3: add A-only skeleton edges by vote confidence
        a_only = A_skel - C_skel
        a_only_sorted = sorted(a_only,
                               key=lambda e: directed_fraction(d_votes, e[0], e[1]) +
                                     directed_fraction(d_votes, e[1], e[0]),
                               reverse=True)
        for edge in a_only_sorted:
            conf = max(directed_fraction(d_votes, edge[0], edge[1]),
                       directed_fraction(d_votes, edge[1], edge[0]))
            oriented = orient_bdeu(edge, scores)
            res = acyclic_add(g, oriented, names)
            if res is not None:
                g = nx.DiGraph(res)
                locked.add(oriented)
        print(f"  P  added A-only           : {len(locked) - len(intersection_skel)} new edges", flush=True)

        # Step 4: add C-only skeleton edges not in A
        c_only = C_skel - A_skel
        c_only_sorted = sorted(c_only, key=lambda e: abs(scores.get(e, (0, 0, 0))[2]), reverse=True)
        for edge in c_only_sorted:
            oriented = orient_bdeu(edge, scores)
            res = acyclic_add(g, oriented, names)
            if res is not None:
                g = nx.DiGraph(res)
                locked.add(oriented)
        print(f"  P  added C-only           : {len(locked) - len(a_only) - len(intersection_skel)} new edges", flush=True)

        P_m = graph_metrics(locked, truth)
        print(f"  P  protected ensemble     : dirF1={P_m['directed_f1']:.4f} "
              f"SHD={P_m['shd']} edges={len(locked)}", flush=True)

        result["subsystems"][sub] = {
            "n_true": len(truth),
            "A_authors_pc_vote": A_m,
            "C_skeleton_bdeu": C_m,
            "P_protected_ensemble": P_m,
            "P_details": {
                "intersection_size": len(intersection_skel),
                "locked_intersection": len(locked) - (len(locked) - len(intersection_skel)),
                "a_only_size": len(a_only),
                "c_only_size": len(c_only),
                "final_size": len(locked),
            },
            "edges": {
                "A": sorted([list(e) for e in A_dir]),
                "C": sorted([list(e) for e in C_dir]),
                "P": sorted([list(e) for e in locked]),
            },
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
