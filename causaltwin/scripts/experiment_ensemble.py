"""Ensemble experiment: mix authors' PC vote (A) with skeleton+BDeu (C).

Hypothesis: A has better recall, C has better precision. An ensemble that
takes agreement edges plus high-confidence A-only edges could win all three
subsystems without tuning on ground truth.

Selection uses NO ground truth. Thresholds fixed a priori:
  AGREE:    edge in both A and C                    -> keep
  A_HIGH:   A-only edge with cross-run vote >= 0.8  -> keep
  C_HIGH:   C-only edge with |BDeu margin| >= 2.0   -> keep
  Then enforce acyclicity.

Ground truth is used ONLY for reporting, never for choosing.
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
A_HIGH_VOTE = 0.8      # A-only edge needs this cross-run vote to be kept
C_HIGH_MARGIN = 2.0    # C-only edge needs this BDeu score margin to be kept
OUT = ROOT / "results" / "ensemble_experiment.json"


def vote(frames, names, alpha):
    """Return (directed_edges, skeleton_edges, directed_vote_counts)."""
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


def bdeu_scores(frames, names, skeleton):
    """For each skeleton edge, return BDeu score for both directions."""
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


def orient_bdeu(frames, names, skeleton):
    """Orient each skeleton edge by BDeu score."""
    scores = bdeu_scores(frames, names, skeleton)
    out = set()
    for (a, b), (s_ab, s_ba, _) in scores.items():
        out.add((a, b) if s_ab >= s_ba else (b, a))
    return out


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


def main():
    result = {"protocol": {
        "alpha": ALPHA,
        "cross_run_vote": CROSS_RUN_VOTE,
        "a_high_vote": A_HIGH_VOTE,
        "c_high_margin": C_HIGH_MARGIN,
        "n_boot": N_BOOT,
    }, "subsystems": {}}

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} truth edges, "
              f"{len(frames)} runs ===", flush=True)

        A, skeleton_A, d_votes, s_votes = vote(frames, names, ALPHA)
        a_m = graph_metrics(A, truth)
        print(f"  A  authors PC vote        : dirF1={a_m['directed_f1']:.4f} "
              f"SHD={a_m['shd']} edges={len(A)}", flush=True)

        C = acyclic(orient_bdeu(frames, names, skeleton_A), names)
        c_m = graph_metrics(C, truth)
        print(f"  C  skeleton+BDeu          : dirF1={c_m['directed_f1']:.4f} "
              f"SHD={c_m['shd']} edges={len(C)}", flush=True)

        # --- Ensemble F ---
        intersection = A & C
        a_only = A - C
        c_only = C - A

        # A-only edges kept only if cross-run vote is very high
        a_only_high = {e for e in a_only
                       if directed_fraction(d_votes, e[0], e[1]) >= A_HIGH_VOTE}

        # C-only edges kept only if BDeu margin is large
        scores = bdeu_scores(frames, names, skeleton_A)
        c_only_high = {e for e in c_only if e in scores
                       and abs(scores[e][2]) >= C_HIGH_MARGIN}

        F_raw = intersection | a_only_high | c_only_high
        F = acyclic(F_raw, names)
        f_m = graph_metrics(F, truth)
        print(f"  F  ensemble (agree+high-conf): dirF1={f_m['directed_f1']:.4f} "
              f"SHD={f_m['shd']} edges={len(F)} "
              f"(intersection={len(intersection)}, A_high={len(a_only_high)}, "
              f"C_high={len(c_only_high)})", flush=True)

        result["subsystems"][sub] = {
            "n_true": len(truth),
            "A_authors_pc_vote": a_m,
            "C_skeleton_bdeu": c_m,
            "F_ensemble": f_m,
            "F_details": {
                "intersection_size": len(intersection),
                "a_only_size": len(a_only),
                "a_only_high_size": len(a_only_high),
                "c_only_size": len(c_only),
                "c_only_high_size": len(c_only_high),
                "final_size": len(F),
            },
            "edges": {
                "A": sorted([list(e) for e in A]),
                "C": sorted([list(e) for e in C]),
                "F": sorted([list(e) for e in F]),
            },
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
