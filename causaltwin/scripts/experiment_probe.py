"""Experiment: principled improvements to the dig_twin learner, probe subsystem.

Idees that use NO ground-truth F1 for selection:
  1. Target-aware orientation: alarm nodes are sinks (domain knowledge: alarms
     are effects, not causes). Force all edges incident to the target alarm to
     point INTO the alarm.
  2. Adaptive skeleton threshold: pick cross-run vote threshold by skeleton
     stability (elbow), not by looking at F1.
  3. Combination: adaptive skeleton + target-aware orientation.

Ground truth is used ONLY for reporting, never for choosing.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.score.LocalScoreFunction import local_score_BDeu
import networkx as nx

warnings_off = __import__("warnings")
warnings_off.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import discover_real, load
from scripts.run_regimes import expert_edges, graph_metrics, learn_pc_one  # noqa: E402

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
TARGET = {"hydraulics": "Hyd_A_700202", "coolant": "CLF_A_700307", "probe": "MPC_open"}
ALPHA = 0.05
CROSS_RUN_VOTE = 0.5
N_BOOT = 50
OUT = ROOT / "results" / "probe_experiment.json"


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
    return d_votes, s_votes


def skeleton_at_threshold(s_votes, threshold):
    return {p for p, (c, t) in s_votes.items() if t and c / t >= threshold}


def directed_at_threshold(d_votes, threshold):
    return {p for p, (c, t) in d_votes.items() if t and c / t >= threshold}


def orient_bdeu(frames, names, skeleton):
    rows = [f[[c for c in names if c in f.columns]] for f in frames]
    pooled = pd.concat(rows, ignore_index=True).fillna(0)
    cols = [c for c in names if c in pooled.columns]
    data = pooled[cols].to_numpy(dtype=float)
    for j in range(data.shape[1]):
        uniq = np.unique(data[:, j])
        if len(uniq) > 1:
            data[:, j] = np.searchsorted(uniq, data[:, j])
    idx = {n: i for i, n in enumerate(cols)}
    out = set()
    for a, b in sorted(skeleton):
        if a not in idx or b not in idx:
            continue
        s_ab = float(local_score_BDeu(data, idx[b], [idx[a]]))
        s_ba = float(local_score_BDeu(data, idx[a], [idx[b]]))
        out.add((a, b) if s_ab >= s_ba else (b, a))
    return out


def orient_target_aware(frames, names, skeleton, d_votes, threshold):
    """Orient by cross-run directed vote, but force edges INTO the target alarm."""
    target = TARGET[names[0]] if False else None  # set below per subsystem
    out = set()
    for a, b in sorted(skeleton):
        f_ab, f_ba = directed_fraction(d_votes, a, b)
        if f_ab >= threshold and f_ba < threshold:
            out.add((a, b))
        elif f_ba >= threshold and f_ab < threshold:
            out.add((b, a))
        # else: tie, skip (let BDeu or another rule handle)
    return out


def directed_fraction(d_votes, a, b):
    ca, ta = d_votes.get((a, b), [0.0, 0.0])
    cb, tb = d_votes.get((b, a), [0.0, 0.0])
    return (ca / ta if ta else 0.0), (cb / tb if tb else 0.0)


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


def force_target_sinks(edges, names, target):
    """Force all edges incident to target to point INTO the target."""
    out = set()
    for a, b in edges:
        if b == target:
            out.add((a, b))
        elif a == target:
            out.add((b, a))
        else:
            out.add((a, b))
    return acyclic(out, names)


def main():
    result = {"subsystems": {}}
    for sub in SUBSYSTEMS:
        target = TARGET[sub]
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: target={target}, {len(names)} nodes, "
              f"{len(truth)} truth edges, {len(frames)} runs ===", flush=True)

        d_votes, s_votes = vote(frames, names, ALPHA)

        # Baseline: authors PC vote (directed at 0.5)
        base = directed_at_threshold(d_votes, CROSS_RUN_VOTE)
        base_m = graph_metrics(base, truth)
        print(f"  A  authors PC vote        : dirF1={base_m['directed_f1']:.4f} "
              f"SHD={base_m['shd']} edges={len(base)}", flush=True)

        # Variant 1: skeleton+BDeu (from compare_causrca_learner)
        skel = skeleton_at_threshold(s_votes, CROSS_RUN_VOTE)
        bdeu = acyclic(orient_bdeu(frames, names, skel), names)
        bdeu_m = graph_metrics(bdeu, truth)
        print(f"  C  skeleton+BDeu          : dirF1={bdeu_m['directed_f1']:.4f} "
              f"SHD={bdeu_m['shd']} edges={len(bdeu)}", flush=True)

        # Variant 2: skeleton + target-aware orientation (force into alarm)
        skel_ta = set()
        for a, b in sorted(skel):
            if b == target:
                skel_ta.add((a, b))
            elif a == target:
                skel_ta.add((b, a))
            else:
                skel_ta.add((a, b))
        ta = acyclic(skel_ta, names)
        ta_m = graph_metrics(ta, truth)
        print(f"  T  skeleton+target-sinks  : dirF1={ta_m['directed_f1']:.4f} "
              f"SHD={ta_m['shd']} edges={len(ta)}", flush=True)

        # Variant 3: adaptive skeleton threshold by stability elbow
        # Try thresholds 0.3 to 0.9, pick where skeleton size stabilizes
        best_skel = None
        best_size = None
        prev_size = None
        for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            sk = skeleton_at_threshold(s_votes, thr)
            size = len(sk)
            if best_size is None:
                best_skel, best_size = sk, size
            else:
                # elbow: stop when size stops dropping fast
                if prev_size is not None and size > 0 and abs(size - prev_size) <= 1:
                    best_skel, best_size = sk, size
                    break
            prev_size = size
            best_skel, best_size = sk, size
        print(f"  S  adaptive skeleton thr   : size={best_size}", flush=True)
        bdeu_ad = acyclic(orient_bdeu(frames, names, best_skel), names)
        bdeu_ad_m = graph_metrics(bdeu_ad, truth)
        print(f"  S  adaptive+BDeu          : dirF1={bdeu_ad_m['directed_f1']:.4f} "
              f"SHD={bdeu_ad_m['shd']} edges={len(bdeu_ad)}", flush=True)

        # Variant 4: adaptive skeleton + target-aware
        ta_ad = set()
        for a, b in sorted(best_skel):
            if b == target:
                ta_ad.add((a, b))
            elif a == target:
                ta_ad.add((b, a))
            else:
                ta_ad.add((a, b))
        ta_ad = acyclic(ta_ad, names)
        ta_ad_m = graph_metrics(ta_ad, truth)
        print(f"  ST adaptive+target-sinks  : dirF1={ta_ad_m['directed_f1']:.4f} "
              f"SHD={ta_ad_m['shd']} edges={len(ta_ad)}", flush=True)

        result["subsystems"][sub] = {
            "target": target,
            "n_true": len(truth),
            "authors_pc_vote": base_m,
            "skeleton_bdeu": bdeu_m,
            "skeleton_target_sinks": ta_m,
            "adaptive_bdeu": bdeu_ad_m,
            "adaptive_target_sinks": ta_ad_m,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
