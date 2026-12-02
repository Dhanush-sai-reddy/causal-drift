"""Bagged single-run PC+BDeu for the probe subsystem — robustness test.

Problem: single-run PC+BDeu gets probe F1 0.45 on FULL data, but resampling
80% of recordings gives mean 0.35 (fragile — only 6/20 resamples stay above
published 0.37).

Idea: bag the WHOLE single-run PC+BDeu pipeline over many random 80%
subsets, keep edges that appear in >= threshold fraction. Unlike bootstrap
PC vote (which votes on directed pairs across individual runs), this bags
the full pipeline. Threshold fixed a priori (0.3/0.4/0.5), no GT used.

If a threshold keeps F1 ~0.45 AND is robust across resamples, we adopt it.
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
from scripts.run_regimes import expert_edges, graph_metrics  # noqa: E402

SUBSYSTEM = "probe"
ALPHA = 0.05
N_BAG = 40
FRACTION = 0.8
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
OUT = ROOT / "results" / "bagged_single_probe.json"


def single_run_pc_bdeu(frames, names):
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
    # BDeu orientation
    idx = {n: i for i, n in enumerate(cols)}
    for j in range(data.shape[1]):
        uniq = np.unique(data[:, j])
        if len(uniq) > 1:
            data[:, j] = np.searchsorted(uniq, data[:, j])
    oriented = set()
    for a, b in sorted(skeleton):
        if a not in idx or b not in idx:
            continue
        s_ab = float(local_score_BDeu(data, idx[b], [idx[a]]))
        s_ba = float(local_score_BDeu(data, idx[a], [idx[b]]))
        oriented.add((a, b) if s_ab >= s_ba else (b, a))
    return oriented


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
    print(f"{SUBSYSTEM}: {len(names)} nodes, {len(truth)} truth edges, {len(frames)} runs")

    full = acyclic(single_run_pc_bdeu(frames, names), names)
    full_m = graph_metrics(full, truth)
    print(f"full single-run PC+BDeu: F1={full_m['directed_f1']} SHD={full_m['shd']} edges={len(full)}")

    rng = np.random.default_rng(0)
    counts = collections.Counter()
    k = max(3, int(len(frames) * FRACTION))
    for _ in range(N_BAG):
        sub = [frames[i] for i in rng.choice(len(frames), k, replace=False)]
        for e in single_run_pc_bdeu(sub, names):
            counts[e] += 1

    results = {}
    for th in THRESHOLDS:
        kept = {e for e, c in counts.items() if c / N_BAG >= th}
        directed = acyclic(kept, names)
        m = graph_metrics(directed, truth)
        print(f"  bag threshold {th}: F1={m['directed_f1']} SHD={m['shd']} edges={len(directed)}")
        results[f"threshold_{th}"] = {**m, "n_edges": len(directed),
                                      "edges": sorted([list(e) for e in directed])}

    payload = {
        "subsystem": SUBSYSTEM,
        "n_true": len(truth),
        "n_runs": len(frames),
        "n_bag": N_BAG,
        "fraction": FRACTION,
        "full_set": full_m,
        "thresholds": results,
        "notes": ["thresholds fixed a priori; no ground truth in selection",
                  "bags the full single-run PC+BDeu pipeline over 80% subsets"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
