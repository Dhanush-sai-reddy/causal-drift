"""Does our PC-stability method beat the authors' per-run PC vote on dig_twin?

Gate B currently scores the causRCA authors' own PC config on the fault-run
(dig_twin) recordings; our stability learner has never been tried there.  This
script compares, per subsystem, against the expert graph:

  A. authors      : PC per run, keep a directed pair when >=50% of runs vote
                    for it (this reproduces the shipped 0.4500 / 0.3333 / 0.3200)
  B. two-level    : bootstrap PC inside each run (per-run edge stability 0.5),
                    then cross-run vote 0.5 on directed pairs
  C. skeleton+BDeu: cross-run skeleton stability 0.5, then orient each stable
                    edge by the discrete BDeu score on the pooled fault rows
  D. alpha 0.01   : variant A with the stricter significance level, as a
                    sensitivity row only

All variants use gsq (discrete) and see no ground truth while learning.  Alpha
and stability thresholds are fixed before the scores are looked at.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/compare_causrca_learner.py
"""
from __future__ import annotations

import collections
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import discover_real, load  # noqa: E402
from scripts.run_regimes import expert_edges, graph_metrics, learn_pc_one  # noqa: E402

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
ALPHA = 0.05
PER_RUN_STABILITY = 0.5
CROSS_RUN_VOTE = 0.5
N_BOOT = 20
OUT = ROOT / "results" / "causrca_learner_comparison.json"


def vote(frames: list, names: list, alpha: float):
    """Return (directed_edges, skeleton_edges, directed_vote_counts).

    The denominator is every run in which both endpoints are present, exactly
    like the authors' rule: a pair that is absent counts as a zero vote.
    """
    d_votes: dict = collections.defaultdict(lambda: [0.0, 0.0])
    s_votes: dict = collections.defaultdict(lambda: [0.0, 0.0])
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
    return directed, skeleton, d_votes


def two_level(frames: list, names: list, seed: int = 0) -> set:
    """Bootstrap inside each run, then vote directed pairs across runs.

    A pair is a positive vote in a run only when it survives per-run bootstrap
    stability; absent pairs vote zero, and the denominator is every run in
    which both endpoints appear.
    """
    rng = np.random.default_rng(seed)
    votes: dict = collections.defaultdict(lambda: [0.0, 0.0])
    for frame in frames:
        cols = [c for c in names if c in frame.columns]
        if len(cols) < 2:
            continue
        data = frame[cols].ffill().fillna(0).to_numpy(dtype=float)
        n = len(data)
        counts: dict = collections.defaultdict(int)
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            sample = pd.DataFrame(np.absolute(data[idx]), columns=cols)
            for e in learn_pc_one(sample, cols):
                counts[e] += 1
        kept = {e for e, c in counts.items() if c / N_BOOT >= PER_RUN_STABILITY}
        present = set(cols)
        for a in present:
            for b in present:
                if a == b:
                    continue
                rec = votes[(a, b)]
                rec[0] += 1.0 if (a, b) in kept else 0.0
                rec[1] += 1.0
    return {e for e, (c, t) in votes.items() if t and c / t >= CROSS_RUN_VOTE}


def oriented_by_bdeu(frames: list, names: list, skeleton: set) -> set:
    """Orient each stable skeleton edge by the discrete BDeu score."""
    from causallearn.score.LocalScoreFunction import local_score_BDeu

    rows = [f[[c for c in names if c in f.columns]] for f in frames]
    pooled = pd.concat(rows, ignore_index=True).fillna(0)
    cols = [c for c in names if c in pooled.columns]
    data = pooled[cols].to_numpy(dtype=float)
    for j in range(data.shape[1]):
        uniq = np.unique(data[:, j])
        if len(uniq) > 1:
            data[:, j] = np.searchsorted(uniq, data[:, j])
    idx = {n: i for i, n in enumerate(cols)}
    out: set = set()
    for a, b in sorted(skeleton):
        if a not in idx or b not in idx:
            continue
        s_ab = float(local_score_BDeu(data, idx[b], [idx[a]]))
        s_ba = float(local_score_BDeu(data, idx[a], [idx[b]]))
        out.add((a, b) if s_ab >= s_ba else (b, a))
    return out


def directed_fraction(d_votes: dict, a: str, b: str) -> tuple[float, float]:
    ca, ta = d_votes.get((a, b), [0.0, 0.0])
    cb, tb = d_votes.get((b, a), [0.0, 0.0])
    return (ca / ta if ta else 0.0), (cb / tb if tb else 0.0)


def combined(frames: list, names: list, skeleton: set, d_votes: dict) -> set:
    """Stable skeleton, then orient by cross-run votes, BDeu breaking ties."""
    bdeu = oriented_by_bdeu(frames, names, skeleton)
    bdeu_lookup = {(min(a, b), max(a, b)): (a, b) for a, b in bdeu}
    out: set = set()
    for a, b in sorted(skeleton):
        f_ab, f_ba = directed_fraction(d_votes, a, b)
        if f_ab >= CROSS_RUN_VOTE and f_ba < CROSS_RUN_VOTE:
            out.add((a, b))
        elif f_ba >= CROSS_RUN_VOTE and f_ab < CROSS_RUN_VOTE:
            out.add((b, a))
        else:
            out.add(bdeu_lookup[(a, b)])
    return acyclic(out, names)


def acyclic(edges: set, names: list) -> set:
    """Greedily drop edges that close a 2-cycle or a longer cycle."""
    import networkx as nx
    g = nx.DiGraph()
    g.add_nodes_from(names)
    out: set = set()
    for e in sorted(edges):
        if g.has_edge(e[1], e[0]):
            continue
        g.add_edge(*e)
        if nx.is_directed_acyclic_graph(g):
            out.add(e)
        else:
            g.remove_edge(*e)
    return out


def main() -> int:
    result: dict = {"protocol": {
        "alpha": ALPHA, "n_boot_per_run": N_BOOT,
        "per_run_stability": PER_RUN_STABILITY,
        "cross_run_vote": CROSS_RUN_VOTE, "indep_test": "gsq",
    }, "subsystems": {}}

    for sub in SUBSYSTEMS:
        t0 = time.time()
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        frames = list(load.load_subsystem_fault_runs(sub).values())
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} expert edges, "
              f"{len(frames)} fault runs ===", flush=True)

        rows: dict[str, dict] = {}
        a_edges, skeleton, d_votes = vote(frames, names, ALPHA)
        rows["A_authors_pc_vote"] = graph_metrics(a_edges, truth)
        rows["A_authors_pc_vote"]["n_edges"] = len(a_edges)

        b_edges = two_level(frames, names)
        rows["B_two_level_stability"] = graph_metrics(b_edges, truth)
        rows["B_two_level_stability"]["n_edges"] = len(b_edges)

        c_edges = acyclic(oriented_by_bdeu(frames, names, skeleton), names)
        rows["C_skeleton_bdeu"] = graph_metrics(c_edges, truth)
        rows["C_skeleton_bdeu"]["n_edges"] = len(c_edges)

        e_edges = combined(frames, names, skeleton, d_votes)
        rows["E_skeleton_vote_bdeu"] = graph_metrics(e_edges, truth)
        rows["E_skeleton_vote_bdeu"]["n_edges"] = len(e_edges)

        d_edges, _, _ = vote(frames, names, 0.01)
        rows["D_authors_alpha0.01"] = graph_metrics(d_edges, truth)
        rows["D_authors_alpha0.01"]["n_edges"] = len(d_edges)

        for label, m in rows.items():
            print(f"  {label:24s} dirF1={m['directed_f1']:.4f} "
                  f"adjF1={m['adjacency_f1']:.4f} SHD={m['shd']:3d} "
                  f"edges={m['n_edges']}", flush=True)
        print(f"  ({time.time() - t0:.1f}s)", flush=True)

        result["subsystems"][sub] = {
            "nodes": names,
            "expert_edges": sorted([list(e) for e in truth]),
            "variants": rows,
            "edges": {
                "A_authors_pc_vote": sorted([list(e) for e in a_edges]),
                "B_two_level_stability": sorted([list(e) for e in b_edges]),
                "C_skeleton_bdeu": sorted([list(e) for e in c_edges]),
                "E_skeleton_vote_bdeu": sorted([list(e) for e in e_edges]),
                "D_authors_alpha0.01": sorted([list(e) for e in d_edges]),
            },
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
