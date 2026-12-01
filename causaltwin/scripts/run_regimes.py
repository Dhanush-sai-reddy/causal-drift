
"""GATE B: three data regimes, each scored against the causRCA expert graph.

Regime (i)  OBSERVATIONAL ONLY  -- real_op only. CONTRACT-compliant headline.
Regime (ii) FAULT-INJECTED ONLY -- dig_twin only. Rich variation, but fault
                                  injection can invert causal direction.
Regime (iii) PUBLISHED PROTOCOL  -- dig_twin + top-10 real_op POOLED, exactly
                                  as causRCA's own eval/cd/cd_eval.py does.
                                  This is the ONLY regime that can reach the
                                  paper's F1 0.40 / 0.37, and it is FORBIDDEN
                                  by CONTRACT rule 4 as a headline claim.
                                  Kept as a labelled reproduction row.

Learner: the authors' PC config -- alpha=0.05, indep_test='gsq', stable=True,
majority-vote threshold 0.5, per-dataset 500 ms discretisation with constant
columns removed, votes counted only over the adjacency matrices where both
endpoints are present.

Output: results/causrca_graph.json is NOT touched. This writes
        results/causrca_regimes.json.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py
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

from src import load  # noqa: E402

OUT = ROOT / "results" / "causrca_regimes.json"

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
ALPHA = 0.05          # authors' pc_default
INDEP_TEST = "gsq"    # authors' pc_default
VOTE_THRESHOLD = 0.5  # authors' pc_default
N_REAL_OP_TOP = 10    # authors' real_op_top_n


def expert_edges(subsystem: str) -> set:
    """Expert edges whose both endpoints are inside the subsystem."""
    nodes = set(load.subsystem_nodes(subsystem))
    edges_df = pd.read_csv(load.data_dir() / "expert_graph" / "all_edges.csv")
    return {
        (r["source_label"], r["target_label"])
        for _, r in edges_df.iterrows()
        if r["source_label"] in nodes and r["target_label"] in nodes
    }


def graph_metrics(learned: set, truth: set) -> dict:
    """SHD, adjacency F1 and directed F1, in the causRCA paper's convention.

    SHD counts: a missed true edge = 1, an invented edge = 1, an edge learned
    in the wrong direction = 1.
    """
    def skel(edges):
        return {(min(a, b), max(a, b)) for a, b in edges}

    ls, ts = skel(learned), skel(truth)
    sk_tp = len(ls & ts)
    sk_p = sk_tp / len(ls) if ls else 0.0
    sk_r = sk_tp / len(ts) if ts else 0.0
    sk_f1 = 2 * sk_p * sk_r / (sk_p + sk_r) if sk_p + sk_r else 0.0

    d_tp = len(learned & truth)
    d_p = d_tp / len(learned) if learned else 0.0
    d_r = d_tp / len(truth) if truth else 0.0
    d_f1 = 2 * d_p * d_r / (d_p + d_r) if d_p + d_r else 0.0

    missing = len(truth - learned)
    extra = len(learned - truth)
    reversed_ = len({(a, b) for a, b in learned & truth if (b, a) in truth})
    return {
        "adjacency_f1": round(sk_f1, 4),
        "directed_f1": round(d_f1, 4),
        "shd": missing + extra + reversed_,
        "missing": missing,
        "extra": extra,
        "reversed": reversed_,
        "n_learned": len(learned),
        "n_true": len(truth),
    }


def learn_pc_one(frame: pd.DataFrame, names: list) -> set:
    """The authors' PCModel.learn: CPDAG -> BINARY adjacency matrix.

    An undirected CPDAG edge i --- j becomes an edge in BOTH directions.
    Keeping only strictly-directed edges yields 0 edges and is WRONG -- this
    is verified in causrca/src/causrca/cd_models/cd_models.py, PCModel.learn.
    """
    from causallearn.search.ConstraintBased.PC import pc

    data = frame[names].copy()
    # pandas 3 removed fillna(method=...); use ffill() then fillna(0).
    data = data.ffill().fillna(0)
    arr = np.absolute(data.to_numpy().astype(float))
    if arr.shape[0] < 3:
        return set()
    try:
        g = pc(arr, alpha=ALPHA, indep_test=INDEP_TEST, stable=True,
               show_progress=False, node_names=list(names)).G.graph
    except Exception:
        return set()
    edges: set = set()
    n = len(names)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # authors' rule: any edge (directed, undirected, or bidirected)
            if (g[i, j] == 1 and g[j, i] == -1) or \
               (g[i, j] == -1 and g[j, i] == 1) or \
               (g[i, j] == -1 and g[j, i] == -1) or \
               (g[i, j] == 1 and g[j, i] == 1):
                edges.add((names[i], names[j]))
    return edges


def majority_vote(frames: list, names: list) -> set:
    """The authors' voting rule.

    For each candidate (cause, effect) pair, collect the adjacency-matrix
    entries from every dataset in which BOTH nodes are present, then keep the
    pair if the proportion of votes is at least the threshold.
    """
    votes: dict = collections.defaultdict(list)
    for frame in frames:
        cols = [c for c in names if c in frame.columns]
        if len(cols) < 2:
            continue
        edges = learn_pc_one(frame, cols)
        present = set(cols)
        for cause in present:
            for effect in present:
                if cause == effect:
                    continue
                votes[(cause, effect)].append(1.0 if (cause, effect) in edges else 0.0)
    kept = set()
    for pair, vals in votes.items():
        if sum(vals) / len(vals) >= VOTE_THRESHOLD:
            kept.add(pair)
    return kept


def score_real_op(node_filter: list) -> list:
    """The authors' real_op ranking: node_count * variability_rate, top N.

    variability_rate = total value changes / total records, computed on the
    raw long-format CSV (not the discretised frame). Verified in
    causrca/data/select_datasets.py, DatasetSelector.__score_real_op_datasets.
    """
    scored = []
    for path in load.list_real_op():
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "node" not in df.columns or "value" not in df.columns:
            continue
        available = set(df["node"].unique())
        matching = [n for n in node_filter if n in available]
        if not matching:
            continue
        total_changes = 0
        total_records = 0
        for node in matching:
            sub = df[df["node"] == node]
            if len(sub) > 1:
                if "time_s" in sub.columns:
                    sub = sub.sort_values("time_s")
                vals = sub["value"].dropna()
                if len(vals) > 1:
                    changes = (vals != vals.shift()).sum() - 1
                    total_changes += max(changes, 0)
                    total_records += len(vals)
        rate = total_changes / max(total_records, 1) if total_records else 0.0
        score = len(matching) * rate
        if score > 0:
            scored.append((path, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in scored[:N_REAL_OP_TOP]]


def main() -> int:
    t_all = time.time()
    result: dict = {
        "protocol": {
            "learner": "causal-learn PC",
            "alpha": ALPHA,
            "indep_test": INDEP_TEST,
            "stable": True,
            "vote_threshold": VOTE_THRESHOLD,
            "grid_ms": 500,
            "source": "https://github.com/causalgraph/causRCA eval/cd/cd_eval.py "
                      "MODEL_CONFIGS['pc_default']",
        },
        "subsystems": {},
    }

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} expert edges ===", flush=True)

        # Load all three frame sets first, then compute metrics.
        real_op = load.load_subsystem_real_op(sub)
        op_frames = list(real_op.values())

        try:
            dt = load.load_subsystem_fault_runs(sub)
            dt_frames = list(dt.values())
        except Exception as exc:
            dt_frames = []
            print(f"  (ii)  dig_twin load failed: {exc}", flush=True)

        top_paths = score_real_op(names)
        top_frames = [real_op[p.stem] for p in top_paths if p.stem in real_op]

        # --- Pooling diagnostics: row counts and non-constant columns per source
        op_nonconst = sum(1 for c in names if op_frames and c in op_frames[0].columns
                          and op_frames[0][c].nunique() > 1) if op_frames else 0
        dt_nonconst = sum(1 for c in names if dt_frames and c in dt_frames[0].columns
                          and dt_frames[0][c].nunique() > 1) if dt_frames else 0
        top_nonconst = sum(1 for c in names if top_frames and c in top_frames[0].columns
                           and top_frames[0][c].nunique() > 1) if top_frames else 0
        print(f"    [pooling diag] real_op rows={len(op_frames)} nonconst_cols={op_nonconst}/"
              f"{len(names)} | dig_twin rows={len(dt_frames)} nonconst_cols={dt_nonconst}/"
              f"{len(names)} | top_real_op rows={len(top_frames)} nonconst_cols={top_nonconst}/"
              f"{len(names)}", flush=True)

        t0 = time.time()
        l1 = majority_vote(op_frames, names)
        m1 = graph_metrics(l1, truth)
        m1["seconds"] = round(time.time() - t0, 1)
        m1["n_recordings"] = len(op_frames)
        print(f"  (i)   real_op only     : adjF1={m1['adjacency_f1']:.4f} dirF1={m1['directed_f1']:.4f} "
              f"shd={m1['shd']} learned={m1['n_learned']} ({m1['seconds']}s)", flush=True)

        t0 = time.time()
        l2 = majority_vote(dt_frames, names)
        m2 = graph_metrics(l2, truth)
        m2["seconds"] = round(time.time() - t0, 1)
        m2["n_recordings"] = len(dt_frames)
        print(f"  (ii)  dig_twin only    : adjF1={m2['adjacency_f1']:.4f} dirF1={m2['directed_f1']:.4f} "
              f"shd={m2['shd']} learned={m2['n_learned']} ({m2['seconds']}s)", flush=True)

        t0 = time.time()
        l3 = majority_vote(dt_frames + top_frames, names)
        m3 = graph_metrics(l3, truth)
        m3["seconds"] = round(time.time() - t0, 1)
        m3["n_recordings"] = len(dt_frames) + len(top_frames)
        print(f"  (iii) published protocol: adjF1={m3['adjacency_f1']:.4f} dirF1={m3['directed_f1']:.4f} "
              f"shd={m3['shd']} learned={m3['n_learned']} ({m3['seconds']}s)", flush=True)

        result["subsystems"][sub] = {
            "nodes": names,
            "expert_edges": sorted([list(e) for e in truth]),
            "regime_i_observational_only": {
                "label": "real_op only (CONTRACT-compliant headline)",
                "metrics": m1,
                "edges": sorted([list(e) for e in l1]),
            },
            "regime_ii_fault_injected_only": {
                "label": "dig_twin only (fault injection may invert direction)",
                "metrics": m2,
                "edges": sorted([list(e) for e in l2]),
            },
            "regime_iii_published_protocol": {
                "label": "dig_twin + top-10 real_op POOLED - reproduces the causRCA "
                         "paper protocol; NOT contract-compliant as a headline claim",
                "metrics": m3,
                "edges": sorted([list(e) for e in l3]),
            },
        }

    result["total_seconds"] = round(time.time() - t_all, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nWROTE {OUT}  ({result['total_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
