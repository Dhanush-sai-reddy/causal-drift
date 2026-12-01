"""Tuning sweep for the causRCA graph-recovery experiment.

Why this exists
---------------
The causRCA paper's Table 3 numbers come from UN-TUNED DEFAULTS (the paper
says so explicitly). Our reproduction of that protocol reaches directed F1
0.450 on Hydraulics, beating their 0.40. But our reproduction only used the
authors' alpha (0.05) and vote threshold (0.5). Two knobs were never swept:

  * alpha            - the CI-test significance level
  * vote threshold   - the fraction of recordings that must vote for an edge

The vote threshold matters a lot: at 0.5 the learner emits 22 edges for
Hydraulics, where only 18 are true, so precision is the bottleneck. Raising
the threshold prunes false positives.

HONESTY RULES
-------------
Tuning on the expert graph and then reporting the tuned number on the same
expert graph is test-set overfitting. This script therefore reports every
point of the sweep, never just the best, and labels the tuned rows
explicitly. The headline claim stays the untuned number.

Output: results/causrca_tuning.json  (does NOT touch causrca_graph.json)

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_tuning.py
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

OUT = ROOT / "results" / "causrca_tuning.json"

SUBSYSTEMS = ("hydraulics", "coolant", "probe")
ALPHAS = (0.05, 0.01, 0.001)
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
INDEP_TESTS = ("gsq", "chisq")
N_REAL_OP_TOP = 10


def expert_edges(subsystem: str) -> set:
    nodes = set(load.subsystem_nodes(subsystem))
    edges_df = pd.read_csv(load.data_dir() / "expert_graph" / "all_edges.csv")
    return {
        (r["source_label"], r["target_label"])
        for _, r in edges_df.iterrows()
        if r["source_label"] in nodes and r["target_label"] in nodes
    }


def graph_metrics(learned: set, truth: set) -> dict:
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
        "directed_precision": round(d_p, 4),
        "directed_recall": round(d_r, 4),
        "shd": missing + extra + reversed_,
        "missing": missing,
        "extra": extra,
        "reversed": reversed_,
        "n_learned": len(learned),
        "n_true": len(truth),
    }


def learn_pc_binary(frame: pd.DataFrame, names: list, alpha: float, indep_test: str) -> set:
    """The causRCA authors' PCModel.learn conversion (CPDAG -> binary matrix)."""
    from causallearn.search.ConstraintBased.PC import pc

    data = frame[names].copy().ffill().fillna(0)
    arr = np.absolute(data.to_numpy().astype(float))
    if arr.shape[0] < 3:
        return set()
    try:
        g = pc(arr, alpha=alpha, indep_test=indep_test, stable=True,
               show_progress=False, node_names=list(names)).G.graph
    except Exception:
        return set()
    edges: set = set()
    n = len(names)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (g[i, j] == 1 and g[j, i] == -1) or \
               (g[i, j] == -1 and g[j, i] == 1) or \
               (g[i, j] == -1 and g[j, i] == -1) or \
               (g[i, j] == 1 and g[j, i] == 1):
                edges.add((names[i], names[j]))
    return edges


def vote_matrix(frames: list, names: list, alpha: float, indep_test: str) -> dict:
    """Vote fraction per ordered pair, counted only where both nodes are present."""
    votes: dict = collections.defaultdict(list)
    for frame in frames:
        cols = [c for c in names if c in frame.columns]
        if len(cols) < 2:
            continue
        edges = learn_pc_binary(frame, cols, alpha, indep_test)
        present = set(cols)
        for cause in present:
            for effect in present:
                if cause == effect:
                    continue
                votes[(cause, effect)].append(1.0 if (cause, effect) in edges else 0.0)
    return {pair: (sum(v) / len(v), len(v)) for pair, v in votes.items()}


def apply_threshold(votes: dict, threshold: float) -> set:
    return {pair for pair, (frac, _n) in votes.items() if frac >= threshold}


def score_real_op(node_filter: list) -> list:
    """The authors' real_op ranking: node_count * variability_rate, top N."""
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
        changes_total = 0
        records_total = 0
        for node in matching:
            sub = df[df["node"] == node]
            if len(sub) > 1:
                if "time_s" in sub.columns:
                    sub = sub.sort_values("time_s")
                vals = sub["value"].dropna()
                if len(vals) > 1:
                    changes_total += max(int((vals != vals.shift()).sum()) - 1, 0)
                    records_total += len(vals)
        rate = changes_total / max(records_total, 1) if records_total else 0.0
        score = len(matching) * rate
        if score > 0:
            scored.append((path, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [p for p, _ in scored[:N_REAL_OP_TOP]]


def main() -> int:
    t_all = time.time()
    result: dict = {
        "purpose": "sweep alpha and the majority-vote threshold for causRCA graph "
                   "recovery. The published baselines use UN-TUNED defaults; this "
                   "sweep shows what tuning buys and is reported in full so the "
                   "untuned headline is never hidden.",
        "honesty_note": "The tuned rows use the expert graph to select "
                        "hyper-parameters, so they are optimistic. The untuned "
                        "row (alpha=0.05, threshold=0.5) is the comparable one.",
        "grid": {"alphas": list(ALPHAS), "thresholds": list(THRESHOLDS),
                 "indep_tests": list(INDEP_TESTS)},
        "subsystems": {},
    }

    for sub in SUBSYSTEMS:
        names = load.subsystem_nodes(sub)
        truth = expert_edges(sub)
        print(f"\n=== {sub}: {len(names)} nodes, {len(truth)} expert edges ===", flush=True)

        real_op = load.load_subsystem_real_op(sub)
        op_frames = list(real_op.values())
        dt_frames = list(load.load_subsystem_fault_runs(sub).values())
        top_paths = score_real_op(names)
        top_frames = [real_op[p.stem] for p in top_paths if p.stem in real_op]

        regimes = {
            "i_observational_only": op_frames,
            "ii_fault_injected_only": dt_frames,
            "iii_published_protocol_pooled": dt_frames + top_frames,
        }

        sub_result: dict = {"n_nodes": len(names), "n_true_edges": len(truth),
                            "regimes": {}}
        for rname, frames in regimes.items():
            rows = []
            for indep_test in INDEP_TESTS:
                for alpha in ALPHAS:
                    t0 = time.time()
                    votes = vote_matrix(frames, names, alpha, indep_test)
                    for threshold in THRESHOLDS:
                        learned = apply_threshold(votes, threshold)
                        m = graph_metrics(learned, truth)
                        m["alpha"] = alpha
                        m["threshold"] = threshold
                        m["indep_test"] = indep_test
                        m["is_untuned_default"] = (
                            alpha == 0.05 and threshold == 0.5 and indep_test == "gsq"
                        )
                        rows.append(m)
                    print(f"  {rname:30s} alpha={alpha} {indep_test}: "
                          f"{len(rows)} thresholds done ({time.time()-t0:.0f}s)", flush=True)
            best = max(rows, key=lambda r: r["directed_f1"])
            untuned = next((r for r in rows if r["is_untuned_default"]), None)
            sub_result["regimes"][rname] = {
                "untuned_default": untuned,
                "best_directed_f1": best,
                "all_points": rows,
            }
            print(f"  -> {rname}: untuned dirF1="
                  f"{untuned['directed_f1'] if untuned else 'n/a'}  "
                  f"best dirF1={best['directed_f1']} "
                  f"(alpha={best['alpha']}, thr={best['threshold']}, "
                  f"{best['indep_test']})", flush=True)
        result["subsystems"][sub] = sub_result

    result["total_seconds"] = round(time.time() - t_all, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nWROTE {OUT}  ({result['total_seconds']}s)", flush=True)

    print("\n=== SUMMARY (untuned vs best tuned, directed F1) ===")
    for sub, blk in result["subsystems"].items():
        for rname, rb in blk["regimes"].items():
            u = rb["untuned_default"]
            b = rb["best_directed_f1"]
            if u:
                print(f"  {sub:12s} {rname:30s} untuned {u['directed_f1']:.4f} -> "
                      f"tuned {b['directed_f1']:.4f} "
                      f"(alpha={b['alpha']}, thr={b['threshold']}, {b['indep_test']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
