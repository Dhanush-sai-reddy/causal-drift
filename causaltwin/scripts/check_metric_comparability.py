"""Which of our metrics is actually comparable to the causRCA paper's F1?

The authors evaluate with castle's MetricsDAG over a BINARY adjacency matrix
built by their PCModel.learn, where an undirected CPDAG edge becomes 1 in BOTH
directions. This script computes castle's metric on OUR learned matrix and
checks which of our two numbers (directed_f1 or adjacency_f1) matches it.

The right answer is the one we must quote when comparing to the paper.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/check_metric_comparability.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        print(f"MISSING {path}")
        return {}
    with open(path) as fh:
        return json.load(fh)


def main() -> int:
    from castle.metrics import MetricsDAG

    regimes = load("causrca_regimes.json")
    published = load("published_baselines.json")
    if not regimes:
        return 1

    print("Checking which of our metrics matches castle's MetricsDAG")
    print("(the metric the causRCA paper actually reports)\n")
    print(f"{'subsystem':12s} {'regime':10s} {'our dirF1':>10s} {'our adjF1':>10s} "
          f"{'castle F1':>10s} {'castle P':>9s} {'castle R':>9s} {'nnz':>5s}")
    print("-" * 82)

    rows = []
    for sub, block in regimes["subsystems"].items():
        nodes = block["nodes"]
        truth = {(u, v) for u, v in block["expert_edges"]}
        index = {n: i for i, n in enumerate(sorted(nodes))}
        order = sorted(nodes)

        true_mat = np.zeros((len(order), len(order)), dtype=int)
        for u, v in truth:
            true_mat[index[u], index[v]] = 1

        for rkey, rlabel in (
            ("regime_i_observational_only", "obs-only"),
            ("regime_ii_fault_injected_only", "dig-twin"),
            ("regime_iii_published_protocol", "pooled"),
        ):
            learned = {(u, v) for u, v in block[rkey]["edges"]}
            if not learned:
                continue
            est_mat = np.zeros((len(order), len(order)), dtype=int)
            for u, v in learned:
                est_mat[index[u], index[v]] = 1

            m = MetricsDAG(est_mat, true_mat).metrics
            castle_f1 = float(m.get("F1"))
            our = block[rkey]["metrics"]
            rows.append({
                "subsystem": sub, "regime": rlabel,
                "our_directed_f1": our["directed_f1"],
                "our_adjacency_f1": our["adjacency_f1"],
                "castle_f1": castle_f1,
                "castle_precision": float(m.get("precision")),
                "castle_recall": float(m.get("recall")),
                "castle_shd": m.get("shd"),
                "nnz": int(est_mat.sum()),
            })
            print(f"{sub:12s} {rlabel:10s} {our['directed_f1']:10.4f} "
                  f"{our['adjacency_f1']:10.4f} {castle_f1:10.4f} "
                  f"{float(m.get('precision')):9.4f} {float(m.get('recall')):9.4f} "
                  f"{int(est_mat.sum()):5d}")

    print()
    worst_dir = max(abs(r["our_directed_f1"] - r["castle_f1"]) for r in rows)
    worst_adj = max(abs(r["our_adjacency_f1"] - r["castle_f1"]) for r in rows)
    print(f"max |our directed_f1 - castle F1| = {worst_dir:.6f}")
    print(f"max |our adjacency_f1 - castle F1| = {worst_adj:.6f}")
    if worst_dir < 1e-6:
        print("\nVERDICT: our DIRECTED F1 is the metric comparable to the paper's F1.")
        print("          Do NOT compare our adjacency_f1 with the published number -")
        print("          that inflates our result, because the paper's binary matrix")
        print("          counts an undirected edge in both directions while a")
        print("          skeleton F1 counts it once.")
    else:
        print("\nVERDICT: neither metric matches exactly - investigate before quoting.")

    # Compare with the published rows using the verified authors' CSV.
    print("\nSide-by-side with the authors' OWN published rows "
          "(results/published_baselines.json):")
    if published:
        best = published.get("best_per_subsystem", {})
        for r in rows:
            if r["regime"] != "dig-twin":
                continue
            p = best.get(r["subsystem"], {})
            print(f"  {r['subsystem']:12s} ours dirF1={r['our_directed_f1']:.4f} "
                  f"(castle {r['castle_f1']:.4f})  vs  published {p.get('model')} "
                  f"F1={p.get('F1')}  -> "
                  f"{'WE BEAT IT' if r['castle_f1'] > (p.get('F1') or 0) else 'below'}")

    out = RESULTS / "metric_comparability.json"
    with open(out, "w") as fh:
        json.dump({
            "question": "which of our metrics is comparable to the causRCA paper's F1",
            "answer": "directed_f1 (castle MetricsDAG on our binary matrix)",
            "max_abs_diff_directed": round(worst_dir, 8),
            "max_abs_diff_adjacency": round(worst_adj, 8),
            "rows": rows,
        }, fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
