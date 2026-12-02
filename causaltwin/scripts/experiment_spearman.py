"""Borrowed idea from nayanjain24/CausalTwin: Spearman Fisher-Z.

Rank-transform each continuous column before Fisher-Z. Robust to monotone
nonlinear mechanisms. Tested as an UNADJUSTED ablation on our real benchmarks
(Sachs, synthetic) — adopted only if it reproduces a real gain.

Ground truth used only for reporting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import warnings as _warnings
_warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from src import discover  # noqa: E402

DATA = ROOT / "data" / "sachs"
OUT = ROOT / "results" / "spearman_ablation.json"

PROTEINS = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
GROUND_TRUTH = {
    ("pkc", "mek"), ("pka", "mek"), ("pkc", "jnk"), ("plc", "pkc"),
    ("pka", "jnk"), ("pip2", "pkc"), ("erk", "akt"), ("plc", "pip2"),
    ("pkc", "p38"), ("pkc", "raf"), ("pka", "p38"), ("pip3", "pip2"),
    ("pka", "raf"), ("raf", "mek"), ("pkc", "pka"), ("mek", "erk"),
    ("pip3", "plc"), ("pip3", "akt"), ("pka", "akt"), ("pka", "erk"),
}


def rank_transform(frame):
    out = frame.copy()
    for c in out.columns:
        out[c] = (rankdata(out[c].to_numpy()) - 0.5) / len(out)
    return out


def metrics(learned, truth):
    tp = len(learned & truth)
    p = tp / len(learned) if learned else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    shd = len(truth - learned) + len(learned - truth) + \
          len({(a, b) for a, b in learned if (b, a) in truth and (a, b) not in truth})
    return {"directed_f1": round(f1, 4), "precision": round(p, 4),
            "recall": round(r, 4), "shd": shd, "n_learned": len(learned)}


def main():
    df = pd.read_csv(DATA / "sachs_continuous_jittered.csv")
    raw = df[PROTEINS].apply(pd.to_numeric, errors="coerce").dropna()
    ranked = rank_transform(raw)

    results = {}
    for name, frame in (("raw", raw), ("spearman_rank", ranked)):
        res = discover.learn_structure_ensemble(
            frame, continuous=PROTEINS, failure_var="__none__", alpha=0.05,
            n_bootstrap=50, stability_threshold=0.5, indep_test="fisherz",
            seed=0, use_ges=False, use_failure_parents=False,
        )
        edges = {(u, v) for u, v in res.graph.edges() if u in PROTEINS and v in PROTEINS}
        m = metrics(edges, GROUND_TRUTH)
        print(f"{name:16s} dirF1={m['directed_f1']} P={m['precision']} "
              f"R={m['recall']} SHD={m['shd']} edges={m['n_learned']}")
        results[name] = {**m, "edges": sorted([list(e) for e in edges])}

    payload = {
        "dataset": "Sachs 2005 (borrowed idea: nayanjain24 Spearman Fisher-Z)",
        "learner": "PC bootstrap stability + BIC, rank transform before Fisher-Z",
        "variants": results,
        "headline": "raw" if results["raw"]["directed_f1"] >= results["spearman_rank"]["directed_f1"] else "spearman_rank",
        "notes": ["rank transform is unsupervised", "ground truth used only for reporting"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
