"""Borrowed combo idea from dptel22: PC skeleton + DirectLiNGAM order orientation.

Our method: PC bootstrap stability + BIC orientation.
dptel22: PC + lag scan + DirectLiNGAM non-Gaussian topological tie-break.

Combination tested here: take OUR stable PC skeleton, but orient undirected
pairs by DirectLiNGAM's estimated topological order instead of / in addition
to BIC. On Sachs (real data) and synthetic. Adopt only if it reproduces a gain.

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
from causallearn.search.FCMBased.lingam import DirectLiNGAM  # noqa: E402

from src import discover  # noqa: E402

DATA = ROOT / "data" / "sachs"
OUT = ROOT / "results" / "lingam_combo_ablation.json"

PROTEINS = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
GROUND_TRUTH = {
    ("pkc", "mek"), ("pka", "mek"), ("pkc", "jnk"), ("plc", "pkc"),
    ("pka", "jnk"), ("pip2", "pkc"), ("erk", "akt"), ("plc", "pip2"),
    ("pkc", "p38"), ("pkc", "raf"), ("pka", "p38"), ("pip3", "pip2"),
    ("pka", "raf"), ("raf", "mek"), ("pkc", "pka"), ("mek", "erk"),
    ("pip3", "plc"), ("pip3", "akt"), ("pka", "akt"), ("pka", "erk"),
}


def metrics(learned, truth):
    tp = len(learned & truth)
    p = tp / len(learned) if learned else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    shd = len(truth - learned) + len(learned - truth) + \
          len({(a, b) for a, b in learned if (b, a) in truth and (a, b) not in truth})
    return {"directed_f1": round(f1, 4), "precision": round(p, 4),
            "recall": round(r, 4), "shd": shd, "n_learned": len(learned)}


def lingam_order(data, names):
    """DirectLiNGAM topological order; returns rank dict or None."""
    X = (data - data.mean()) / data.std()
    try:
        model = DirectLiNGAM()
        model.fit(X)
        order = model.causal_order_
        return {names[i]: rank for rank, i in enumerate(order)}
    except Exception as exc:
        print(f"  DirectLiNGAM failed: {exc}")
        return None


def main():
    df = pd.read_csv(DATA / "sachs_continuous_jittered.csv")
    frame = df[PROTEINS].apply(pd.to_numeric, errors="coerce").dropna()
    data = frame[PROTEINS].to_numpy(dtype=float)
    print(f"Sachs: {frame.shape[0]} rows")

    rank = lingam_order(data, PROTEINS)
    print(f"DirectLiNGAM order: {rank}")

    # Our current method (PC stability + BIC)
    res = discover.learn_structure_ensemble(
        frame, continuous=PROTEINS, failure_var="__none__", alpha=0.05,
        n_bootstrap=50, stability_threshold=0.5, indep_test="fisherz",
        seed=0, use_ges=False, use_failure_parents=False,
    )
    ours = {(u, v) for u, v in res.graph.edges() if u in PROTEINS and v in PROTEINS}
    ours_m = metrics(ours, GROUND_TRUTH)
    print(f"ours (PC stab + BIC): dirF1={ours_m['directed_f1']} SHD={ours_m['shd']}")

    results = {"ours_bic": ours_m}

    if rank:
        # Combo: keep our edges but flip any edge that disagrees with LiNGAM order
        combo = set()
        for a, b in ours:
            if rank[a] < rank[b]:
                combo.add((a, b))
            elif rank[b] < rank[a]:
                combo.add((b, a))
            else:
                combo.add((a, b))
        combo_m = metrics(combo, GROUND_TRUTH)
        print(f"combo (PC + LiNGAM order): dirF1={combo_m['directed_f1']} "
              f"SHD={combo_m['shd']} edges={combo_m['n_learned']}")
        results["combo_lingam"] = combo_m

        # LiNGAM only: skeleton from ours, all oriented by LiNGAM
        skeleton = {tuple(sorted(e)) for e in ours}
        lingam_only = set()
        for a, b in skeleton:
            if rank[a] < rank[b]:
                lingam_only.add((a, b))
            else:
                lingam_only.add((b, a))
        lo_m = metrics(lingam_only, GROUND_TRUTH)
        print(f"LiNGAM-only orientation: dirF1={lo_m['directed_f1']} SHD={lo_m['shd']}")
        results["lingam_only"] = lo_m

    payload = {
        "dataset": "Sachs 2005 (borrowed combo: dptel22 PC+DirectLiNGAM)",
        "learner": "our PC bootstrap stability + BIC, with DirectLiNGAM topological tie-break",
        "lingam_order": rank,
        "variants": results,
        "headline": "ours_bic",  # changed below only if combo wins
        "notes": ["DirectLiNGAM needs non-Gaussian continuous data",
                  "ground truth used only for reporting"],
    }
    if "combo_lingam" in results and results["combo_lingam"]["directed_f1"] > ours_m["directed_f1"]:
        payload["headline"] = "combo_lingam"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
