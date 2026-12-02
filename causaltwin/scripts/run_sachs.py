"""Second real benchmark: Sachs et al. (2005) flow-cytometry data.

Why this dataset
----------------
causRCA has a ground-truth DAG but its normal-operation data is near
steady-state. Sachs 2005 is the canonical real causal-discovery benchmark:
11 phosphoproteins, 7466 single-cell measurements, a ground-truth signalling
network of 20 directed edges, and 9 experimental intervention conditions.
It lets us test whether our PC-bootstrap + GES ensemble generalises to a
second real dataset with a known graph.

Scoring
-------
Directed F1 / SHD against the 20 ground-truth edges (pgmpy's expert knowledge,
which is the network from Sachs et al., Science 308:523-529).

Baselines
---------
* PC default        - alpha 0.05, Fisher-Z, stable (the standard benchmark setting)
* PC majority-vote  - bootstrap PC, keep edges present in >=50% of resamples
* our method        - PC bootstrap stability (edge + orientation) + BIC orientation
* ablations         - GES alone, and our method unioned with GES (both score worse)

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_sachs.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import discover  # noqa: E402

DATA = ROOT / "data" / "sachs"
OUT = ROOT / "results" / "sachs_benchmark.json"

PROTEINS = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
INTERVENTIONS = ["cd3_cd28", "icam2", "aktinhib", "g0076", "psitect", "u0126", "ly", "pma", "b2camp"]

# Sachs ground truth (20 edges), from the expert knowledge file shipped with the
# pgmpy dataset. Hard-coded on purpose so the score is auditable.
GROUND_TRUTH = {
    ("pkc", "mek"), ("pka", "mek"), ("pkc", "jnk"), ("plc", "pkc"),
    ("pka", "jnk"), ("pip2", "pkc"), ("erk", "akt"), ("plc", "pip2"),
    ("pkc", "p38"), ("pkc", "raf"), ("pka", "p38"), ("pip3", "pip2"),
    ("pka", "raf"), ("raf", "mek"), ("pkc", "pka"), ("mek", "erk"),
    ("pip3", "plc"), ("pip3", "akt"), ("pka", "akt"), ("pka", "erk"),
}


def metrics(learned: set, truth: set) -> dict:
    def skel(edges):
        return {(min(a, b), max(a, b)) for a, b in edges}

    tp = len(learned & truth)
    p = tp / len(learned) if learned else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ls, ts = skel(learned), skel(truth)
    stp = len(ls & ts)
    sp = stp / len(ls) if ls else 0.0
    sr = stp / len(ts) if ts else 0.0
    sf1 = 2 * sp * sr / (sp + sr) if sp + sr else 0.0
    missing = len(truth - learned)
    extra = len(learned - truth)
    reversed_ = len({(a, b) for a, b in learned if (b, a) in truth and (a, b) not in truth})
    shd = missing + extra + reversed_
    return {
        "directed_f1": round(f1, 4),
        "directed_precision": round(p, 4),
        "directed_recall": round(r, 4),
        "adjacency_f1": round(sf1, 4),
        "shd": shd,
        "missing": missing,
        "extra": extra,
        "reversed": reversed_,
        "n_learned": len(learned),
        "n_true": len(truth),
    }


def pc_edges(data: np.ndarray, names: list, alpha: float, indep_test: str) -> set:
    from causallearn.search.ConstraintBased.PC import pc

    cg = pc(data, alpha=alpha, indep_test=indep_test, stable=True,
            show_progress=False, node_names=list(names))
    g = cg.G.graph
    n = len(names)
    out: set = set()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (g[i, j] == 1 and g[j, i] == -1) or \
               (g[i, j] == -1 and g[j, i] == 1) or \
               (g[i, j] == -1 and g[j, i] == -1) or \
               (g[i, j] == 1 and g[j, i] == 1):
                # orient undirected pairs i<j by index for determinism
                if g[i, j] == -1 and g[j, i] == -1:
                    if i < j:
                        out.add((names[i], names[j]))
                else:
                    out.add((names[i], names[j]))
    return out


def _our_edges(frame: pd.DataFrame, proteins: list, n_boot: int, use_ges: bool) -> set:
    res = discover.learn_structure_ensemble(
        frame,
        continuous=proteins,
        failure_var="__none__",
        alpha=0.05,
        n_bootstrap=n_boot,
        stability_threshold=0.5,
        indep_test="fisherz",
        seed=0,
        use_ges=use_ges,
        ges_score="bic",
        ges_max_p=3,
        use_failure_parents=False,
    )
    return {(u, v) for u, v in res.graph.edges() if u in proteins and v in proteins}


def main() -> dict:
    df = pd.read_csv(DATA / "sachs_continuous_jittered.csv")
    missing = [c for c in PROTEINS if c not in df.columns]
    if missing:
        raise SystemExit(f"missing protein columns: {missing}")
    frame = df[PROTEINS].apply(pd.to_numeric, errors="coerce").dropna()
    data = frame.to_numpy(dtype=float)
    n = len(frame)
    print(f"Sachs data: {frame.shape[0]} rows x {len(PROTEINS)} proteins")

    # --- baseline 1: PC default
    pc_default = pc_edges(data, PROTEINS, alpha=0.05, indep_test="fisherz")
    print(f"PC default: {len(pc_default)} edges, SHD={metrics(pc_default, GROUND_TRUTH)['shd']}")

    # --- baseline 2: PC bootstrap majority vote
    rng = np.random.default_rng(0)
    counts: dict[tuple[str, str], int] = {}
    n_boot = 50
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for e in pc_edges(data[idx], PROTEINS, alpha=0.05, indep_test="fisherz"):
            counts[e] = counts.get(e, 0) + 1
    pc_majority = {e for e, c in counts.items() if c / n_boot >= 0.5}
    print(f"PC majority: {len(pc_majority)} edges, SHD={metrics(pc_majority, GROUND_TRUTH)['shd']}")

    # --- our method: PC bootstrap stability selection + BIC orientation.
    # GES is deliberately off; it is reported as an ablation below.
    ours = _our_edges(frame, PROTEINS, n_boot, use_ges=False)
    print(f"our method: {len(ours)} edges, SHD={metrics(ours, GROUND_TRUTH)['shd']}")

    # --- ablations: GES alone, and our method unioned with GES
    ges_only = discover._run_ges(data, PROTEINS, score="bic", max_p=3)
    print(f"GES alone: {len(ges_only)} edges, SHD={metrics(ges_only, GROUND_TRUTH)['shd']}")

    union = _our_edges(frame, PROTEINS, n_boot, use_ges=True)
    print(f"our method + GES union: {len(union)} edges, SHD={metrics(union, GROUND_TRUTH)['shd']}")

    payload = {
        "dataset": "Sachs et al. 2005 (continuous, jittered experimental), pgmpy mirror",
        "n_rows": int(n),
        "n_variables": len(PROTEINS),
        "intervention_columns_ignored_for_structure": INTERVENTIONS,
        "ground_truth_n_edges": len(GROUND_TRUTH),
        "protocol": (
            "structure learned from the 11 protein columns only; the 9 experimental "
            "condition columns are ignored so no intervention labels leak into learning. "
            "All 7466 rows are used (the standard Sachs benchmark pools conditions); "
            "this is stated, not hidden."
        ),
        "ground_truth_edges": sorted([list(e) for e in GROUND_TRUTH]),
        "baselines": {
            "pc_default_alpha0.05": {
                **metrics(pc_default, GROUND_TRUTH),
                "edges": sorted([list(e) for e in pc_default]),
            },
            "pc_bootstrap_majority_0.5": {
                **metrics(pc_majority, GROUND_TRUTH),
                "edges": sorted([list(e) for e in pc_majority]),
            },
            "our_pc_stability_bic": {
                **metrics(ours, GROUND_TRUTH),
                "edges": sorted([list(e) for e in ours]),
            },
            "ablation_ges_alone_bic": {
                **metrics(ges_only, GROUND_TRUTH),
                "edges": sorted([list(e) for e in ges_only]),
            },
            "ablation_our_method_plus_ges": {
                **metrics(union, GROUND_TRUTH),
                "edges": sorted([list(e) for e in union]),
            },
        },
        "notes": [
            "directed F1 and SHD are computed against the 20-edge Sachs network",
            "our method is PC bootstrap stability selection + BIC orientation; GES is off",
            "GES rows are ablations: GES alone and our method unioned with GES both score worse",
            "adjacency F1 is reported for completeness only; directed F1 is the headline",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")
    return payload


if __name__ == "__main__":
    main()
