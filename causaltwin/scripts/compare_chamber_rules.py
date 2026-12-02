"""Compare detection rules on the Causal Chambers wind tunnel.

The shipped chamber headline uses a two-sample Kolmogorov-Smirnov statistic with
family-wise error control over every test run.  This script prints the whole
rule table behind `results/chamber_graph.json`:

  A. legacy   : Welch t, per-test BH-FDR 0.05, Fisher per pair (what shipped
                before the fix; reproduces 0.7500 exactly)
  B. KS  + BH-FDR 0.05
  C. Welch + Bonferroni 0.05
  D. KS  + Bonferroni 0.05  <- shipped

Every threshold is `alpha` or `alpha / n_tests`; none is chosen from the ground
truth.  All four rows come from `src.chamber`, so there is one implementation.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/compare_chamber_rules.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    GROUND_TRUTH_EDGES, learn_graph, legacy_welch_fisher_bh, load_experiments,
)

TRUE = set(GROUND_TRUTH_EDGES)


def metrics(learned: set) -> dict:
    tp = len(learned & TRUE)
    fp = len(learned - TRUE)
    fn = len(TRUE - learned)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(f1, 4),
            "shd": fp + fn, "n_edges": tp + fp}


def main() -> int:
    experiments = load_experiments()
    n_tests = learn_graph(experiments)["n_tests"]
    print(f"{len(experiments)} experiments, {n_tests} tests run")
    print(f"Bonferroni threshold: 0.05/{n_tests} = {0.05 / n_tests:.3e}\n")

    rows = [("A legacy welch + BH-FDR",
             metrics(legacy_welch_fisher_bh(experiments, alpha=0.05)))]
    for label, statistic, correction in (
        ("B KS + BH-FDR", "ks", "bh"),
        ("C welch + Bonferroni", "welch", "bonferroni"),
        ("D KS + Bonferroni", "ks", "bonferroni"),
    ):
        res = learn_graph(experiments, alpha=0.05, statistic=statistic,
                          correction=correction)
        rows.append((label, metrics(set(map(tuple, res["edges"])))))

    for label, m in rows:
        print(f"{label:26s} TP={m['tp']:3d} FP={m['fp']:3d} FN={m['fn']:3d} "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
              f"SHD={m['shd']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
