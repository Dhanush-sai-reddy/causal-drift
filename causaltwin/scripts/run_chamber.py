"""Learn the Causal Chambers wind-tunnel DAG and score it against the
authors' ground-truth graph.

Writes causaltwin/results/chamber_graph.json.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    GROUND_TRUTH_EDGES, MEASURED, MANIPULABLE, learn_graph, load_experiments,
    verify_ground_truth_shape,
)
import networkx as nx  # noqa: E402

from src.eval import graph_metrics  # noqa: E402

RESULTS = ROOT / "results"


def main() -> int:
    print("loading experiments ...")
    experiments = load_experiments()
    print(f"  {len(experiments)} experiments, "
          f"{sum(e.n_low + e.n_high for e in experiments)} rows total")
    targets = sorted({e.target for e in experiments})
    print(f"  {len(targets)} manipulated variables: {targets}")

    shape = verify_ground_truth_shape()
    print("\nground-truth shape check:")
    for key, value in shape.items():
        print(f"  {key}: {value}")
    if not (shape["sources_are_manipulable"] and shape["sinks_are_measured"]):
        print("  !! ground truth is NOT source-sink shaped; the effect test "
              "would identify ancestors, not direct edges.")

    print("\nrunning randomised effect tests ...")
    result = learn_graph(experiments, alpha=0.05, min_agree=1)
    learned = [tuple(e) for e in result["edges"]]
    truth = list(GROUND_TRUTH_EDGES)
    print(f"  {result['n_tests']} tests, {len(learned)} edges learned, "
          f"{len(truth)} true edges")

    truth_graph = nx.DiGraph()
    truth_graph.add_edges_from(truth)
    learned_graph = nx.DiGraph()
    learned_graph.add_edges_from(learned)
    metrics = graph_metrics(truth_graph, learned_graph)
    d = metrics["shd"]

    print("\nmetrics vs the authors' ground truth:")
    print(f"  directed F1   : {metrics['directed_f1']:.4f}")
    print(f"  adjacency F1  : {metrics['adjacency_f1']:.4f}")
    print(f"  SHD           : {d}")
    print(f"  precision     : {metrics['directed_precision']:.4f}")
    print(f"  recall        : {metrics['directed_recall']:.4f}")

    # Per-cause breakdown: which true edges were missed and why.
    truth_set = set(truth)
    learned_set = set(learned)
    per_cause: dict[str, dict] = {}
    for cause in sorted({a for a, _ in truth}):
        t = {e for e in truth_set if e[0] == cause}
        l = {e for e in learned_set if e[0] == cause}
        per_cause[cause] = {
            "n_true": len(t),
            "n_learned": len(l),
            "n_correct": len(t & l),
            "missed": sorted(f"{a}->{b}" for a, b in t - l),
            "spurious": sorted(f"{a}->{b}" for a, b in l - t),
        }

    payload = {
        "dataset": {
            "name": "Causal Chambers - wind tunnel, standard configuration",
            "archive": "wt_validate_v1",
            "paper": "Gamella, Peters, Buhlmann. Causal chambers as a real-world "
                     "physical testbed for AI methodology. Nature Machine "
                     "Intelligence, 2025. doi:10.1038/s42256-024-00964-x",
            "paper_arxiv": "2404.11341",
            "license": "Dataset CC BY 4.0; ground-truth graph from the authors' "
                       "causal-chamber-package (MIT)",
            "md5": "bde214eb50abc801307bf7d4aadcafc9",
            "n_experiments": len(experiments),
            "n_rows": int(sum(e.n_low + e.n_high for e in experiments)),
            "n_manipulable": len(MANIPULABLE),
            "n_measured": len(MEASURED),
            "design": "randomised binary intervention per experiment; the "
                      "manipulable variable named in the file name is set at "
                      "random to one of two values, all other manipulable "
                      "variables are held constant, all 32 sensors recorded",
        },
        "method": {
            "name": "randomised-intervention effect test with BH-FDR",
            "statistic": "Welch two-sample t on the two randomisation arms",
            "multiple_testing": "Benjamini-Hochberg FDR over all tests",
            "alpha": 0.05,
            "why_not_pc": "inside one experiment only the manipulated variable "
                          "varies, so a CI test over the pooled data has no "
                          "signal; the randomised contrast is an unconfounded "
                          "causal effect by construction",
        },
        "ground_truth_shape": shape,
        "metrics": {
            "directed_f1": round(metrics["directed_f1"], 4),
            "adjacency_f1": round(metrics["adjacency_f1"], 4),
            "adjacency_precision": round(metrics["adjacency_precision"], 4),
            "adjacency_recall": round(metrics["adjacency_recall"], 4),
            "orientation_accuracy": round(metrics["orientation_accuracy"], 4),
            "directed_precision": round(metrics["directed_precision"], 4),
            "directed_recall": round(metrics["directed_recall"], 4),
            "shd": int(d),
            "n_true_edges": len(truth),
            "n_learned_edges": len(learned),
            "n_correct": len(truth_set & learned_set),
        },
        "true_edges": [list(e) for e in truth],
        "learned_edges": [list(e) for e in learned],
        "confidence": result["confidence"],
        "per_cause": per_cause,
        "experiments": [
            {"name": e.name, "target": e.target, "x_low": e.x_low,
             "x_high": e.x_high, "n_low": e.n_low, "n_high": e.n_high}
            for e in experiments
        ],
        "tests": result["tests"],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "chamber_graph.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
