"""Discover the Causal Chambers wind-tunnel DAG and score it against the
authors' ground-truth graph.

Writes causaltwin/results/chamber_graph.json.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chamber import (  # noqa: E402
    AUTHORS_THRESHOLD, GROUND_TRUTH_EDGES, MEASURED, MANIPULABLE, learn_graph,
    load_experiments, verify_ground_truth_shape,
)
from src.eval import graph_metrics  # noqa: E402

RESULTS = ROOT / "results"


def score(truth: list[tuple[str, str]], learned: list[tuple[str, str]]) -> dict:
    """Score a learned edge list against the truth, with precision/recall."""
    t_graph = nx.DiGraph()
    t_graph.add_edges_from(truth)
    l_graph = nx.DiGraph()
    l_graph.add_edges_from(learned)
    metrics = graph_metrics(t_graph, l_graph)
    tp = len(set(truth) & set(learned))
    fp = len(set(learned) - set(truth))
    fn = len(set(truth) - set(learned))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "directed_f1": round(metrics["directed_f1"], 4),
        "adjacency_f1": round(metrics["adjacency_f1"], 4),
        "orientation_accuracy": round(metrics["orientation_accuracy"], 4),
        "shd": int(metrics["shd"]),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "n_true": len(truth),
        "n_learned": len(learned),
        "tp": tp, "fp": fp, "fn": fn,
    }


def main() -> int:
    print("loading experiments ...")
    experiments = load_experiments()
    n_rows = sum(e.n_low + e.n_high for e in experiments)
    print(f"  {len(experiments)} experiments, {n_rows} rows total")
    print(f"  {len({e.target for e in experiments})} manipulated variables, "
          f"{len(MEASURED)} sensors")

    shape = verify_ground_truth_shape()
    print("\nground-truth shape check:")
    for key, value in shape.items():
        print(f"  {key}: {value}")
    if not (shape["sources_are_manipulable"] and shape["sinks_are_measured"]):
        print("  !! ground truth is NOT source-sink shaped; the effect test "
              "would identify ancestors, not direct edges.")

    print("\nrunning randomised-intervention effect tests ...")
    result = learn_graph(experiments, threshold=AUTHORS_THRESHOLD)
    learned = [tuple(e) for e in result["edges"]]
    truth = list(GROUND_TRUTH_EDGES)
    print(f"  {result['n_pairs']} candidate pairs tested, {len(learned)} edges "
          f"accepted at p <= {AUTHORS_THRESHOLD:g} "
          f"(the authors' own validation threshold)")

    head = score(truth, learned)
    print("\nmetrics vs the authors' ground truth:")
    print(f"  directed F1   : {head['directed_f1']:.4f}")
    print(f"  adjacency F1  : {head['adjacency_f1']:.4f}")
    print(f"  SHD           : {head['shd']}")
    print(f"  precision     : {head['precision']:.4f}  "
          f"(tp={head['tp']} fp={head['fp']})")
    print(f"  recall        : {head['recall']:.4f}  (fn={head['fn']})")

    # The full operating-point curve, so the threshold choice is visible.
    curve = []
    for pthr in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10):
        edges = [tuple(k.split("->")) for k, v in result["evidence"].items()
                 if v["best_p"] <= pthr]
        row = {"p_threshold": pthr}
        row.update(score(truth, edges))
        curve.append(row)
    print("\noperating-point curve:")
    for row in curve:
        print(f"  p<={row['p_threshold']:8.0e}  learned={row['n_learned']:3d} "
              f"tp={row['tp']:3d} fp={row['fp']:3d} prec={row['precision']:.4f} "
              f"rec={row['recall']:.4f} F1={row['f1']:.4f}")

    truth_set, learned_set = set(truth), set(learned)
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
            "n_rows": n_rows,
            "n_manipulable": len(MANIPULABLE),
            "n_measured": len(MEASURED),
            "design": "randomised binary intervention per experiment; the "
                      "manipulable variable named in the file name is set at "
                      "random to one of two values, all other manipulable "
                      "variables are held constant, all 32 sensors recorded",
        },
        "method": {
            "name": "randomised-intervention effect test, two-sample KS",
            "statistic": "scipy.stats.ks_2samp on the two randomisation arms "
                         "- the same statistic the Causal Chambers authors use "
                         "to validate their own ground truth",
            "pair_rule": "for each (manipulated variable, sensor) pair, the "
                         "smallest p-value across every experiment that "
                         "randomises that variable",
            "threshold": AUTHORS_THRESHOLD,
            "threshold_source": "the authors' own validation threshold in "
                                "causal_validation.ipynb, adopted verbatim; no "
                                "tuning against the ground truth on our side",
            "what_is_new": "the authors test each KNOWN edge; we test all 231 "
                           "candidate pairs and read the structure off the "
                           "result, then score it",
        },
        "ground_truth_shape": shape,
        "metrics": head,
        "operating_point_curve": curve,
        "true_edges": [list(e) for e in truth],
        "learned_edges": [list(e) for e in learned],
        "confidence": result["confidence"],
        "per_cause": per_cause,
        "experiments": [
            {"name": e.name, "target": e.target, "x_low": e.x_low,
             "x_high": e.x_high, "n_low": e.n_low, "n_high": e.n_high}
            for e in experiments
        ],
        "evidence": result["evidence"],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "chamber_graph.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
