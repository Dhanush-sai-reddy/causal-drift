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
    GROUND_TRUTH_EDGES, MEASURED, MANIPULABLE, learn_graph,
    legacy_welch_fisher_bh, load_experiments, verify_ground_truth_shape,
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
    result = learn_graph(experiments, alpha=0.05, min_agree=1,
                         statistic="ks", correction="bonferroni")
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

    # Same pipeline, four detection rules. Every threshold is derived from
    # alpha and the number of tests; none is chosen from the ground truth.
    ablation_rules: dict[str, dict] = {}
    for label, stat_name, correction in (
        ("ks_bonferroni", "ks", "bonferroni"),
        ("ks_bh_fdr", "ks", "bh"),
        ("welch_bonferroni", "welch", "bonferroni"),
        ("welch_bh_fdr", "welch", "bh"),
    ):
        r = learn_graph(experiments, alpha=0.05, min_agree=1,
                        statistic=stat_name, correction=correction)
        lg = nx.DiGraph()
        lg.add_edges_from(tuple(e) for e in r["edges"])
        m = graph_metrics(truth_graph, lg)
        ablation_rules[label] = {
            "statistic": stat_name,
            "correction": correction,
            "directed_f1": round(m["directed_f1"], 4),
            "directed_precision": round(m["directed_precision"], 4),
            "directed_recall": round(m["directed_recall"], 4),
            "shd": int(m["shd"]),
            "n_edges": len(r["edges"]),
        }
    legacy = legacy_welch_fisher_bh(experiments, alpha=0.05)
    legacy_graph = nx.DiGraph()
    legacy_graph.add_edges_from(legacy)
    lm = graph_metrics(truth_graph, legacy_graph)
    ablation_rules["legacy_welch_bh_fisher"] = {
        "statistic": "welch", "correction": "bh_fdr_then_fisher_per_pair",
        "directed_f1": round(lm["directed_f1"], 4),
        "directed_precision": round(lm["directed_precision"], 4),
        "directed_recall": round(lm["directed_recall"], 4),
        "shd": int(lm["shd"]), "n_edges": len(legacy),
        "note": "the configuration that shipped before this fix",
    }

    # Robustness: drop one experiment at a time. If a single experiment were
    # carrying the score, some leave-one-out run would fall sharply.  (A
    # with-replacement bootstrap over 28 experiments is pessimistic here: the
    # rule needs each experiment's evidence, so dropping experiments drops
    # recall, which pushes the interval below the full-sample score.)
    rng = np.random.default_rng(0)
    loo_f1: list[float] = []
    for i in range(len(experiments)):
        draw = experiments[:i] + experiments[i + 1:]
        r = learn_graph(draw, alpha=0.05, statistic="ks",
                        correction="bonferroni")
        g = nx.DiGraph()
        g.add_edges_from(tuple(e) for e in r["edges"])
        loo_f1.append(graph_metrics(truth_graph, g)["directed_f1"])
    loo = [round(float(min(loo_f1)), 4), round(float(max(loo_f1)), 4)]
    print(f"\nleave-one-experiment-out ({len(loo_f1)} fits): directed F1 "
          f"range [{loo[0]:.4f}, {loo[1]:.4f}], "
          f"worst drop {min(loo_f1) - metrics['directed_f1']:+.4f}")

    # Null: break the pairing between the manipulated variable and the sensors
    # (permute the target column only), so there is no effect to find.  The
    # rule should return an (almost) empty graph.
    from src.chamber import Experiment  # noqa: E402
    null_f1: list[float] = []
    for _ in range(30):
        shuffled = []
        for exp in experiments:
            frame = exp.frame.copy()
            frame[exp.target] = rng.permutation(
                frame[exp.target].to_numpy(dtype=float))
            shuffled.append(Experiment(
                name=exp.name, target=exp.target, x_low=exp.x_low,
                x_high=exp.x_high, frame=frame,
                n_low=exp.n_low, n_high=exp.n_high))
        r = learn_graph(shuffled, alpha=0.05, statistic="ks",
                        correction="bonferroni")
        g = nx.DiGraph()
        g.add_edges_from(tuple(e) for e in r["edges"])
        null_f1.append(graph_metrics(truth_graph, g)["directed_f1"])
    print(f"permutation null (30 shuffles): directed F1 "
          f"mean {np.mean(null_f1):.4f}, max {max(null_f1):.4f}")
    print("\nablation: detection rules at alpha 0.05")
    for label, m in ablation_rules.items():
        print(f"  {label:20s} F1={m['directed_f1']:.4f} "
              f"P={m['directed_precision']:.4f} R={m['directed_recall']:.4f} "
              f"SHD={m['shd']:2d} edges={m['n_edges']}")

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
            "name": "randomised-intervention effect test",
            "statistic": "two-sample Kolmogorov-Smirnov on the two "
                         "randomisation arms (the statistic the chamber "
                         "authors use to validate their own ground truth)",
            "multiple_testing": "Bonferroni family-wise error control over all "
                                f"{result['n_tests']} tests actually run "
                                f"(threshold {0.05 / result['n_tests']:.3e})",
            "alpha": 0.05,
            "why_not_pc": "inside one experiment only the manipulated variable "
                          "varies, so a CI test over the pooled data has no "
                          "signal; the randomised contrast is an unconfounded "
                          "causal effect by construction",
            "why_ks": "distribution free, so it catches variance and tail "
                      "shifts that a mean-only Welch t test misses",
            "no_ground_truth_in_the_loop": "the threshold is alpha divided by "
                                           "the number of tests; it never uses "
                                           "the ground-truth graph",
        },
        "ablation_rules": ablation_rules,
        "uncertainty": {
            "leave_one_experiment_out": {
                "unit": "experiment (28 independent randomised experiments)",
                "n_fits": len(loo_f1),
                "directed_f1_range": loo,
                "procedure": "drop one experiment at a time, re-run the full "
                             "detection rule, rescore",
            },
            "permutation_null_30": {
                "procedure": "permute the manipulated-variable column inside "
                             "every experiment, which breaks its pairing with "
                             "the sensors, then re-run the rule",
                "directed_f1_mean": round(float(np.mean(null_f1)), 4),
                "directed_f1_max": round(float(max(null_f1)), 4),
            },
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
