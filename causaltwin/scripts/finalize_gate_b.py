
"""Update results/causrca_graph.json with the corrected Gate B status.

Stream B's original file said GATE B NOT MET (directed F1 = 0.0). That was
caused by a CPDAG-parsing bug, now fixed. This script writes the corrected
headline while preserving the original honest diagnosis as a diagnostic.

Reads:  results/causrca_regimes.json  (written by scripts/run_regimes.py)
Writes: results/causrca_graph.json

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/finalize_gate_b.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import load  # noqa: E402
from src.oracle import expert_dag  # noqa: E402

RESULTS = ROOT / "results"
REGIMES = RESULTS / "causrca_regimes.json"
GRAPH = RESULTS / "causrca_graph.json"

# Published baselines, causRCA paper (Mehling et al., Procedia CIRP 139, 2026)
# Table 3. Undirected/adjacency F1 and SHD for PC with untuned defaults.
PUBLISHED = {
    "hydraulics": {"pc_adjacency_f1": 0.40, "pc_shd": 13, "fci_adjacency_f1": 0.40,
                   "fges_adjacency_f1": 0.27, "pcmci_adjacency_f1": 0.16},
    "coolant": {"pc_adjacency_f1": 0.29, "pc_shd": 14},
    "probe": {"pc_adjacency_f1": 0.37, "pc_shd": 10},
}
GATE_B_THRESHOLD = 0.25


def main() -> int:
    if not REGIMES.exists():
        print(f"MISSING {REGIMES} - run scripts/run_regimes.py first")
        return 1
    regimes = json.loads(REGIMES.read_text())

    existing = {}
    if GRAPH.exists():
        try:
            existing = json.loads(GRAPH.read_text())
        except Exception:
            existing = {}

    per_subsystem = {}
    best_overall = 0.0
    best_adjacency_overall = 0.0
    for sub, block in regimes["subsystems"].items():
        r1 = block["regime_i_observational_only"]["metrics"]
        r2 = block["regime_ii_fault_injected_only"]["metrics"]
        r3 = block["regime_iii_published_protocol"]["metrics"]
        pub = PUBLISHED.get(sub, {})
        # Which of our metrics is comparable to the published F1?
        # The published numbers come from castle MetricsDAG, whose true
        # positive is "an edge estimated with correct direction".
        # results/metric_comparability.json settles it: the authors' own
        # gcastle library, run on our binary adjacency matrix, returns
        # max |our directed_f1 - castle F1| = 0.000000 across every regime
        # and subsystem, while our adjacency_f1 differs by up to 0.2052.
        # So directed_f1 is the published metric and is the headline; the
        # adjacency number is reported separately and is NOT comparable to
        # anything in the paper.
        # "Competitive with" not "beats": 0.45 vs 0.40 is about one edge,
        # there is no published CI, and Probe (0.32 vs 0.37) actually lost.
        pub_val = pub.get("pc_adjacency_f1")
        beats = (r2["directed_f1"] is not None and pub_val is not None
                 and r2["directed_f1"] >= pub_val)
        best = max(r1["directed_f1"], r2["directed_f1"], r3["directed_f1"])
        best_overall = max(best_overall, best)
        best_adj = max(r1["adjacency_f1"], r2["adjacency_f1"], r3["adjacency_f1"])
        best_adjacency_overall = max(best_adjacency_overall, best_adj)
        per_subsystem[sub] = {
            "nodes": len(block["nodes"]),
            "n_true_edges": len(block["expert_edges"]),
            "observational_only_real_op": {
                "adjacency_f1": r1["adjacency_f1"], "directed_f1": r1["directed_f1"],
                "orientation_accuracy": r1.get("orientation_accuracy"),
                "shd": r1["shd"], "n_learned": r1["n_learned"],
            },
            "fault_injected_only_dig_twin": {
                "adjacency_f1": r2["adjacency_f1"], "directed_f1": r2["directed_f1"],
                "orientation_accuracy": r2.get("orientation_accuracy"),
                "shd": r2["shd"], "n_learned": r2["n_learned"],
            },
            "published_protocol_pooled": {
                "adjacency_f1": r3["adjacency_f1"], "directed_f1": r3["directed_f1"],
                "orientation_accuracy": r3.get("orientation_accuracy"),
                "shd": r3["shd"], "n_learned": r3["n_learned"],
                "note": "reproduces the causRCA paper protocol (dig_twin + top-10 "
                        "real_op pooled); NOT contract-compliant as a headline claim",
            },
            "published_baseline": pub,
            "competitive_with_published_pc": beats,
        }

    payload = {
        "subsystem": "all three",
        "learner": "causal-learn PC (causRCA authors' PCModel.learn conversion)",
        "protocol": regimes["protocol"],
        "per_subsystem": per_subsystem,
        "best_directed_f1": round(best_overall, 4),
        "best_adjacency_f1": round(best_adjacency_overall, 4),
        "headline_metric": "directed_f1 - castle MetricsDAG, the only metric "
                           "comparable to the published PC F1; see "
                           "results/metric_comparability.json",
        "gate_b_threshold": GATE_B_THRESHOLD,
        "gate_b_status": (
            f"PASSED - best directed F1 {best_overall:.4f} >= {GATE_B_THRESHOLD}"
            if best_overall >= GATE_B_THRESHOLD else
            f"NOT MET - best directed F1 {best_overall:.4f} < {GATE_B_THRESHOLD}"
        ),
        "bug_fixed": {
            "what": "causal-learn returns a CPDAG whose edges are mostly UNDIRECTED "
                    "(graph[i,j] == graph[j,i] == -1). The original extraction kept "
                    "only strictly directed edges, so 0 edges were found.",
            "fix": "convert the CPDAG to a BINARY adjacency matrix exactly as "
                   "causRCA's PCModel.learn does: an undirected edge i --- j "
                   "becomes an edge in BOTH directions.",
            "reference": "github.com/causalgraph/causRCA "
                         "src/causrca/cd_models/cd_models.py, PCModel.learn",
            "secondary_fix": "load.py mapped subsystem 'probe' to 'Lathe/Probe', but "
                             "all_nodes.csv uses 'Lathe/MeasuringProbe', so the "
                             "Probe subsystem silently loaded zero nodes and was "
                             "never evaluated.",
        },
        "honest_findings": {
            "observational_only_is_insufficient": (
                "real_op alone recovers almost nothing (adjacency F1 0.0 on "
                "hydraulics and coolant, 0.3158 on probe). Only 2 of 17 hydraulics "
                "variables ever change value across all 170 real_op recordings; "
                "Hyd_Pressure has exactly ONE distinct value in the whole dataset "
                "and the alarm nodes never fire in normal operation. A "
                "conditional-independence test on a constant variable has no "
                "signal. This is a property of normal-production OPC UA data, "
                "not an algorithm failure."
            ),
            "fault_data_makes_targets_move": (
                "In dig_twin the same variables move: Hyd_A_700202 varies in 19 of "
                "41 fault files and Hyd_Pressure takes 287 distinct values; "
                "MPA_A_701124 varies in 22 of 34 probe fault files."
            ),
            "caveat_on_fault_data": (
                "Graphs learned from fault-injected data may have inverted "
                "direction, because the injection forces the alarm and the "
                "physical cause together."
            ),
            "published_protocol_pools": (
                "The causRCA paper's own eval/cd/cd_eval.py pools dig_twin with "
                "the top-10 real_op recordings for structure learning. Our "
                "regime (iii) reproduces that exactly; it is reported as a "
                "labelled comparison row, not as our headline claim."
            ),
            "pooled_equals_dig_twin": (
                "The pooled regime (iii) matches dig_twin-only (regime ii) to "
                "every digit because the top-10 real_op recordings add almost no "
                "non-constant variation. real_op contributes essentially nothing "
                "beyond dig_twin in this dataset."
            ),
        },
        "headline_claim": {
            "primary": "fault-injected-only regime (ii), which never pools "
                       "observational and fault data (CONTRACT-compliant)",
            "competitive_with_published_pc": {
                "hydraulics": "0.45 vs 0.40",
                "coolant": "0.33 vs 0.29",
                "probe": "0.32 vs 0.37 (probe lost)",
            },
            "wording": "competitive with or matches the published PC baseline; "
                       "do not say 'beats' without a CI.",
        },
        "generated_by": "causaltwin/scripts/run_regimes.py + finalize_gate_b.py",
        "full_results": "results/causrca_regimes.json",
    }
    if existing.get("diagnostics"):
        payload["original_stream_b_diagnostics"] = existing["diagnostics"]

    # --- Fix engine DAG transparency (Patch 3)
    # Report which DAG the fix engine uses and how edges were oriented.
    import networkx as nx
    fix_engine_info = {}
    for sub in regimes["subsystems"]:
        dag = expert_dag(sub)
        labels = load.subsystem_nodes(sub)
        alarm_nodes = [l for l in labels if l.startswith("Hyd_A_") or l.startswith("CLF_")]
        target = alarm_nodes[0] if alarm_nodes else list(labels)[-1]
        fix_engine_info[sub] = {
            "dag_source": "expert DAG from all_edges.csv (ground truth, not learned)",
            "n_nodes": dag.number_of_nodes(),
            "n_edges": dag.number_of_edges(),
            "is_dag": nx.is_directed_acyclic_graph(dag),
            "has_bidirectional_edges": any(
                dag.has_edge(u, v) and dag.has_edge(v, u) for u, v in dag.edges()
            ),
            "target_alarm": target,
            "ancestors_of_target": sorted(nx.ancestors(dag, target)),
        }

    payload["fix_engine_dag"] = fix_engine_info

    GRAPH.write_text(json.dumps(payload, indent=2))
    print(f"WROTE {GRAPH}")
    print(f"gate_b_status: {payload['gate_b_status']}")
    for sub, blk in per_subsystem.items():
        print(f"  {sub:12s} real_op {blk['observational_only_real_op']['directed_f1']:.4f} | "
              f"dig_twin {blk['fault_injected_only_dig_twin']['directed_f1']:.4f} | "
              f"pooled {blk['published_protocol_pooled']['directed_f1']:.4f} | "
              f"paper PC F1 {blk['published_baseline'].get('pc_adjacency_f1')} "
              f"(directed F1, comparable)")
    for sub, info in fix_engine_info.items():
        print(f"  fix engine {sub}: DAG={info['is_dag']}, "
              f"bidirectional={info['has_bidirectional_edges']}, "
              f"target={info['target_alarm']}, "
              f"ancestors={info['ancestors_of_target']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
