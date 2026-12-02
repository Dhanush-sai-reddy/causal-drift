"""Re-derive every number quoted in docs/chamber_analysis.md.

Reads results/chamber_graph.json and results/chamber_fix.json and checks each
claimed value against them.  Exits non-zero if any claim stops matching.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_chamber_claims.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOC = ROOT / "docs" / "chamber_analysis.md"
# Every document that quotes chamber numbers is checked, not just the
# analysis. A slide deck with a stale number in it is worse than no deck.
DOCS = [DOC, ROOT / "docs" / "slides.md"]

FAILURES: list[str] = []
CHECKED = 0


def check(label: str, actual, expected, tolerance: float = 1e-9) -> None:
    """Compare one quoted number against the result file."""
    global CHECKED
    CHECKED += 1
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            ok = abs(float(actual) - float(expected)) <= tolerance
        except (TypeError, ValueError):
            ok = False
    else:
        ok = actual == expected
    if not ok:
        FAILURES.append(f"{label}: doc says {expected!r}, results say {actual!r}")


def main() -> int:
    with open(RESULTS / "chamber_graph.json") as fh:
        graph = json.load(fh)
    with open(RESULTS / "chamber_fix.json") as fh:
        fix = json.load(fh)

    # ---------------- dataset
    dataset = graph["dataset"]
    check("n_experiments", dataset["n_experiments"], 28)
    check("n_rows", dataset["n_rows"], 23449)
    check("n_manipulable", dataset["n_manipulable"], 21)
    check("n_measured", dataset["n_measured"], 11)
    check("md5", dataset["md5"], "bde214eb50abc801307bf7d4aadcafc9")

    # ---------------- graph metrics
    metrics = graph["metrics"]
    check("directed_f1", metrics["directed_f1"], 0.9880, 1e-4)
    check("directed_precision", metrics["directed_precision"], 1.0000, 1e-4)
    check("directed_recall", metrics["directed_recall"], 0.9762, 1e-4)
    check("adjacency_f1", metrics["adjacency_f1"], 0.9880, 1e-4)
    check("orientation_accuracy", metrics["orientation_accuracy"], 1.0000, 1e-4)
    check("shd", metrics["shd"], 1)
    check("n_learned_edges", metrics["n_learned_edges"], 41)
    check("n_true_edges", metrics["n_true_edges"], 42)
    check("n_correct", metrics["n_correct"], 41)

    # ---------------- ablation table
    rules = graph["ablation_rules"]
    for name, f1, prec, rec, shd, edges in (
            ("ks_bonferroni", 0.988, 1.0, 0.9762, 1, 41),
            ("ks_bh_fdr", 0.9425, 0.9111, 0.9762, 5, 45),
            ("welch_bonferroni", 0.8533, 0.9697, 0.7619, 11, 33),
            ("welch_bh_fdr", 0.8, 0.8421, 0.7619, 16, 38),
            ("legacy_welch_bh_fisher", 0.75, 0.7174, 0.7857, 22, 46)):
        row = rules[name]
        check(f"ablation {name} f1", row["directed_f1"], f1, 1e-4)
        check(f"ablation {name} precision", row["directed_precision"], prec, 1e-4)
        check(f"ablation {name} recall", row["directed_recall"], rec, 1e-4)
        check(f"ablation {name} shd", row["shd"], shd)
        check(f"ablation {name} edges", row["n_edges"], edges)

    # ---------------- robustness
    unc = graph["uncertainty"]
    loo = unc["leave_one_experiment_out"]
    check("loo n_fits", loo["n_fits"], 28)
    check("loo low", loo["directed_f1_range"][0], 0.95, 1e-4)
    check("loo high", loo["directed_f1_range"][1], 0.988, 1e-4)
    check("loo worst drop", round(loo["directed_f1_range"][0]
                                  - loo["directed_f1_range"][1], 4), -0.0380, 1e-4)
    null = unc["permutation_null_30"]
    check("null mean", null["directed_f1_mean"], 0.0031, 1e-4)
    check("null max", null["directed_f1_max"], 0.0465, 1e-4)

    # ---------------- method
    method = graph["method"]
    check("bonferroni threshold", method["multiple_testing"],
          "Bonferroni family-wise error control over all 308 tests actually run "
          "(threshold 1.623e-04)")

    # ---------------- fix setup
    check("threshold", fix["threshold"], 596.12, 0.01)
    check("p_target", fix["p_target"], 0.05)
    check("target", fix["target"], "mic")
    ref = fix["reference"]
    check("mu_ref", ref["mu_ref"], 370.93, 0.01)
    check("sigma", ref["sigma"], 195.35, 0.01)
    check("p_fail_at_reference", ref["p_fail_at_reference"], 0.1245, 1e-4)
    check("reference experiment", ref["experiment"], "validate_load_in_mic")
    check("reference arm", ref["arm"], "high")
    check("reference n_rows", ref["n_rows"], 107)

    # ---------------- levers
    levers = fix["levers"]
    check("discovered parents", ",".join(levers["discovered_parents"]),
          "hatch,load_in,load_out,osr_mic,pot_1,v_mic")
    check("ground truth parents", ",".join(levers["ground_truth_parents"]),
          ",".join(levers["discovered_parents"]))
    check("missing vs truth", levers["missing_vs_truth"], [])

    # ---------------- slopes
    for name, slope, low, high in (
            ("load_in", 162.4411, 0.01, 1.0),
            ("load_out", 106.6427, 0.01, 1.0),
            ("v_mic", -146.2620, 1.1, 5.0),
            ("hatch", 1.2623, 0.0, 45.0),
            ("pot_1", -0.4713, 0.0, 255.0),
            ("osr_mic", -0.7567, 1.0, 8.0)):
        effect = fix["effects"][name]
        check(f"slope {name}", effect["slope"], slope, 1e-3)
        check(f"range low {name}", round(effect["x_low"], 4), low, 1e-4)
        check(f"range high {name}", round(effect["x_high"], 4), high, 1e-4)

    # ---------------- the recommendation
    causal = fix["causal"]
    check("fix lever", ",".join(causal["interventions"].keys()), "load_in")
    check("fix value", round(causal["interventions"]["load_in"], 3), 0.406, 1e-3)
    check("fix cost", causal["cost"], 0.60, 1e-4)
    check("fix p_fail_sem", causal["p_fail_sem"], 0.0498, 1e-4)
    check("fix p_fail_predictive", causal["p_fail_predictive"], 0.0046, 1e-4)

    # ---------------- baselines
    corr = fix["baselines"]["correlation"]
    ml = fix["baselines"]["ml_recourse"]
    check("corr cost", corr["cost"], 0.05, 1e-4)
    check("corr p_sem", corr["p_fail_sem"], 0.1570, 1e-4)
    check("corr p_predictive", corr["p_fail_predictive"], 0.0000, 1e-4)
    check("corr v_mic", round(corr["interventions"]["v_mic"], 3), 4.805, 1e-3)
    check("ml cost", ml["cost"], 0.05, 1e-4)
    check("ml p_sem", ml["p_fail_sem"], 0.1163, 1e-4)
    check("ml p_predictive", ml["p_fail_predictive"], 0.0046, 1e-4)
    check("ml load_in", round(ml["interventions"]["load_in"], 4), 0.9505, 1e-4)

    # ---------------- the decisive check
    verification = fix["validation"]["arm_verification"]
    corr_rows = verification["correlation"]
    check("corr verification rows", len(corr_rows), 1)
    row = corr_rows[0]
    check("corr arm experiment", row["experiment"], "validate_v_mic")
    check("corr arm value", row["arm_value"], 1.1, 1e-6)
    check("corr arm n_rows", row["n_rows"], 108)
    check("corr arm observed", row["observed_p_fail"], 1.0000, 1e-4)
    check("corr arm predicted", row["sem_predicted_p_fail"], 0.9614, 1e-4)

    causal_rows = verification["causal"]
    observed = {r["experiment"]: r["observed_p_fail"] for r in causal_rows}
    check("causal low observed validate_load_in",
          observed.get("validate_load_in"), 0.0000, 1e-4)
    check("causal low observed validate_load_in_current_out",
          observed.get("validate_load_in_current_out"), 0.1282, 1e-4)
    check("causal low observed validate_load_in_mic",
          observed.get("validate_load_in_mic"), 0.0000, 1e-4)
    n_rows = {r["experiment"]: r["n_rows"] for r in causal_rows}
    check("causal n validate_load_in", n_rows.get("validate_load_in"), 25)
    check("causal n validate_load_in_current_out",
          n_rows.get("validate_load_in_current_out"), 39)
    check("causal n validate_load_in_mic", n_rows.get("validate_load_in_mic"), 93)

    # ---------------- effect size validation
    validation = fix["validation"]
    check("median relative effect error",
          validation["median_relative_effect_error"], 0.0844, 1e-4)
    check("n checks within 20 pct", validation["n_checks_within_20pct"], 8)
    check("n effect size checks", validation["n_checks"], 13)
    effects = {(c["lever"], c["experiment"]): c
               for c in validation["effect_size_checks"]}
    check("v_mic observed delta",
          effects[("v_mic", "validate_v_mic")]["observed_delta"], -570.42, 0.01)
    check("v_mic predicted delta",
          effects[("v_mic", "validate_v_mic")]["predicted_delta"], -570.42, 0.01)
    check("v_mic relative error",
          effects[("v_mic", "validate_v_mic")]["relative_error"], 0.0000, 1e-4)
    check("hatch mic observed delta",
          effects[("hatch", "validate_hatch_mic")]["observed_delta"], 57.18, 0.01)
    check("hatch rpms observed delta",
          effects[("hatch", "validate_hatch_rpms")]["observed_delta"], -92.48, 0.01)

    # ---------------- the docs exist and mention the key claims
    for doc in DOCS:
        if not doc.exists():
            FAILURES.append(f"missing doc: {doc}")
            continue
        text = doc.read_text()
        # Shared: every document that presents the chamber result must carry
        # the headline numbers.
        needles = ["0.9880", "0.0498", "108", "1.0000"]
        if doc == DOC:
            # Chamber-analysis-only: the threshold, the effect-error median
            # and the dataset checksum. A slide deck does not need a
            # checksum, but the analysis does.
            needles += ["596.12", "0.0844", "bde214eb50abc801307bf7d4aadcafc9"]
        for needle in needles:
            global CHECKED
            CHECKED += 1
            if needle not in text:
                FAILURES.append(f"{doc.name} is missing the string {needle!r}")

    print(f"checked {CHECKED} claims")
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("ALL CHAMBER DOC CLAIMS VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
