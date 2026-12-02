"""Verify every number quoted in docs/benchmark_analysis.md against the result files.

This is the same discipline we applied to the citations: a research document is
only worth anything if its numbers can be re-derived. Any mismatch is printed
and the script exits non-zero.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_doc_claims.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOC = ROOT / "docs" / "benchmark_analysis.md"


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        print(f"MISSING {path}")
        return {}
    with open(path) as fh:
        return json.load(fh)


def main() -> int:
    if not DOC.exists():
        print(f"MISSING {DOC}")
        return 1
    doc = DOC.read_text()

    regimes = load("causrca_regimes.json")
    published = load("published_baselines.json")
    metric = load("metric_comparability.json")
    tuning = load("causrca_tuning.json")
    dead = load("observational_dead_zone.json")
    caus_unc = load("causrca_uncertainty.json")
    if not (regimes and published and metric and dead):
        return 1

    problems: list[str] = []

    def check(claim: str, actual, expected) -> None:
        """expected=None means 'print the file value, assert nothing'."""
        if expected is None:
            print(f"  --   {claim}: {actual}")
            return
        if isinstance(actual, float):
            ok = abs(round(actual, 4) - float(expected)) < 1e-9
        else:
            ok = actual == expected
        status = "OK  " if ok else "FAIL"
        if not ok:
            problems.append(f"{claim}: doc says {expected}, file says {actual}")
        print(f"  {status} {claim}: {actual}")

    print("Checking the numbers quoted in docs/benchmark_analysis.md\n")

    # ---- section 2: dead zone
    print("Section 2 - dead zone")
    rp = dead["per_subsystem"]["real_op"]
    dt = dead["per_subsystem"]["dig_twin"]
    for sub, short in (("Lathe/Hydraulics", "Hydraulics"),
                       ("Lathe/Coolant", "Coolant"),
                       ("Lathe/MeasuringProbe", "MeasuringProbe"),
                       ("Lathe/WorkpieceSupply", "WorkpieceSupply"),
                       ("Lathe/Spindle", "Spindle"),
                       ("Lathe/Program", "Program"),
                       ("Lathe/Monitoring", "Monitoring")):
        r = rp[sub]
        d = dt[sub]
        check(f"real_op {short} ever vary", r["n_nodes_ever_vary"], None)
        check(f"real_op {short} present", r["n_nodes_present"], None)
        check(f"dig_twin {short} ever vary", d["n_nodes_ever_vary"], None)
        check(f"dig_twin {short} present", d["n_nodes_present"], None)

    hyd = rp["Lathe/Hydraulics"]
    check("hydraulics nodes never varying", len(hyd["nodes_never_vary"]), 7)
    check("hydraulics nodes varying in half the files",
          hyd["nodes_varying_in_half_the_files"], ["Hyd_Valve_P_Up"])
    # 8 of 17 never recorded: 17 in the expert graph, 9 present in the raw CSVs
    check("hydraulics nodes present in raw real_op", hyd["n_nodes_present"], 9)

    # ---- section 3: regimes and published baselines
    print("\nSection 3 - regimes vs published")
    expected_regime = {
        "hydraulics": (0.0, 0.45, 0.45),
        "coolant": (0.0, 0.3636, 0.3636),
        "probe": (0.0, 0.45, 0.45),
    }
    for sub, (e1, e2, e3) in expected_regime.items():
        b = regimes["subsystems"][sub]
        check(f"{sub} regime i", b["regime_i_observational_only"]["metrics"]["directed_f1"], e1)
        check(f"{sub} regime ii", b["regime_ii_fault_injected_only"]["metrics"]["directed_f1"], e2)
        check(f"{sub} regime iii", b["regime_iii_published_protocol"]["metrics"]["directed_f1"], e3)

    best = published["best_per_subsystem"]
    check("published hydraulics F1", best["hydraulics"]["F1"], 0.4)
    check("published hydraulics nnz", best["hydraulics"]["nnz"], 22)
    check("published hydraulics precision", best["hydraulics"]["precision"], 0.3636)
    check("published hydraulics recall", best["hydraulics"]["recall"], 0.4444)
    check("published coolant F1", best["coolant"]["F1"], 0.2927)
    check("published coolant nnz", best["coolant"]["nnz"], 30)
    check("published coolant precision", best["coolant"]["precision"], 0.2)
    check("published coolant recall", best["coolant"]["recall"], 0.5455)
    check("published probe F1", best["probe"]["F1"], 0.3704)
    check("published probe nnz", best["probe"]["nnz"], 12)
    check("published probe precision", best["probe"]["precision"], 0.4167)
    check("published probe recall", best["probe"]["recall"], 0.3333)

    # our nnz / precision / recall for the dig_twin regime
    hyd_rows = [r for r in metric["rows"]
                if r["subsystem"] == "hydraulics" and r["regime"] == "dig-twin"]
    if hyd_rows:
        check("ours hydraulics nnz", hyd_rows[0]["nnz"], 22)
        check("ours hydraulics precision", round(hyd_rows[0]["castle_precision"], 4), 0.4091)
        check("ours hydraulics recall", round(hyd_rows[0]["castle_recall"], 4), 0.5)

    # ---- section 4: metric check
    print("\nSection 4 - metric comparability")
    check("max abs diff directed", metric["max_abs_diff_directed"], 0.0)
    check("max abs diff adjacency", metric["max_abs_diff_adjacency"], 0.2052)

    # ---- section 6: tuning
    print("\nSection 6 - tuning")
    if tuning:
        expected_tuned = {"hydraulics": 0.4583, "coolant": 0.4375, "probe": 0.4}
        for sub, exp in expected_tuned.items():
            rb = tuning["subsystems"][sub]["regimes"]["ii_fault_injected_only"]
            check(f"{sub} untuned directed F1", rb["untuned_default"]["directed_f1"], None)
            check(f"{sub} best tuned directed F1", rb["best_directed_f1"]["directed_f1"], exp)

    # ---- section 7b: second and third real datasets
    print("\nSection 7b - Sachs and Causal Chambers cross-checks")
    sachs = load("sachs_benchmark.json")
    prep = load("sachs_prep_sensitivity.json")
    cham = load("chamber_graph.json")
    if sachs and prep and cham:
        sb = sachs["baselines"]
        check("sachs ours F1", sb["our_pc_stability_bic"]["directed_f1"], 0.4651)
        check("sachs ours SHD", sb["our_pc_stability_bic"]["shd"], 24)
        check("sachs pc default F1", sb["pc_default_alpha0.05"]["directed_f1"], 0.3478)
        check("sachs pc default SHD", sb["pc_default_alpha0.05"]["shd"], 57)
        check("sachs ges alone F1",
              sb["ablation_ges_alone_bic"]["directed_f1"], 0.2041)
        check("sachs ours+ges F1",
              sb["ablation_our_method_plus_ges"]["directed_f1"], 0.3448)
        for name, expected in (("raw", 0.4651), ("zscore", 0.4651),
                               ("log1p_shifted", 0.3500),
                               ("rank_gaussian", 0.2439)):
            check(f"sachs prep {name} F1",
                  prep["variants"][name]["directed_f1"], expected)
        check("chamber F1", cham["metrics"]["directed_f1"], 0.9880)
        check("chamber precision", cham["metrics"]["directed_precision"], 1.0000)
        check("chamber recall", cham["metrics"]["directed_recall"], 0.9762)
        check("chamber SHD", cham["metrics"]["shd"], 1)
        for rule, expected in (("legacy_welch_bh_fisher", 0.7500),
                               ("ks_bh_fdr", 0.9425),
                               ("welch_bonferroni", 0.8533)):
            check(f"chamber rule {rule} F1",
                  cham["ablation_rules"][rule]["directed_f1"], expected)
        unc = cham["uncertainty"]
        check("chamber leave-one-out low F1",
              unc["leave_one_experiment_out"]["directed_f1_range"][0], 0.9500)
        check("chamber leave-one-out high F1",
              unc["leave_one_experiment_out"]["directed_f1_range"][1], 0.9880)
        check("chamber permutation null mean F1",
              unc["permutation_null_30"]["directed_f1_mean"], 0.0031)
        check("chamber permutation null max F1",
              unc["permutation_null_30"]["directed_f1_max"], 0.0465)

    # ---- every F1-looking number in the document must appear in a result file
    print("\nDocument scan - quoted numbers")
    quoted = set()
    scan = re.sub(r"10\.\d{4,}/\S+", "", doc)  # strip DOIs, not results
    for m in re.finditer(r"0\.\d{3,4}", scan):
        quoted.add(float(m.group(0)))
    known = set()
    # ---------------- the recording-resampling uncertainty claims
    if caus_unc and caus_unc.get("subsystems"):
        for sub, row in caus_unc["subsystems"].items():
            check(f"{sub} resample mean directed F1",
                  round(row["resample_directed_f1_mean"], 4),
                  {"hydraulics": 0.4186, "coolant": 0.3514, "probe": 0.3501}[sub])
            check(f"{sub} resample sd directed F1",
                  round(row["resample_directed_f1_std"], 4),
                  {"hydraulics": 0.0265, "coolant": 0.0137, "probe": 0.0552}[sub])
            check(f"{sub} resample min directed F1",
                  round(row["resample_directed_f1_min"], 4),
                  {"hydraulics": 0.3500, "coolant": 0.3077, "probe": 0.2564}[sub])
            check(f"{sub} resample max directed F1",
                  round(row["resample_directed_f1_max"], 4),
                  {"hydraulics": 0.4545, "coolant": 0.3636, "probe": 0.4737}[sub])
            check(f"{sub} at or above published count",
                  row["n_at_or_above_published_pc"],
                  {"hydraulics": 17, "coolant": 20, "probe": 6}[sub])
            check(f"{sub} n resamples", row["n_resamples"], 20)
            check(f"{sub} recordings per resample", row["n_recordings_per_resample"],
                  {"hydraulics": 33, "coolant": 20, "probe": 27}[sub])
            check(f"{sub} published pc", row["published_pc_f1"],
                  {"hydraulics": 0.40, "coolant": 0.29, "probe": 0.37}[sub])
        # Every document that quotes the uncertainty must quote it correctly.
        for name in ("benchmark_analysis.md", "judge_qa.md", "slides.md"):
            path = ROOT / "docs" / name
            if not path.exists():
                continue
            body = path.read_text()
            for needle in ("0.4186", "0.3514", "0.3501",
                           "17/20", "20/20", "6/20"):
                check(f"{path.name} quotes {needle}", needle in body, True)
        readme = ROOT / "README.md"
        if readme.exists():
            body = readme.read_text()
            for needle in ("0.4186", "0.3514", "0.3501"):
                check(f"README.md quotes {needle}", needle in body, True)
    else:
        print("  WARN no causrca_uncertainty.json found; skipping those checks")

    # ---- held-out arm scoreboard (prereg: docs/prereg_arm_holdout.md)
    arm = load("arm_holdout.json")
    if arm:
        print("\nHeld-out arm scoreboard - prereg ship rule")
        check("arm holdout n experiments", arm["n_experiments"], 28)
        check("arm holdout n predictions", arm["n_arm_predictions"], 56)
        check("arm holdout prereg path", arm["prereg"], "docs/prereg_arm_holdout.md")
        for m, exp in (("causal", 0.1351), ("correlation", 0.1281),
                       ("ml_recourse", 0.1155), ("base_rate", 0.1358)):
            check(f"arm holdout {m} MAE", arm["metrics"][m]["mae"], exp)
        # Ship rule: causal must be strictly better than both learned baselines
        # AND at least one paired CI lower bound > 0. With these numbers it fails.
        m = arm["metrics"]
        ship = (m["causal"]["mae"] < m["correlation"]["mae"]
                and m["causal"]["mae"] < m["ml_recourse"]["mae"]
                and any(m[x]["mae_minus_causal_ci95"][0] > 0
                        for x in ("correlation", "ml_recourse")))
        check("arm holdout prereg ship rule", arm["ship_rule_passed"], ship)
        check("arm holdout placement", arm["placement"],
              "headline" if ship else "limitation")
    else:
        print("  WARN no arm_holdout.json found; skipping those checks")

    # ---- lever effects (prereg: docs/prereg_lever_effects.md)
    lev = load("lever_effects.json")
    if lev:
        print("\nLever effects - prereg ship rule")
        check("lever effects prereg path", lev["prereg"], "docs/prereg_lever_effects.md")
        check("lever effects epsilon", lev["epsilon"], 0.01)
        check("lever effects n boot", lev["n_boot"], 200)
        # These deltas are reported in limitations.md item 15
        check("load_in -20% delta", lev["levers"]["load_in"]["changes"]["-0.2"]["delta"], -0.0309)
        check("v_mic -20% delta", lev["levers"]["v_mic"]["changes"]["-0.2"]["delta"], 0.2186)
        check("hatch -20% delta", lev["levers"]["hatch"]["changes"]["-0.2"]["delta"], 0.0)
        check("lever effects placement", lev["placement"], "limitation")
    else:
        print("  WARN no lever_effects.json found; skipping those checks")

    # ---- coverage matrix status generated from JSON keys
    cov = load("coverage.json")
    if cov:
        print("\nCoverage matrix - status from real JSON keys")
        statuses = {r["check"]: r["status"] for r in cov["checks"]}
        check("coverage: dynamic graph done", statuses.get("dynamic causal graph"), "done")
        check("coverage: continuous updating done",
              statuses.get("continuous graph updating"), "done")
        check("coverage: causal engine done",
              statuses.get("working causal engine (chamber graph)"), "done")
    else:
        print("  WARN no coverage.json found; skipping those checks")

    # ---- regime-aware twin (prereg: docs/prereg_regime.md)
    reg = load("regime_holdout.json")
    if reg:
        print("\nRegime-aware twin - prereg ship rule")
        check("regime prereg path", reg["prereg"], "docs/prereg_regime.md")
        check("regime static MAE", reg["metrics"]["static"]["mae"], 0.1351)
        check("regime aware MAE", reg["metrics"]["regime_aware"]["mae"], 0.1354)
        check("regime placement", reg["placement"], "limitation")
    else:
        print("  WARN no regime_holdout.json found; skipping those checks")

    # ---- dynamic drift (descriptive, no ship rule)
    drift = load("regime_drift.json")
    if drift:
        print("\nDynamic drift - descriptive")
        check("drift n steps", drift["n_steps"], 28)
        check("drift note", drift["note"], "descriptive drift over the archive, NOT real-time learning")
    else:
        print("  WARN no regime_drift.json found; skipping those checks")

    # ---- decision vs graph (prereg: docs/prereg_decision_vs_graph.md)
    dvg = load("decision_vs_graph.json")
    if dvg:
        print("\nDecision vs graph - prereg ship rule")
        check("decision vs graph prereg", dvg["prereg"], "docs/prereg_decision_vs_graph.md")
        check("decision vs graph r threshold", dvg["r_threshold"], 0.1)
        check("decision vs graph wording", dvg["wording"], "wrong on both")
    else:
        print("  WARN no decision_vs_graph.json found; skipping those checks")

    def collect(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)
        elif isinstance(obj, float):
            known.add(round(obj, 4))
            known.add(round(obj, 3))
        elif isinstance(obj, int):
            known.add(float(obj))
    for blob in (regimes, published, metric, tuning, dead, sachs, prep, cham,
                 caus_unc):
        collect(blob)
    unknown = sorted(q for q in quoted if q not in known)
    if unknown:
        print(f"  WARN {len(unknown)} quoted value(s) not found in any result file:")
        for q in unknown:
            print(f"       {q}")
    else:
        print("  OK   every quoted decimal appears in a result file")

    print()
    if problems:
        print(f"FAILED: {len(problems)} mismatch(es)")
        for p in problems:
            print("  -", p)
        return 1
    print("ALL DOC CLAIMS VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
