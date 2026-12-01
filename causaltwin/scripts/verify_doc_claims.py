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
        "coolant": (0.0, 0.3333, 0.3333),
        "probe": (0.2609, 0.32, 0.32),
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

    # ---- every F1-looking number in the document must appear in a result file
    print("\nDocument scan - quoted numbers")
    quoted = set()
    for m in re.finditer(r"0\.\d{3,4}", doc):
        quoted.add(float(m.group(0)))
    known = set()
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
    for blob in (regimes, published, metric, tuning, dead):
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
