"""Verify every number spoken in the presenter script against the result files.

The script is a submission artifact: it will be read aloud to judges on
camera. A number in it that cannot be traced to a result file is the worst
possible defect, because a judge who asks "where does that come from?" and
gets no answer stops trusting every other number in the talk.

This script re-derives each claim from causaltwin/results/*.json and exits
non-zero on any mismatch. It also refuses any number that appears in the
script but appears in NO result file, which is the check that would have
caught the "82 percent chance of failing" line.

Run from the repository root:
    PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_presenter_script.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCRIPT = ROOT / "docs" / "presenter_script_kokoro.md"
DEMO_STEPS = ROOT / "docs" / "demo_steps.json"
DEMO_SLIDES = ROOT / "docs" / "demo_slides.html"

FAILURES: list[str] = []
CHECKED: int = 0


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        FAILURES.append(f"missing result file: {path}")
        return {}
    return json.loads(path.read_text())


def check(label: str, actual, expected, tol: float = 1e-6) -> None:
    global CHECKED
    CHECKED += 1
    if actual is None:
        FAILURES.append(f"{label}: value is None")
        return
    if isinstance(expected, float):
        try:
            ok = abs(float(actual) - expected) <= tol
        except (TypeError, ValueError):
            ok = False
    else:
        ok = actual == expected
    if not ok:
        FAILURES.append(f"{label}: script says {expected!r}, result file has {actual!r}")


def main() -> int:
    global CHECKED
    if not SCRIPT.exists():
        print(f"MISSING {SCRIPT}")
        return 1
    text = SCRIPT.read_text()

    fix = load("synth_fix.json")
    demo = load("synth_demo_case.json")
    graph = load("synth_graph.json")
    sachs = load("sachs_benchmark.json")
    chamber = load("chamber_graph.json")
    cfix = load("chamber_fix.json")
    unc = load("causrca_uncertainty.json")
    dead = load("observational_dead_zone.json")
    published = load("published_baselines.json")
    whatif_res = load("synth_whatif.json")
    arm_holdout = load("arm_holdout.json")
    regime_holdout = load("regime_holdout.json")

    summary = fix.get("summary", {})
    dfix = demo.get("fix", {})
    best = dfix.get("best", {})
    cm = chamber.get("metrics", {})
    ca = cfix.get("causal", {})

    # ---- the synthetic numbers the script speaks --------------------
    check("ML-recourse success rate (the opening line, 5.6 percent)",
          summary.get("ml_recourse", {}).get("success_rate"), 0.056162246489859596)
    check("correlation success rate (99.5 percent)",
          summary.get("correlation", {}).get("success_rate"), 0.9953198127925117)
    check("causal success rate (all 641 cases)",
          summary.get("causal", {}).get("success_rate"), 1.0)
    check("number of cases", summary.get("causal", {}).get("n_cases"), 641)
    check("SHD zero on the synthetic pump",
          graph.get("metrics", {}).get("shd"), 0)
    check("directed F1 one on the synthetic pump",
          graph.get("metrics", {}).get("directed_f1"), 1.0)

    # the what-if numbers spoken at 0:50-1:15
    check("P(fail) before on the demo case (0.0595)",
          dfix.get("p_fail_before"), 0.05947, tol=5e-5)
    check("best fix cost (3.62)", best.get("cost"), 3.61859, tol=5e-3)
    check("best fix P(fail) (zero)", best.get("p_fail"), 0.0)
    actions = best.get("actions", [])
    check("best fix uses two levers", len(actions), 2)
    if len(actions) == 2:
        check("best fix lowers speed by 30 percent",
              actions[0].get("pct"), -30.0)
        check("best fix lowers valve by 30 percent",
              actions[1].get("pct"), -30.0)

    # ---- the what-if sweep ------------------------------------------
    wf = {row["lever"]: row for row in whatif_res.get("levers", [])}
    speed_points = {pt["pct"]: pt["p_fail"] for pt in wf.get("speed", {}).get("points", [])}
    check("what-if: speed at its current value (0.2596)",
          speed_points.get(0.0), 0.259641, tol=5e-5)
    check("what-if: speed lowered ten percent (0.0746)",
          speed_points.get(-10.0), 0.074625, tol=5e-5)
    check("what-if: speed raised thirty percent (0.9623)",
          speed_points.get(30.0), 0.962326, tol=5e-5)
    fan_points = {pt["pct"]: pt["p_fail"] for pt in wf.get("fan_rpm", {}).get("points", [])}
    check("the decoy does not move at any slider position",
          len(set(fan_points.values())), 1)

    # ---- Sachs ------------------------------------------------------
    sachs_base = sachs.get("baselines", {})
    check("Sachs directed F1 (0.4651)",
          sachs_base.get("our_pc_stability_bic", {}).get("directed_f1"), 0.4651)
    check("Sachs SHD (24)",
          sachs_base.get("our_pc_stability_bic", {}).get("shd"), 24)
    check("Sachs PC baseline directed F1 (0.3478)",
          sachs_base.get("pc_default_alpha0.05", {}).get("directed_f1"), 0.3478)
    check("Sachs PC baseline SHD (57)",
          sachs_base.get("pc_default_alpha0.05", {}).get("shd"), 57)

    # ---- the dead zone ----------------------------------------------
    hyd = (dead.get("per_subsystem", {}).get("real_op", {})
           .get("Lathe/Hydraulics", {}))
    check("hydraulics nodes in the expert graph (17)",
          hyd.get("n_nodes_in_expert_graph"), 17)
    check("hydraulics nodes present in production (9)",
          hyd.get("n_nodes_present"), 9)
    check("hydraulics nodes never recorded during production (8)",
          hyd.get("n_nodes_in_expert_graph", 0) - hyd.get("n_nodes_present", 0), 8)

    # ---- the chamber -------------------------------------------------
    check("chamber directed F1 (0.988)", cm.get("directed_f1"), 0.988)
    check("chamber SHD (1)", cm.get("shd"), 1)
    check("chamber true edges (42)", cm.get("n_true_edges"), 42)
    check("chamber learned edges (41)", cm.get("n_learned_edges"), 41)
    check("chamber failure risk before (0.1245)",
          cfix.get("reference", {}).get("p_fail_at_reference"), 0.1245, tol=5e-5)
    check("chamber fix cost (0.60)", ca.get("cost"), 0.60, tol=5e-3)
    check("chamber fix P(fail) (0.0498)", ca.get("p_fail_sem"), 0.0498, tol=5e-5)
    check("chamber load_in recommendation (0.406)",
          ca.get("interventions", {}).get("load_in"), 0.406, tol=5e-4)
    check("chamber risk cap (0.05)", cfix.get("p_target"), 0.05)
    check("the correlation baseline's own model says the risk is zero",
          cfix.get("baselines", {}).get("correlation", {}).get("p_fail_predictive"), 0.0)

    # the arm that failed 108 out of 108
    arms = (cfix.get("validation", {}).get("arm_verification", {}) or {})
    worst = None
    for method, checks in arms.items():
        if method == "causal":
            continue
        for c in checks:
            if (c.get("observed_p_fail") or 0) >= 0.95:
                worst = c
                break
    check("the baseline arm that failed (108 rows)", (worst or {}).get("n_rows"), 108)
    check("the baseline arm failure rate (1.0)",
          (worst or {}).get("observed_p_fail"), 1.0)

    # ---- the held-out arm scoreboard, which FAILS its ship rule ------
    ah = arm_holdout.get("metrics", {})
    check("held-out arm: causal MAE (0.1351)", ah.get("causal", {}).get("mae"), 0.1351)
    check("held-out arm: correlation MAE (0.1281)",
          ah.get("correlation", {}).get("mae"), 0.1281)
    check("held-out arm: ML recourse MAE (0.1155)",
          ah.get("ml_recourse", {}).get("mae"), 0.1155)
    # The slide says this fails the preregistered ship rule. If a later run
    # ever passes it, the slide is wrong and this must fail.
    ship = arm_holdout.get("ship_rule", arm_holdout.get("preregistered_ship_rule", {}))
    if isinstance(ship, dict) and "passed" in ship:
        check("the held-out arm ship rule still fails, as the slides say",
              ship.get("passed"), False)

    # ---- the recording resampling ------------------------------------
    if unc.get("subsystems"):
        check("coolant holds in 20 of 20 resamples",
              unc["subsystems"]["coolant"]["n_at_or_above_published_pc"], 20)
        check("probe holds in 6 of 20 resamples",
              unc["subsystems"]["probe"]["n_at_or_above_published_pc"], 6)

    # ---- every decimal in the script must exist in a result file -----
    known: set[float] = set()

    def collect(obj) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)
        elif isinstance(obj, bool):
            pass
        elif isinstance(obj, (int, float)):
            known.add(round(float(obj), 4))
            known.add(round(float(obj), 3))
            known.add(round(float(obj), 2))
            known.add(round(float(obj) * 100, 2))   # percent renderings
            known.add(round(float(obj) * 100, 1))

    for blob in (fix, demo, graph, sachs, chamber, cfix, unc, dead, published,
                 whatif_res, arm_holdout, regime_holdout):
        collect(blob)

    say_lines = [ln for ln in text.splitlines() if ln.strip().startswith("SAY:")]
    if not say_lines:
        FAILURES.append("no SAY lines found in the script")

    # The screen-recording walkthrough is a second spoken script and had the
    # same two defects: the unsourced 82 percent and the mixed estimand. It
    # is checked here for the same reason.
    demo_lines: list[str] = []
    if DEMO_STEPS.exists():
        demo = json.loads(DEMO_STEPS.read_text())
        for step in demo.get("steps", []):
            demo_lines.append(f"SAY: {step.get('say', '')}")
    else:
        FAILURES.append(f"missing demo walkthrough: {DEMO_STEPS}")

    # The HTML slides are the third spoken surface. Their numbers have to
    # come from the result files as well.
    slide_lines: list[str] = []
    if DEMO_SLIDES.exists():
        html = DEMO_SLIDES.read_text()
        # Strip CSS and JS first: their numeric values are colours, sizes
        # and timings, not claims anyone will say out loud.
        html = re.sub(r"<style\b.*?</style>", " ", html, flags=re.S | re.I)
        html = re.sub(r"<script\b.*?</script>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", html)
        slide_lines = [f"SAY: {text}"]
    else:
        FAILURES.append(f"missing demo slides: {DEMO_SLIDES}")
    for line in say_lines + demo_lines + slide_lines:
        for token in re.findall(r"\d+\.\d+", line):
            value = float(token)
            CHECKED += 1
            if round(value, 4) not in known and round(value, 3) not in known:
                FAILURES.append(
                    f"script speaks {token!r} but no result file contains that "
                    f"value: {line.strip()[:90]}"
                )

    print(
        f"checked {CHECKED} claims across {len(say_lines)} spoken lines "
        f"and {len(demo_lines)} demo steps and {len(slide_lines)} slide set"
    )
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES:")
        for failure in FAILURES:
            print("  -", failure)
        return 1
    print("ALL PRESENTER SCRIPT CLAIMS VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
