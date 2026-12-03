"""Persist the what-if sweep for the synthetic demo case.

The What-if tab answers live questions like "what happens if I lower speed
by ten percent". Until now those answers were computed on demand and
discarded, which meant a number spoken on camera had no file behind it.

This script freezes the sweep into results/synth_whatif.json so that:
  - the presenter script can quote it (verify_presenter_script.py checks it)
  - the UI reads the same numbers it displays
  - a judge can open one file and see every lever at every position

Run from the repository root:
    PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_whatif_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import whatif  # noqa: E402

RESULTS = ROOT / "results"
DEMO = RESULTS / "synth_demo_case.json"
OUT = RESULTS / "synth_whatif.json"

# The positions the presenter script speaks, plus the endpoints of the slider.
DELTAS = (-30.0, -10.0, 0.0, 10.0, 30.0)


def main() -> int:
    if not DEMO.exists():
        print(f"MISSING {DEMO} - run scripts/run_synth.py first")
        return 1
    demo = json.loads(DEMO.read_text())
    from src import synth

    levers = sorted(synth.CONTROLLABLE)
    if not levers:
        print("no controllable levers found")
        return 1

    rows = []
    for lever in levers:
        entry = {"lever": lever, "points": []}
        for pct in DELTAS:
            try:
                p = whatif.p_fail_for(lever, pct)
            except Exception as exc:  # a lever the simulator cannot model
                entry["points"].append({"pct": pct, "p_fail": None, "error": str(exc)})
                continue
            entry["points"].append({"pct": pct, "p_fail": round(float(p), 6)})
        rows.append(entry)

    baseline = None
    for entry in rows:
        for point in entry["points"]:
            if point["pct"] == 0.0:
                baseline = point["p_fail"]
                break
        if baseline is not None:
            break

    payload = {
        "case_row": demo.get("case_row"),
        "target": "failure",
        "reference_p_fail": baseline,
        "deltas_percent": list(DELTAS),
        "levers": rows,
        "note": (
            "P(failure) under do(lever changed by pct) on the synthetic demo "
            "case, computed with the same common random numbers so the "
            "comparison is paired. The simulator seeds its RNG inside "
            "p_fail, so every point is comparable to every other."
        ),
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"wrote {OUT}")
    for entry in rows:
        text = "  ".join(
            f"{point['pct']:+.0f}%:{point['p_fail']}"
            if point.get("p_fail") is not None
            else f"{point['pct']:+.0f}%:ERR"
            for point in entry["points"]
        )
        print(f"  {entry['lever']:10s} {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
