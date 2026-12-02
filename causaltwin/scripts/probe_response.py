"""Per-experiment response analysis for the Causal Chambers wind tunnel.

For every experiment file we identify:
  - the manipulated variable (parsed from the file name)
  - which other variables RESPOND to that manipulation, using a threshold that
    separates a real response from sensor noise

Noise floor: for each variable we estimate the within-group standard deviation
of the non-responders in the same file and require the response (difference
between the two randomized arms) to exceed k * that noise level.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/probe_response.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "causalchamber" / "wt_validate_v1"

# Manipulable variables, in the order the dataset lists them.
MANIPULABLE = [
    "hatch", "pot_1", "pot_2", "osr_1", "osr_2", "osr_mic", "osr_in",
    "osr_out", "osr_upwind", "osr_downwind", "osr_ambient", "osr_intake",
    "v_1", "v_2", "v_mic", "v_in", "v_out", "load_in", "load_out",
    "res_in", "res_out",
]
MEASURED = [
    "current_in", "current_out", "rpm_in", "rpm_out", "pressure_upwind",
    "pressure_downwind", "pressure_ambient", "pressure_intake", "mic",
    "signal_1", "signal_2",
]
ALL = MANIPULABLE + MEASURED


def target_of(stem: str) -> str | None:
    """Parse the manipulated variable out of an experiment name.

    Names look like validate_<target>[_<measured>].csv, e.g.
    validate_hatch_mic.csv manipulates hatch and measures mic;
    validate_pot_1.csv manipulates pot_1.
    """
    body = stem[len("validate_"):]
    # Longest manipulable name that the experiment name starts with.
    best = None
    for var in sorted(MANIPULABLE, key=len, reverse=True):
        if body == var or body.startswith(var + "_"):
            best = var
            break
    return best


def main() -> int:
    files = sorted(p for p in DATA.glob("*.csv"))
    rows_out = []
    for path in files:
        stem = path.stem
        target = target_of(stem)
        if target is None:
            print(f"!! cannot parse target from {stem}")
            continue
        frame = pd.read_csv(path)
        if target not in frame.columns:
            print(f"!! target {target} missing in {stem}")
            continue
        vals = frame[target].dropna().unique()
        if len(vals) != 2:
            print(f"!! {stem}: target {target} has {len(vals)} values {vals[:5]}")
            continue
        lo, hi = float(vals.min()), float(vals.max())
        arm = (frame[target] >= hi).astype(int)  # 1 = high arm, 0 = low arm
        n1 = int(arm.sum())
        n0 = int((1 - arm).sum())

        responses = []
        for var in ALL:
            if var == target or var not in frame.columns:
                continue
            s = frame[var]
            g0 = s[arm == 0].dropna().to_numpy()
            g1 = s[arm == 1].dropna().to_numpy()
            if len(g0) < 5 or len(g1) < 5:
                continue
            delta = float(np.mean(g1) - np.mean(g0))
            # Pooled within-arm noise level.
            pooled = np.sqrt(
                (np.var(g0, ddof=1) * (len(g0) - 1) + np.var(g1, ddof=1) * (len(g1) - 1))
                / max(len(g0) + len(g1) - 2, 1)
            )
            if pooled <= 0:
                continue
            # Standardised response: effect size in units of within-arm noise.
            z = abs(delta) / pooled
            responses.append((var, delta, pooled, z))

        responses.sort(key=lambda r: -r[3])
        strong = [r for r in responses if r[3] >= 3.0]
        print(f"\n=== {stem}  target={target}  arms: low={lo:g} (n={n0}), "
              f"high={hi:g} (n={n1}) ===")
        for var, delta, pooled, z in responses:
            mark = "RESPONDS" if z >= 3.0 else ("~" if z >= 1.0 else ".")
            print(f"  {mark} {var:20s} delta={delta:12.4f} noise={pooled:10.4f} "
                  f"z={z:8.1f}")
        rows_out.append({
            "experiment": stem, "target": target, "n_low": n0, "n_high": n1,
            "x_low": lo, "x_high": hi,
            "responders": [r[0] for r in strong],
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
