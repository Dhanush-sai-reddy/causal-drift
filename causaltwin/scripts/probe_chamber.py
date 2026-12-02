"""Exploratory probe of the Causal Chambers wind-tunnel validation dataset.

Answers, for every one of the 28 experiment files:
  - how many rows, how many columns
  - how many rows carry an intervention
  - which of the 32 ground-truth variables actually vary, and by how much
  - whether the file is purely observational (intervention == 0 throughout)

Run:  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/probe_chamber.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "causalchamber" / "wt_validate_v1"

VARIABLES = [
    "hatch", "pot_1", "pot_2", "osr_1", "osr_2", "osr_mic", "osr_in",
    "osr_out", "osr_upwind", "osr_downwind", "osr_ambient", "osr_intake",
    "v_1", "v_2", "v_mic", "v_in", "v_out", "load_in", "load_out",
    "current_in", "current_out", "res_in", "res_out", "rpm_in", "rpm_out",
    "pressure_upwind", "pressure_downwind", "pressure_ambient",
    "pressure_intake", "mic", "signal_1", "signal_2",
]


def main() -> int:
    files = sorted(p for p in DATA.glob("*.csv"))
    print(f"{len(files)} csv files in {DATA}\n")

    total_rows = 0
    total_obs = 0
    union_vary: set[str] = set()
    union_const: set[str] = set()
    per_file: list[tuple[str, int, int, int]] = []

    for path in files:
        frame = pd.read_csv(path)
        total_rows += len(frame)
        cols = [c for c in VARIABLES if c in frame.columns]
        interv = "intervention" in frame.columns
        n_int = int(frame["intervention"].sum()) if interv else 0
        total_obs += len(frame) - n_int
        n_var = 0
        for c in cols:
            series = frame[c].dropna()
            if len(series) > 1 and float(series.max() - series.min()) > 1e-9:
                union_vary.add(c)
                n_var += 1
            else:
                union_const.add(c)
        per_file.append((path.name, len(frame), n_int, n_var))

    print(f"{'file':44s} {'rows':>6s} {'interv':>7s} {'varying':>8s}")
    for name, rows, n_int, n_var in per_file:
        print(f"{name:44s} {rows:6d} {n_int:7d} {n_var:8d}")

    print(f"\ntotal rows          : {total_rows}")
    print(f"observational rows  : {total_obs}")
    print(f"interventional rows : {total_rows - total_obs}")

    print(f"\nvariables that vary in at least one file : {len(union_vary)}")
    print(f"variables constant in every file         : {len(union_const)}")
    print("  constant everywhere:", sorted(union_const))

    # Per-variable: in how many files does it vary, and how many rows in total?
    print(f"\n{'variable':22s} {'files_vary':>10s} {'min':>12s} {'max':>12s} {'nuniq':>8s}")
    for c in VARIABLES:
        mins, maxs, n_files = [], [], 0
        for path in files:
            frame = pd.read_csv(path)
            if c not in frame.columns:
                continue
            s = frame[c].dropna()
            if len(s) == 0:
                continue
            lo, hi = float(s.min()), float(s.max())
            mins.append(lo)
            maxs.append(hi)
            if hi - lo > 1e-9:
                n_files += 1
        if not mins:
            print(f"{c:22s} {'MISSING':>10s}")
            continue
        print(f"{c:22s} {n_files:10d} {min(mins):12.4f} {max(maxs):12.4f} "
              f"{'':>8s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
