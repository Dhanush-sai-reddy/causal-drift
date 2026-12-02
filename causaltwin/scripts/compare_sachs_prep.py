"""Sensitivity of the Sachs result to unsupervised preprocessing.

Every transform here is unsupervised: it sees only the 11 protein columns, no
intervention labels and no ground truth.  The headline stays on raw values; the
table exists so a reader can see how much the score depends on preprocessing.
Selecting the best row on ground truth would be tuning, so we do not do it.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/compare_sachs_prep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

warnings = __import__("warnings")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import discover  # noqa: E402
from scripts.run_sachs import GROUND_TRUTH, PROTEINS, metrics  # noqa: E402

DATA = ROOT / "data" / "sachs" / "sachs_continuous_jittered.csv"


def rank_gaussian(frame: pd.DataFrame) -> pd.DataFrame:
    """Map each column to normal scores, which removes heavy tails and ties."""
    from scipy import stats
    out = {}
    for col in frame.columns:
        r = stats.rankdata(frame[col].to_numpy(dtype=float))
        out[col] = stats.norm.ppf((r - 0.5) / len(r))
    return pd.DataFrame(out, index=frame.index)


def zscore(frame: pd.DataFrame) -> pd.DataFrame:
    return (frame - frame.mean()) / frame.std(ddof=0).replace(0.0, 1.0)


def main() -> int:
    import json
    df = pd.read_csv(DATA)
    frame = df[PROTEINS].apply(pd.to_numeric, errors="coerce").dropna()
    print(f"{len(frame)} rows x {len(PROTEINS)} proteins; "
          f"min={frame.to_numpy().min():.3f} max={frame.to_numpy().max():.3f}")

    variants = {
        "raw": frame,
        "zscore": zscore(frame),
        "rank_gaussian": rank_gaussian(frame),
        "log1p_shifted": np.log1p(frame - min(0.0, float(frame.to_numpy().min()))),
    }
    print(f"\n{'variant':16s} {'edges':>5s} {'F1':>7s} {'P':>7s} {'R':>7s} "
          f"{'SHD':>4s}")
    payload: dict = {
        "dataset": "Sachs et al. 2005 (continuous, jittered), pgmpy mirror",
        "n_rows": int(len(frame)),
        "learner": "PC bootstrap stability selection + BIC orientation "
                   "(the shipped headline learner, n_bootstrap=50, alpha=0.05)",
        "why_this_file": "unsupervised preprocessing sensitivity; the headline "
                         "stays on raw values, nothing is selected on ground truth",
        "variants": {},
    }
    for name, data in variants.items():
        res = discover.learn_structure_ensemble(
            data, continuous=PROTEINS, failure_var="__none__", alpha=0.05,
            n_bootstrap=50, stability_threshold=0.5, indep_test="fisherz",
            seed=0, use_ges=False, use_failure_parents=False,
        )
        edges = {(u, v) for u, v in res.graph.edges()
                 if u in PROTEINS and v in PROTEINS}
        m = metrics(edges, GROUND_TRUTH)
        print(f"{name:16s} {m['n_learned']:5d} {m['directed_f1']:7.4f} "
              f"{m['directed_precision']:7.4f} {m['directed_recall']:7.4f} "
              f"{m['shd']:4d}")
        payload["variants"][name] = {**m, "edges": sorted([list(e) for e in edges])}
    payload["headline_variant"] = "raw"
    out = ROOT / "results" / "sachs_prep_sensitivity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
