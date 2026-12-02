"""Tübingen cause-effect pairs: a different kind of real benchmark.

Each pair is two real measured variables; the archive's README establishes
ground truth as "first column causes second" for every pair (the overview
lists every pair as var1 -> var2). The metadata's 6th field is the data-set
weight, NOT a direction — using it for average accuracy avoids over-counting
duplicated pairs (56-63).

PC cannot orient a 2-node graph. Our BIC orientation rule can: fit Y~X vs
X~Y, pick the lower BIC. We also test a non-Gaussian residual heuristic.
Names are NEVER used — only numeric columns, avoiding the published
"LLM reads variable names" leakage critique.

Ground truth used only for scoring, never for choosing the rule.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import warnings as _warnings
_warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402
from causallearn.score.LocalScoreFunction import local_score_BIC  # noqa: E402

DATA = ROOT / "data" / "tuebingen_pairs.zip"
OUT = ROOT / "results" / "tuebingen_pairs.json"


def bic_direction(x, y):
    """Lower BIC direction: fit y~x vs x~y, pick the better scoring DAG."""
    data = np.column_stack([x, y]).astype(float)
    s_y_given_x = float(local_score_BIC(data, 1, [0]))
    s_x_given_y = float(local_score_BIC(data, 0, [1]))
    return 1 if s_y_given_x >= s_x_given_y else 2


def lingam_direction(x, y):
    """Non-Gaussian heuristic: causal direction leaves more non-Gaussian residual."""
    def resid(a, b):
        A = np.column_stack([np.ones(len(a)), a])
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        return b - A @ coef
    r_yx = resid(x, y)  # residual of Y after X (X->Y)
    r_xy = resid(y, x)  # residual of X after Y (Y->X)
    k_yx = abs(float(kurtosis(r_yx)))
    k_xy = abs(float(kurtosis(r_xy)))
    return (1 if k_yx >= k_xy else 2), {"kurt_y_given_x": round(k_yx, 4),
                                        "kurt_x_given_y": round(k_xy, 4)}


def main():
    with zipfile.ZipFile(DATA) as z:
        readme = z.read("README").decode()
        ground_truth = {}
        for line in readme.splitlines():
            m = re.match(r"pair(\d{4})\s+.*?\s+(->|<-)", line)
            if m:
                ground_truth[m.group(1)] = 1 if m.group(2) == "->" else 2

        meta = z.read("pairmeta.txt").decode().splitlines()
        weights = {}
        for line in meta:
            p = line.split()
            if len(p) < 6:
                continue
            try:
                weights[p[0]] = float(p[5])
            except ValueError:
                continue

        rows = []
        for name in sorted(z.namelist()):
            m = re.match(r"pair(\d{4})\.txt$", name)
            if not m:
                continue
            pid = m.group(1)
            if pid not in ground_truth:
                continue
            arr = np.loadtxt(z.open(name))
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 10:
                continue  # skip high-dimensional pairs (>2 columns)
            x, y = arr[:, 0], arr[:, 1]
            truth = ground_truth[pid]  # 1 = first causes second, 2 = reverse
            bic_d = bic_direction(x, y)
            ling_d, ling_info = lingam_direction(x, y)
            rows.append({
                "pair": pid,
                "n": int(len(x)),
                "weight": weights.get(pid, 1.0),
                "truth": truth,
                "bic": bic_d,
                "lingam": ling_d,
                **ling_info,
            })

    n = len(rows)
    bic_acc = sum(r["bic"] == r["truth"] for r in rows) / n
    ling_acc = sum(r["lingam"] == r["truth"] for r in rows) / n
    tw = sum(r["weight"] for r in rows)
    wbic = sum(r["weight"] for r in rows if r["bic"] == r["truth"]) / tw
    wling = sum(r["weight"] for r in rows if r["lingam"] == r["truth"]) / tw
    print(f"Tübingen 2-variable pairs: {n}")
    print(f"BIC orientation accuracy:      {bic_acc:.4f} ({sum(r['bic']==r['truth'] for r in rows)}/{n})")
    print(f"LiNGAM heuristic accuracy:     {ling_acc:.4f} ({sum(r['lingam']==r['truth'] for r in rows)}/{n})")
    print(f"Weighted BIC accuracy:         {wbic:.4f}")
    print(f"Weighted LiNGAM accuracy:      {wling:.4f}")
    print(f"Chance: 0.5")

    payload = {
        "dataset": "Tübingen cause-effect pairs (real measurements, published directions)",
        "n_pairs_with_2_columns": n,
        "ground_truth_rule": "arrow direction per archive README overview (-> or <-)",
        "protocol": "names never used; only numeric columns; ground truth for scoring only",
        "methods": {
            "bic_orientation": {"accuracy": round(bic_acc, 4), "weighted_accuracy": round(wbic, 4)},
            "lingam_nonGaussian": {"accuracy": round(ling_acc, 4), "weighted_accuracy": round(wling, 4)},
            "chance": 0.5,
        },
        "pairs": rows,
        "notes": ["PC cannot orient a 2-node graph; this tests our BIC orientation rule",
                  "no variable names used — avoids the published LLM-name-leakage critique",
                  "dataset weight from pairmeta.txt used for weighted accuracy"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
