"""Decision vs graph on Causal Chambers (prereg: docs/prereg_decision_vs_graph.md).

Builds the correlation baseline's graph with |r| >= 0.1 on pooled observational
rows (threshold fixed in prereg), scores it against the authors' 42-edge ground
truth, and places it beside each method's real-arm decision outcome.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import chamber

OUT = ROOT / "results" / "decision_vs_graph.json"
R_THRESHOLD = 0.1  # fixed in prereg


def main():
    experiments = chamber.load_experiments()
    truth = set(chamber.GROUND_TRUTH_EDGES)

    # Pool observational rows (flag == 0) across all experiments
    frames = []
    for e in experiments:
        f = e.frame[e.frame["flag"] == 0].copy() if "flag" in e.frame.columns else e.frame.copy()
        frames.append(f)
    pooled = pd.concat(frames, ignore_index=True)
    cols = [c for c in chamber.MANIPULABLE + chamber.MEASURED if c in pooled.columns]
    corr = pooled[cols].corr().abs()

    edges = set()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and r >= R_THRESHOLD:
                # correlation cannot orient; count both directions (binary matrix)
                edges.add((a, b))
                edges.add((b, a))

    def metrics(learned):
        tp = len(learned & truth)
        p = tp / len(learned) if learned else 0.0
        r = tp / len(truth) if truth else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        shd = len(truth - learned) + len(learned - truth) + \
              len({(a, b) for a, b in learned if (b, a) in truth and (a, b) not in truth})
        return {"directed_f1": round(f1, 4), "precision": round(p, 4),
                "recall": round(r, 4), "shd": shd, "n_learned": len(learned)}

    corr_metrics = metrics(edges)
    cg = json.loads((ROOT / "results" / "chamber_graph.json").read_text())
    our_metrics = cg["metrics"]
    fix = json.loads((ROOT / "results" / "chamber_fix.json").read_text())
    arm = fix["validation"]["arm_verification"].get("correlation", [])
    decoy = next((a for a in arm if (a.get("observed_p_fail") or 0) >= 0.95), {})

    ship = corr_metrics["directed_f1"] >= 0.5
    payload = {
        "dataset": "Causal Chambers wt_validate_v1",
        "prereg": "docs/prereg_decision_vs_graph.md",
        "r_threshold": R_THRESHOLD,
        "ground_truth_n_edges": len(truth),
        "correlation_baseline_graph": corr_metrics,
        "our_graph": {
            "directed_f1": our_metrics["directed_f1"],
            "shd": our_metrics["shd"],
        },
        "correlation_decision_on_real_arm": {
            "proposal": fix["baselines"]["correlation"]["interventions"],
            "experiment": decoy.get("experiment"),
            "n_rows": decoy.get("n_rows"),
            "observed_p_fail": decoy.get("observed_p_fail"),
        },
        "our_decision": {
            "proposal": fix["causal"]["interventions"],
            "p_fail_sem": fix["causal"]["p_fail_sem"],
        },
        "wording": ("decent graph score, bad decision" if ship else "wrong on both"),
        "notes": ["no ground truth for the baseline's v_mic edge — arm outcome only",
                  "no post-run threshold change, per prereg"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"correlation graph: F1={corr_metrics['directed_f1']} SHD={corr_metrics['shd']} "
          f"edges={corr_metrics['n_learned']}")
    print(f"our graph: F1={our_metrics['directed_f1']} SHD={our_metrics['shd']}")
    print(f"wording: {payload['wording']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
