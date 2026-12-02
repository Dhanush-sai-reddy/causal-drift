"""Online/dynamic causal graph drift over the Chambers archive (prereg: docs/prereg_regime.md).

Descriptive feature only — NOT a claim of real-time learning. Experiments are
ordered by timestamp; at each step the KS graph is re-learned from the
experiments seen so far, and edge add/remove + lever-slope sign changes are
logged with bootstrap stability (50 resamples, seed 0).

Writes results/regime_drift.json, which the Live view renders if present.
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

from src import chamber
from src.chamber_sem import within_experiment_slope

OUT = ROOT / "results" / "regime_drift.json"
TARGET = "mic"
N_BOOT = 50
SEED = 0


def main():
    experiments = chamber.load_experiments()
    ordered = sorted(
        experiments,
        key=lambda e: float(e.frame["timestamp"].dropna().min())
        if "timestamp" in e.frame.columns and len(e.frame) else 0.0,
    )
    print(f"{len(ordered)} experiments ordered by timestamp", flush=True)

    steps = []
    seen = []
    prev_edges = set()
    prev_signs = {}
    for i, e in enumerate(ordered):
        seen.append(e)
        learned = chamber.learn_graph(seen, statistic="ks", correction="bonferroni")
        edges = {tuple(x) for x in learned["edges"]}

        # bootstrap edge stability on the current prefix
        rng = np.random.default_rng(SEED + i)
        counts = {}
        for b in range(N_BOOT):
            idx = rng.integers(0, len(seen), len(seen))
            sample = [seen[j] for j in idx]
            try:
                g = chamber.learn_graph(sample, statistic="ks", correction="bonferroni")
                for edge in {tuple(x) for x in g["edges"]}:
                    counts[edge] = counts.get(edge, 0) + 1
            except Exception:
                continue
        stability = {f"{a}->{b}": round(counts.get((a, b), 0) / N_BOOT, 3)
                     for a, b in sorted(edges)}

        # lever slope sign for this experiment (if it manipulates a mic parent)
        signs = {}
        if TARGET in e.frame.columns:
            slope, p = within_experiment_slope(
                e.frame[e.target].to_numpy(float), e.frame[TARGET].to_numpy(float),
                e.x_low, e.x_high)
            if p < 0.05:
                signs[e.target] = 1 if slope > 0 else -1

        added = sorted([list(x) for x in edges - prev_edges])
        removed = sorted([list(x) for x in prev_edges - edges])
        flipped = sorted([k for k, s in signs.items() if k in prev_signs and prev_signs[k] != s])

        steps.append({
            "step": i + 1,
            "experiment": e.name,
            "timestamp": float(e.frame["timestamp"].dropna().min())
            if "timestamp" in e.frame.columns and len(e.frame) else 0.0,
            "n_edges": len(edges),
            "edges_added": added,
            "edges_removed": removed,
            "slope_sign_flips": flipped,
            "edge_stability": stability,
        })
        prev_edges = edges
        prev_signs.update(signs)
        if (i + 1) % 7 == 0:
            print(f"  step {i+1}/{len(ordered)}", flush=True)

    payload = {
        "dataset": "Causal Chambers wt_validate_v1",
        "note": "descriptive drift over the archive, NOT real-time learning",
        "order": "experiment timestamp",
        "n_steps": len(steps),
        "n_boot": N_BOOT,
        "seed": SEED,
        "steps": steps,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    adds = sum(len(s["edges_added"]) for s in steps)
    rems = sum(len(s["edges_removed"]) for s in steps)
    flips = sum(len(s["slope_sign_flips"]) for s in steps)
    print(f"drift events: {adds} adds, {rems} removes, {flips} sign flips")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
