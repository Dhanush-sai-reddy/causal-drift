"""Phase 1 runner: synthetic machine, full pipeline, headline fix experiment.

Writes:
    causaltwin/data/synth.parquet
    causaltwin/results/synth_graph.json
    causaltwin/results/synth_fix.json
    causaltwin/results/synth_summary.json

Run:  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import baseline as baseline_mod  # noqa: E402
from src import discover, eval as ev, fix as fixmod, simulator, synth  # noqa: E402

SEED = 0
N_SAMPLES = 10_000
N_CASES = 1000
BUDGET_CASES = 150  # budget sweep is the expensive part; subsample and record n_cases
ALPHA = 0.1
STABILITY = 0.4
FAIL_THRESHOLD = 0.05


def _json_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def run_graph() -> tuple[dict, discover.LearnResult, pd.DataFrame]:
    """Learn the graph and score it against the true SCM."""
    frame, noise = synth.sample(N_SAMPLES, seed=SEED)
    true_dag = synth.true_dag()

    result = discover.learn_structure_ensemble(
        frame,
        alpha=ALPHA,
        n_bootstrap=50,
        stability_threshold=STABILITY,
        seed=SEED,
        forbid_into=["load"],
    )
    metrics = ev.graph_metrics(true_dag, result.graph)
    payload = {
        "dataset": "synthetic pump",
        "n_samples": N_SAMPLES,
        "failure_rate": float(frame["failure"].mean()),
        "alpha": ALPHA,
        "stability_threshold": STABILITY,
        "n_bootstrap": result.n_bootstrap,
        "indep_test": result.indep_test,
        "failure_method": result.failure_method,
        "failure_parents": result.failure_parents,
        "metrics": metrics,
        "learned": result.to_dict(),
        "true_edges": sorted([list(e) for e in true_dag.edges()]),
        "true_dag_note": (
            "temp is a decoy (correlated with failure, no causal path); "
            "fan_rpm is a controllable decoy (descendant of temp, no path to failure)"
        ),
    }
    _json_dump(payload, ROOT / "results" / "synth_graph.json")
    return payload, result, frame


def run_headline(
    result: discover.LearnResult, frame: pd.DataFrame, noise: dict[str, np.ndarray]
) -> dict:
    """The headline experiment.

    For each failure case we take the exogenous noise of that row, apply the
    recommended intervention to the TRUE SCM with that same noise, and check
    whether the failure disappears. This is a ground-truth check that no amount
    of simulator self-consistency could give.
    """
    sim = simulator.ContinuousSimulator(seed=SEED)
    sim.fit(frame, result.graph)
    sim.controllable = set(synth.CONTROLLABLE)

    true_dag = synth.true_dag()
    rng = np.random.default_rng(SEED)
    fail_idx = np.where(frame["failure"].to_numpy() == 1)[0]
    if len(fail_idx) > N_CASES:
        fail_idx = rng.choice(fail_idx, size=N_CASES, replace=False)

    ml_model = None
    from sklearn.ensemble import GradientBoostingClassifier

    ml_model = GradientBoostingClassifier(
        random_state=SEED, n_estimators=150, max_depth=3
    )
    ml_model.fit(frame.to_numpy(dtype=float), frame["failure"].astype(int))
    ml_model.feature_names_ = list(frame.columns)

    outcomes: dict[str, list[ev.FixOutcome]] = {
        "causal": [],
        "correlation": [],
        "ml_recourse": [],
        "do_nothing": [],
        "random_lever": [],
    }
    lever_usage: dict[str, dict[str, int]] = {
        "causal": {}, "correlation": {}, "ml_recourse": {}
    }
    examples: list[dict] = []

    # Build the list of (current, noise_row) pairs for the budget curve.
    case_list: list[tuple] = []

    for case_id, row_idx in enumerate(fail_idx):
        row = frame.iloc[row_idx]
        current = {v: float(row[v]) for v in synth.ORDER}
        # a single row's worth of exogenous noise: one scalar per variable
        noise_row = {v: vec[row_idx] for v, vec in noise.items()}
        case_list.append((current, noise_row))

        # --- causal fix
        # Baseline risk with NO intervention, marginal (no evidence pinned):
        # conditioning on stress (failure's direct cause) would understate risk
        # for failing cases whose failure noise pushed them over the threshold.
        p_before = sim.p_fail(interventions=None, evidence=None)
        tau = min(0.05, 0.5 * p_before)
        fr = fixmod.find_fix(
            sim, current, threshold=tau, max_levers=2,
            n_samples=2000, seed=SEED,
        )
        if fr.best is not None:
            std_iv = {
                a.variable: float(
                    (current[a.variable] + a.physical_delta - synth.SPECS[a.variable].baseline)
                    / synth.SPECS[a.variable].scale
                )
                for a in fr.best.actions
            }
            truth_after = synth.recompute(noise_row, std_iv)
            success = not bool(truth_after)
            actions = {a.variable: a.pct for a in fr.best.actions}
        else:
            truth_after = None
            success = False
            actions = {}
        outcomes["causal"].append(
            ev.FixOutcome(
                "causal", int(row_idx), success,
                fr.best.cost if fr.best else float("inf"),
                fr.p_fail_before,
                fr.best.p_fail if fr.best else float("nan"),
                actions,
            )
        )
        for v in actions:
            lever_usage["causal"][v] = lever_usage["causal"].get(v, 0) + 1

        # --- correlation baseline
        cb = baseline_mod.correlation_baseline(
            frame, current, sorted(sim.controllable), cost_map=fixmod.DEFAULT_COSTS
        )
        if cb.lever is not None:
            std_iv = {
                cb.lever: float(
                    (cb.interventions[cb.lever] - synth.SPECS[cb.lever].baseline)
                    / synth.SPECS[cb.lever].scale
                )
            }
            truth_after = synth.recompute(noise_row, std_iv)
            success = not bool(truth_after)
            actions = {cb.lever: cb.pct}
        else:
            success = False
            actions = {}
        outcomes["correlation"].append(
            ev.FixOutcome(
                "correlation", int(row_idx), success, cb.cost,
                float("nan"), cb.p_fail_model, actions,
            )
        )
        for v in actions:
            lever_usage["correlation"][v] = lever_usage["correlation"].get(v, 0) + 1

        # --- ML recourse baseline
        mb = baseline_mod.ml_recourse_baseline(
            frame, current, sorted(sim.controllable), model=ml_model,
            cost_map=fixmod.DEFAULT_COSTS, seed=SEED,
        )
        if mb.lever is not None:
            std_iv = {
                mb.lever: float(
                    (mb.interventions[mb.lever] - synth.SPECS[mb.lever].baseline)
                    / synth.SPECS[mb.lever].scale
                )
            }
            truth_after = synth.recompute(noise_row, std_iv)
            success = not bool(truth_after)
            actions = {mb.lever: mb.pct}
        else:
            success = False
            actions = {}
        outcomes["ml_recourse"].append(
            ev.FixOutcome(
                "ml_recourse", int(row_idx), success, mb.cost,
                float("nan"), mb.p_fail_model, actions,
            )
        )
        for v in actions:
            lever_usage["ml_recourse"][v] = lever_usage["ml_recourse"].get(v, 0) + 1

        # --- do-nothing baseline (no intervention; every failing case stays failing)
        outcomes["do_nothing"].append(
            ev.FixOutcome(
                "do_nothing", int(row_idx), False, 0.0,
                float("nan"), float("nan"), {},
            )
        )

        # --- random-lever baseline (random controllable + random pct from grid)
        rl = ev.random_lever_baseline(
            current, sorted(sim.controllable), seed=SEED + case_id,
        )
        rl_lever = rl.get("lever")
        rl_pct = rl.get("pct")
        if rl_lever is not None and rl_pct is not None:
            std_iv = {
                rl_lever: float(
                    (current[rl_lever] * (1.0 + rl_pct / 100.0) - synth.SPECS[rl_lever].baseline)
                    / synth.SPECS[rl_lever].scale
                )
            }
            truth_after = synth.recompute(noise_row, std_iv)
            success = not bool(truth_after)
            actions = {rl_lever: rl_pct}
        else:
            success = False
            actions = {}
        outcomes["random_lever"].append(
            ev.FixOutcome(
                "random_lever", int(row_idx), success,
                rl.get("cost", 0.0),
                float("nan"), float("nan"), actions,
            )
        )

        if case_id < 5:
            examples.append(
                {
                    "case_row": int(row_idx),
                    "current": {k: round(v, 3) for k, v in current.items()},
                    "causal_actions": actions,
                    "causal_success": outcomes["causal"][-1].success,
                    "correlation_actions": actions if False else outcomes["correlation"][-1].actions,
                    "correlation_success": outcomes["correlation"][-1].success,
                    "ml_actions": outcomes["ml_recourse"][-1].actions,
                    "ml_success": outcomes["ml_recourse"][-1].success,
                }
            )
        if (case_id + 1) % 100 == 0:
            print(f"  ... {case_id + 1}/{len(fail_idx)} cases", flush=True)

    summary = {
        m: {"n_cases": len(o), **ev.success_summary(o, seed=SEED)}
        for m, o in outcomes.items()
    }

    # --- success vs budget curve for the causal engine
    budget_curve = ev.success_vs_budget(
        case_list[:BUDGET_CASES], sim, synth_mod=synth, max_levers=2,
        budgets=(3, 5, 10, 15, 20, 30), seed=SEED,
    )

    # --- correlations of each controllable with failure
    correlations = {
        v: round(float(frame[v].corr(frame["failure"].astype(float))), 4)
        for v in synth.CONTROLLABLE
    }

    payload = {
        "n_cases": len(fail_idx),
        "threshold": FAIL_THRESHOLD,
        "method": (
            "each recommendation is applied as do() on the TRUE SCM using the "
            "same exogenous noise row as the original failure"
        ),
        "summary": summary,
        "lever_usage": lever_usage,
        "examples": examples,
        "success_vs_budget": budget_curve,
        "correlations_with_failure": correlations,
    }
    _json_dump(payload, ROOT / "results" / "synth_fix.json")
    return payload


def run_demo_case(result: discover.LearnResult, frame: pd.DataFrame) -> dict:
    """One worked example for the UI and the demo script."""
    sim = simulator.ContinuousSimulator(seed=SEED)
    sim.fit(frame, result.graph)
    sim.controllable = set(synth.CONTROLLABLE)
    fail_idx = np.where(frame["failure"].to_numpy() == 1)[0]
    row = frame.iloc[fail_idx[0]]
    current = {v: float(row[v]) for v in synth.ORDER}
    fr = fixmod.find_fix(
        sim, current, threshold=FAIL_THRESHOLD, max_levers=2, n_samples=5000, seed=SEED
    )
    cb = baseline_mod.correlation_baseline(
        frame, current, sorted(sim.controllable), cost_map=fixmod.DEFAULT_COSTS
    )
    from sklearn.ensemble import GradientBoostingClassifier

    ml = GradientBoostingClassifier(random_state=SEED, n_estimators=150, max_depth=3)
    ml.fit(frame.to_numpy(dtype=float), frame["failure"].astype(int))
    ml.feature_names_ = list(frame.columns)
    mb = baseline_mod.ml_recourse_baseline(
        frame, current, sorted(sim.controllable), model=ml,
        cost_map=fixmod.DEFAULT_COSTS, seed=SEED,
    )
    payload = {
        "case_row": int(fail_idx[0]),
        "current": {k: round(v, 3) for k, v in current.items()},
        "fix": fr.to_dict(),
        "correlation_baseline": {
            "lever": cb.lever, "pct": cb.pct, "cost": cb.cost,
            "message": cb.message, "label": cb.label,
        },
        "ml_recourse_baseline": {
            "lever": mb.lever, "pct": mb.pct, "cost": mb.cost,
            "p_fail_model": mb.p_fail_model, "message": mb.message, "label": mb.label,
        },
        "correlations_with_failure": {
            v: round(float(frame[v].corr(frame["failure"].astype(float))), 4)
            for v in synth.ORDER
        },
    }
    _json_dump(payload, ROOT / "results" / "synth_demo_case.json")
    return payload


def main() -> int:
    t0 = time.time()
    print("Phase 1: synthetic machine")

    frame, noise = synth.sample(N_SAMPLES, seed=SEED)
    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "synth.parquet", index=False)
    np.savez_compressed(
        out_dir / "synth_noise.npz",
        **{f"e_{k}": v for k, v in noise.items()},
    )
    print(f"  wrote data/synth.parquet {frame.shape}, failure rate {frame['failure'].mean():.4f}")

    print("  learning structure (PC bootstrap stability + BIC orientation)...")
    graph_payload, result, frame = run_graph()
    m = graph_payload["metrics"]
    print(
        f"  SHD={m['shd']} adjacency F1={m['adjacency_f1']:.3f} "
        f"directed F1={m['directed_f1']:.3f} orientation={m['orientation_accuracy']:.3f}"
    )

    print("  headline experiment on the true SCM...")
    fix_payload = run_headline(result, frame, noise)
    for method, s in fix_payload["summary"].items():
        print(
            f"  {method:12s} success {s['success_rate']:.3f} "
            f"[{s['ci_low']:.3f}, {s['ci_high']:.3f}]  mean cost {s['mean_cost']:.3f}"
        )

    print("  worked example...")
    demo = run_demo_case(result, frame)
    print(f"  {demo['fix']['message']}")

    summary = {
        "phase": 1,
        "n_samples": N_SAMPLES,
        "failure_rate": float(frame["failure"].mean()),
        "graph_metrics": graph_payload["metrics"],
        "fix_summary": fix_payload["summary"],
        "lever_usage": fix_payload["lever_usage"],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    _json_dump(summary, ROOT / "results" / "synth_summary.json")
    print(f"Phase 1 done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
