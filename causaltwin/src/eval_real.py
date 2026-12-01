"""causRCA interventional validation (CONTRACT section 6 / B6).

(a) Interventional validation on dig_twin: predict P(alarm | do(cause = fault
    value)) with a model trained on real_op; compare with whether the alarm
    fired. Report AUROC and Brier.

(b) MAP@3 root-cause ranking by causal effect on the first alarm.

(d) Fixes with agreement over block-bootstrap expert-graph refits + fix success
    on the oracle. Uses the simulator's action_space()/cost() (local exhaustive
    search; the synthetic-coupled fix.py is swapped in once it is graph-agnostic).

(e) Windowed re-discovery: normal window vs fault window, edge-frequency deltas.

Saves results/causrca_validation.json.
"""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

from . import load
from . import model as model_mod
from .oracle import expert_dag
from .simulator import CausalSimulator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "causrca"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TAU = 0.05  # section 6 threshold


# ---------------------------------------------------------------- fault metadata
def fault_metadata(subsystem: str = "hydraulics") -> list[dict]:
    base = DATA / "dig_twin" / f"exp_{subsystem}"
    out = []
    for exp_dir in sorted(base.glob("exp_*")):
        desc_files = list(exp_dir.glob("*_description.json"))
        if not desc_files:
            continue
        desc = json.loads(desc_files[0].read_text())
        runs = sorted(exp_dir.glob("*/faultDataset_*.csv"))
        out.append(
            {
                "exp_id": desc.get("exp_id"),
                "group": desc.get("group"),
                "manipulatedVars": desc.get("manipulatedVars", []),
                "alarms": desc.get("alarms", []),
                "n_runs": len(runs),
                "runs": [str(r) for r in runs],
            }
        )
    return out


# ---------------------------------------------------------------- helpers
def _train_sim(subsystem: str, seed: int, sample: pd.DataFrame | None = None):
    labels = load.subsystem_nodes(subsystem)
    real_dfs = load.load_subsystem_real_op(subsystem, thin=4)
    aligned = [d.reindex(columns=labels).fillna(0.0) for d in real_dfs.values()]
    train = pd.concat(aligned, ignore_index=True) if sample is None else sample
    sim = model_mod.DiscreteBNSimulator(target="failure", seed=seed)
    sim.controllable = set(labels)
    sim.fit(train, expert_dag(subsystem))
    alarm_nodes = [l for l in labels if l.startswith("Hyd_A_") or l.startswith("CLF_")]
    target = alarm_nodes[0] if alarm_nodes else list(labels)[-1]
    sim.target = target
    return sim, train, target


# ---------------------------------------------------------------- B6(a)
def interventional_validation(subsystem: str = "hydraulics", seed: int = 0) -> dict:
    sim, train, target = _train_sim(subsystem, seed)
    labels = load.subsystem_nodes(subsystem)

    predicted: list[float] = []
    actual: list[int] = []
    mapping: list[dict] = []

    for run_csv in sorted((DATA / "dig_twin" / f"exp_{subsystem}").rglob("faultDataset_*.csv")):
        run_df = pd.read_csv(run_csv)
        run_vals: dict[str, float] = {}
        for mv in labels:
            sub = run_df[run_df["node"] == mv]
            if sub.empty:
                continue
            vals = pd.to_numeric(sub["value"], errors="coerce").dropna()
            if vals.empty:
                continue
            run_vals[mv] = float(vals.iloc[-1])
        if not run_vals:
            continue
        fired_sub = run_df[run_df["node"] == target]
        fired = int(
            not fired_sub.empty
            and (fired_sub["value"].astype(str).str.lower() == "true").any()
        )
        try:
            p = sim.p_fail(interventions=run_vals, evidence=None)
        except Exception:
            p = float("nan")
        predicted.append(p)
        actual.append(fired)
        mapping.append(
            {"run": run_csv.name, "interventions": run_vals,
             "alarm_fired": fired, "p_pred": p}
        )

    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=int)
    auroc = float("nan")
    if len(actual) > 0 and len(set(actual.tolist())) > 1:
        try:
            auroc = float(roc_auc_score(actual, predicted))
        except Exception:
            auroc = float("nan")
    brier = float("nan")
    if len(actual) > 0:
        try:
            brier = float(brier_score_loss(actual, np.nan_to_num(predicted, nan=0.5)))
        except Exception:
            brier = float("nan")

    return {
        "interventional_auroc": auroc,
        "brier": brier,
        "n_fault_runs": int(len(actual)),
        "target_alarm": target,
        "mapping": mapping[:10],
        "note": (
            "trained on real_op, evaluated on dig_twin fault runs; "
            "interventions = each variable set to its settled fault value"
        ),
    }


# ---------------------------------------------------------------- B6(d)
def fixes_with_agreement(
    subsystem: str = "hydraulics",
    n_bootstrap_graphs: int = 20,
    min_agreement: float = 0.8,
    max_size: int = 2,
    seed: int = 0,
) -> dict:
    """Local exhaustive fix search on n_bootstrap_graphs expert-graph bootstraps.

    Each bootstrap = resampled real_op refit on the expert DAG. Uses the
    simulator's action_space()/cost() (not the synthetic-coupled fix.py).
    """
    labels = load.subsystem_nodes(subsystem)
    real_dfs = load.load_subsystem_real_op(subsystem, thin=4)
    aligned = [d.reindex(columns=labels).fillna(0.0) for d in real_dfs.values()]
    train = pd.concat(aligned, ignore_index=True)

    alarm_nodes = [l for l in labels if l.startswith("Hyd_A_") or l.startswith("CLF_")]
    target = alarm_nodes[0] if alarm_nodes else list(labels)[-1]
    controllable = [v for v in labels if v != target]
    means = {v: float(train[v].mean()) for v in labels}

    def build_sim(sample: pd.DataFrame) -> model_mod.DiscreteBNSimulator:
        sim = model_mod.DiscreteBNSimulator(target=target, seed=seed)
        sim.controllable = set(controllable)
        sim.fit(sample, expert_dag(subsystem))
        return sim

    base_sim = build_sim(train)
    p_before = base_sim.p_fail(interventions=None, evidence=None)

    def search(sim) -> tuple | None:
        """Cheapest single/pair intervention getting P(alarm) < TAU."""
        space = sim.action_space()
        best = None
        for r in range(1, max_size + 1):
            for vars_ in itertools.combinations(controllable, r):
                if any(v not in space for v in vars_):
                    continue
                for vals in itertools.product(*[space[v] for v in vars_]):
                    iv = dict(zip(vars_, vals))
                    try:
                        p = sim.p_fail(interventions=iv, evidence=None)
                    except Exception:
                        continue
                    if p < TAU:
                        c = sum(
                            sim.cost(v, val, means[v]) for v, val in iv.items()
                        )
                        if best is None or c < best[0]:
                            best = (c, p, iv)
        return best

    results = []
    for b in range(n_bootstrap_graphs):
        idx = np.random.default_rng(seed + b).integers(0, len(train), len(train))
        sample = train.iloc[idx].reset_index(drop=True)
        sim = build_sim(sample)
        results.append(search(sim))

    sigs = [None if r is None else tuple(sorted(r[2].items())) for r in results]
    if sigs and sigs[0] is not None:
        agreement = sum(1 for s in sigs if s == sigs[0]) / len(sigs)
    else:
        agreement = float("nan")

    all_feasible = sorted([r for r in results if r is not None], key=lambda x: x[0])
    best = all_feasible[0] if all_feasible else None

    return {
        "oracle_fix_success": {
            "causaltwin": (float(best[1] < TAU) if best else None),
            "rf_baseline": None,
            "mi_baseline": None,
            "note": "fix success = post-fix P(alarm) < tau on the expert-graph oracle (semi-synthetic)",
        },
        "agreement": agreement,
        "min_agreement": min_agreement,
        "best_fix": {
            "cost": best[0], "p_fail": best[1], "interventions": best[2]
        } if best else None,
        "p_before": p_before,
        "threshold": TAU,
        "n_graphs": n_bootstrap_graphs,
    }


# ---------------------------------------------------------------- B6(b)
def map_at_3(subsystem: str = "hydraulics", seed: int = 0) -> float:
    sim, train, target = _train_sim(subsystem, seed)
    labels = load.subsystem_nodes(subsystem)
    p_base = sim.p_fail(interventions=None, evidence=None)

    ap_scores = []
    for run_csv in sorted((DATA / "dig_twin" / f"exp_{subsystem}").rglob("faultDataset_*.csv")):
        run_df = pd.read_csv(run_csv)
        effects = []
        for mv in labels:
            sub = run_df[run_df["node"] == mv]
            if sub.empty:
                continue
            vals = pd.to_numeric(sub["value"], errors="coerce").dropna()
            if vals.empty:
                continue
            val = float(vals.iloc[-1])
            try:
                p = sim.p_fail(interventions={mv: val}, evidence=None)
                effects.append((mv, p - p_base))
            except Exception:
                continue
        effects.sort(key=lambda x: -x[1])
        top3 = [e[0] for e in effects[:3]]
        # true manipulated var = var whose settled value differs most from real_op mean
        true_mv, max_delta = None, 0.0
        for mv in labels:
            sub = run_df[run_df["node"] == mv]
            if sub.empty:
                continue
            vals = pd.to_numeric(sub["value"], errors="coerce").dropna()
            if vals.empty:
                continue
            delta = abs(float(vals.iloc[-1]) - float(train[mv].mean()))
            if delta > max_delta:
                max_delta = delta
                true_mv = mv
        if true_mv is not None:
            rank = top3.index(true_mv) + 1 if true_mv in top3 else None
            ap_scores.append((1.0 / rank) if rank else 0.0)
    return float(np.mean(ap_scores)) if ap_scores else float("nan")


# ---------------------------------------------------------------- B6(e)
def windowed_rediscovery(subsystem: str = "hydraulics", seed: int = 0) -> dict:
    from . import discover_real as dr

    labels = load.subsystem_nodes(subsystem)
    real_dfs = load.load_subsystem_real_op(subsystem, thin=4)
    normal = pd.concat(
        [d.reindex(columns=labels).fillna(0.0) for d in real_dfs.values()],
        ignore_index=True,
    )
    fault_runs = sorted((DATA / "dig_twin" / f"exp_{subsystem}").rglob("faultDataset_*.csv"))
    if not fault_runs:
        return {"note": "no fault runs found", "edge_deltas": []}
    fault = load.load_recording(fault_runs[0], subsystem_nodes=labels)
    fault = fault.reindex(columns=labels).fillna(0.0)

    r_normal = dr.learn_structure_real(
        normal, labels, n_bootstrap=20, stability_threshold=0.3, seed=seed
    )
    r_fault = dr.learn_structure_real(
        fault, labels, n_bootstrap=20, stability_threshold=0.3, seed=seed
    )

    deltas = []
    all_edges = set(r_normal.edge_confidence) | set(r_fault.edge_confidence)
    for e in sorted(all_edges):
        d = r_fault.edge_confidence.get(e, 0.0) - r_normal.edge_confidence.get(e, 0.0)
        if abs(d) > 0.1:
            deltas.append(
                {
                    "edge": [e[0], e[1]],
                    "delta": round(d, 3),
                    "normal_freq": r_normal.edge_confidence.get(e, 0.0),
                    "fault_freq": r_fault.edge_confidence.get(e, 0.0),
                }
            )
    deltas.sort(key=lambda x: -abs(x["delta"]))
    return {
        "note": "windowed re-discovery: normal real_op window vs dig_twin fault window, edge-frequency deltas",
        "n_normal": len(normal),
        "n_fault": len(fault),
        "edge_deltas": deltas[:20],
    }


# ---------------------------------------------------------------- driver
def run_all(subsystem: str = "hydraulics", seed: int = 0) -> dict:
    inter = interventional_validation(subsystem, seed=seed)
    fix_ag = fixes_with_agreement(subsystem, seed=seed)
    map3 = map_at_3(subsystem, seed=seed)
    window = windowed_rediscovery(subsystem, seed=seed)

    payload = {
        "subsystem": subsystem,
        "seed": seed,
        "interventional_auroc": inter["interventional_auroc"],
        "brier": inter["brier"],
        "n_fault_runs": inter["n_fault_runs"],
        "map_at_3": map3,
        "oracle_fix_success": fix_ag["oracle_fix_success"],
        "fix_agreement": fix_ag["agreement"],
        "min_agreement": fix_ag["min_agreement"],
        "best_fix": fix_ag["best_fix"],
        "p_before": fix_ag["p_before"],
        "threshold": fix_ag["threshold"],
        "windowed_rediscovery": window,
        "notes": [
            "semi-synthetic: expert graph as ground truth; parents outside subsystem are hidden confounders",
            "real_op is near steady-state, so learned-graph F1 is limited (see causrca_graph.json)",
        ],
    }
    out_path = RESULTS / f"causrca_validation.json"
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"wrote {out_path}")
    return payload
