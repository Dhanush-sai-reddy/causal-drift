"""Read the pipeline's result files into one shape the Streamlit app can render.

Every number the UI shows comes from `results/*.json`. Nothing is recomputed
here and nothing is hardcoded, so the UI cannot drift from the pipeline.

Files read:
    results/synth_graph.json      learned + true graph, per-edge confidence
    results/synth_fix.json        three-method fix comparison
    results/synth_demo_case.json  one worked case
    results/synth_summary.json    headline metrics
    results/causrca_graph.json    real-data graph (optional)
    results/causrca_fix.json      real-data fix (optional)
    results/mock/*.json           stand-ins so the UI boots before stream-b lands
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

RESULTS_DIR = os.environ.get(
    "CAUSALTWIN_RESULTS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"),
)


def _load(name: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _load_mock(name: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, "mock", name)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


@dataclass
class GraphView:
    """A graph plus everything the Graph panel needs to draw it."""

    name: str
    nodes: list[str] = field(default_factory=list)
    learned_edges: list[tuple[str, str]] = field(default_factory=list)
    true_edges: list[tuple[str, str]] = field(default_factory=list)
    confidence: dict[tuple[str, str], float] = field(default_factory=dict)
    comments: dict[tuple[str, str], str] = field(default_factory=dict)
    controllable: set[str] = field(default_factory=set)
    decoys: set[str] = field(default_factory=set)
    target: str = "failure"
    metrics: dict[str, Any] = field(default_factory=dict)
    is_mock: bool = False

    def edge_set(self) -> set[tuple[str, str]]:
        return set(self.learned_edges)

    def true_edge_set(self) -> set[tuple[str, str]]:
        return set(self.true_edges)

    def missing_edges(self) -> list[tuple[str, str]]:
        """True edges the learner missed."""
        return sorted(self.true_edge_set() - self.edge_set())

    def extra_edges(self) -> list[tuple[str, str]]:
        """Edges the learner invented."""
        return sorted(self.edge_set() - self.true_edge_set())

    def reversed_edges(self) -> list[tuple[str, str, tuple[str, str]]]:
        """True edges present in the learner with the arrow flipped."""
        out = []
        for u, v in self.true_edges:
            if (v, u) in self.edge_set():
                out.append((u, v, (v, u)))
        return sorted(out)


@dataclass
class FixView:
    """Everything the Fix panel needs."""

    name: str
    best: dict | None = None
    runner_up: dict | None = None
    p_fail_before: float | None = None
    before_ci: tuple[float, float] | None = None
    threshold: float = 0.05
    lever_effect_alone: list[dict] = field(default_factory=list)
    message: str = ""
    candidates_considered: list[str] = field(default_factory=list)
    levers_excluded_as_non_ancestors: list[str] = field(default_factory=list)
    agreement_rate: float | None = None
    is_mock: bool = False


@dataclass
class ScoreboardView:
    """Headline numbers for the Scoreboard panel."""

    name: str
    graph_metrics: dict[str, Any] = field(default_factory=dict)
    fix_summary: dict[str, Any] = field(default_factory=dict)
    lever_usage: dict[str, Any] = field(default_factory=dict)
    n_cases: int = 0
    method: str = ""
    published_baselines: dict[str, Any] = field(default_factory=dict)
    interventional: dict[str, Any] = field(default_factory=dict)
    is_mock: bool = False


def _edges_from(payload: dict, key: str) -> list[tuple[str, str]]:
    out = []
    for e in payload.get(key, []) or []:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            out.append((str(e[0]), str(e[1])))
    return out


def _conf_from(payload: dict) -> dict[tuple[str, str], float]:
    raw = payload.get("edge_confidence", {}) or {}
    out: dict[tuple[str, str], float] = {}
    for k, v in raw.items():
        if "->" in k:
            u, v2 = k.split("->", 1)
            out[(u, v2)] = float(v)
    return out


def load_synthetic_graph() -> GraphView | None:
    payload = _load("synth_graph.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("synth_graph.json")
        is_mock = payload is not None
    if payload is None:
        return None

    learned = payload.get("learned", payload)
    nodes = sorted({n for e in _edges_from(learned, "edges") for n in e})
    for e in _edges_from(payload, "true_edges"):
        nodes = sorted(set(nodes) | set(e))
    if "failure" in (learned.get("failure_parents") or []) or nodes:
        nodes = sorted(set(nodes) | {"failure"})

    # Controllable set and decoys come from the module, not from the JSON.
    controllable: set[str] = set()
    decoys: set[str] = set()
    try:
        from src import synth

        controllable = set(synth.CONTROLLABLE)
        decoys = {v for v, s in synth.SPECS.items() if s.role == "decoy"}
    except Exception:  # noqa: BLE001
        pass

    return GraphView(
        name="Synthetic pump",
        nodes=nodes,
        learned_edges=_edges_from(learned, "edges"),
        true_edges=_edges_from(payload, "true_edges"),
        confidence=_conf_from(learned),
        controllable=controllable,
        decoys=decoys,
        target="failure",
        metrics=payload.get("metrics", {}) or {},
        is_mock=is_mock,
    )


def load_synthetic_fix() -> FixView | None:
    payload = _load("synth_demo_case.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("synth_demo_case.json")
        is_mock = payload is not None
    if payload is None:
        return None
    fix = payload.get("fix", payload)
    return FixView(
        name="Synthetic pump",
        best=fix.get("best"),
        runner_up=fix.get("runner_up"),
        p_fail_before=fix.get("p_fail_before"),
        before_ci=fix.get("before_ci"),
        threshold=float(fix.get("threshold", 0.05)),
        lever_effect_alone=fix.get("lever_effect_alone", []) or [],
        message=fix.get("message", ""),
        candidates_considered=fix.get("candidates_considered", []) or [],
        levers_excluded_as_non_ancestors=fix.get("levers_excluded_as_non_ancestors", []) or [],
        is_mock=is_mock,
    )


def load_synthetic_scoreboard() -> ScoreboardView | None:
    summary = _load("synth_summary.json")
    fix = _load("synth_fix.json")
    is_mock = False
    if summary is None:
        summary = _load_mock("synth_summary.json")
        is_mock = summary is not None
    if summary is None:
        return None
    fix_payload = fix if fix is not None else (_load_mock("synth_fix.json") or {})
    return ScoreboardView(
        name="Synthetic pump",
        graph_metrics=summary.get("graph_metrics", {}) or {},
        fix_summary=fix_payload.get("summary", {}) or {},
        lever_usage=fix_payload.get("lever_usage", {}) or {},
        n_cases=int(fix_payload.get("n_cases", 0) or 0),
        method=fix_payload.get("method", ""),
        is_mock=is_mock,
    )


def load_causrca_graph() -> GraphView | None:
    payload = _load("causrca_graph.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("causrca_graph.json")
        is_mock = payload is not None
    if payload is None:
        return None

    # Read edges from results/causrca_regimes.json (per-subsystem data)
    regimes = _load("causrca_regimes.json")
    hydraulics = regimes.get("subsystems", {}).get("hydraulics", {}) if regimes else {}
    headline_metrics = (
        payload.get("per_subsystem", {})
        .get("hydraulics", {})
        .get("fault_injected_only_dig_twin", {})
    )
    # causrca_graph.json stores metrics directly on this regime object; the
    # `metrics` child belongs to causrca_regimes.json's different schema.

    learned_edges = []
    true_edges = []
    confidence: dict[tuple[str, str], float] = {}
    if hydraulics:
        # fault_injected_only_dig_twin has edges list
        fault_edges = hydraulics.get("regime_ii_fault_injected_only", {}).get("edges", [])
        for e in fault_edges:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                learned_edges.append((str(e[0]), str(e[1])))
        # observational_only_real_op also has edges
        obs_edges = hydraulics.get("observational_only_real_op", {}).get("edges", [])
        for e in obs_edges:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                true_edges.append((str(e[0]), str(e[1])))
    nodes = sorted({n for e in learned_edges for n in e} | {n for e in true_edges for n in e})
    target = hydraulics.get("target_alarm", "failure") if hydraulics else "failure"

    controllable: set[str] = set()
    try:
        from src import load as causrca_load

        g, meta = causrca_load.load_expert_graph()
        controllable = {n for n, m in meta.items() if getattr(m, "io", "") == "input"}
    except Exception:  # noqa: BLE001
        pass

    return GraphView(
        name="causRCA (CNC vertical lathe)",
        nodes=nodes,
        learned_edges=learned_edges,
        true_edges=true_edges,
        confidence=confidence,
        comments={},
        controllable=controllable,
        decoys=set(),
        target=target,
        metrics=headline_metrics or {},
        is_mock=is_mock,
    )


def load_causrca_scoreboard() -> ScoreboardView | None:
    payload = _load("causrca_fix.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("causrca_fix.json")
        is_mock = payload is not None
    if payload is None:
        return None
    return ScoreboardView(
        name="causRCA (CNC vertical lathe)",
        graph_metrics=payload.get("metrics", {}) or {},
        fix_summary=payload.get("summary", {}) or {},
        n_cases=int(payload.get("n_cases", 0) or 0),
        published_baselines=payload.get("published_baselines", {}) or {},
        interventional=payload.get("interventional", {}) or {},
        is_mock=is_mock,
    )


def load_causrca_regimes() -> dict | None:
    """Load the three-regime causRCA graph experiment plus published baselines.

    Reads results/causrca_regimes.json (three regimes per subsystem) and
    results/causrca_graph.json (published PC baseline per subsystem). Never
    hardcodes numbers; everything comes from the result files.

    Returns:
        {
          "subsystems": {
            "hydraulics": {
              "regime_i_observational_only": {...metrics...},
              "regime_ii_fault_injected_only": {...metrics...},
              "regime_iii_published_protocol": {...metrics...},
              "published_pc_adjacency_f1": float | None,
              "beats_published_pc": bool | None,
            },
            ...
          },
          "gate_b_status": str | None,
          "best_directed_f1": float | None,
        }
        or None if no data file exists.
    """
    regimes = _load("causrca_regimes.json")
    graph = _load("causrca_graph.json")
    if regimes is None:
        return None

    subsystems = regimes.get("subsystems", {}) or {}
    out: dict[str, dict] = {}
    for sub, sdata in subsystems.items():
        pub_pc = None
        if graph and "per_subsystem" in graph:
            pb = graph["per_subsystem"].get(sub, {}).get("published_baseline", {})
            pub_pc = pb.get("pc_adjacency_f1")

        r1 = sdata.get("regime_i_observational_only", {}).get("metrics", {}) or {}
        r2 = sdata.get("regime_ii_fault_injected_only", {}).get("metrics", {}) or {}
        r3 = sdata.get("regime_iii_published_protocol", {}).get("metrics", {}) or {}

        out[sub] = {
            "regime_i_observational_only": r1,
            "regime_ii_fault_injected_only": r2,
            "regime_iii_published_protocol": r3,
            "published_pc_adjacency_f1": pub_pc,
            "beats_published_pc": (
                (r2.get("directed_f1") is not None and pub_pc is not None)
                and (r2["directed_f1"] >= pub_pc)
            ),
        }

    return {
        "subsystems": out,
        "gate_b_status": graph.get("gate_b_status") if graph else None,
        "best_directed_f1": graph.get("best_directed_f1") if graph else None,
    }


def load_chamber_graph() -> dict | None:
    """Causal Chambers graph + robustness read straight from chamber_graph.json.

    Returns headline metrics, rule-ablation table, LOO range and null stats,
    plus the learned / true edge lists.
    """
    payload = _load("chamber_graph.json")
    if payload is None:
        return None
    return {
        "name": payload.get("dataset", "Causal Chambers - wind tunnel"),
        "dataset": payload.get("dataset", {}),
        "method": payload.get("method", {}),
        "metrics": payload.get("metrics", {}),
        "ablation_rules": payload.get("ablation_rules", {}),
        "uncertainty": payload.get("uncertainty", {}),
        "ground_truth_shape": payload.get("ground_truth_shape", {}),
        "per_cause": payload.get("per_cause", {}),
        "n_learned_edges": len(payload.get("learned_edges") or []),
        "n_true_edges": len(payload.get("true_edges") or []),
        "n_experiments": len(payload.get("experiments") or []),
        "learned_edges": [tuple(e) for e in (payload.get("learned_edges") or [])],
        "true_edges": [tuple(e) for e in (payload.get("true_edges") or [])],
        "source": payload.get("source", {}),
    }


def load_live_view() -> dict | None:
    """Windowed re-discovery read from causrca_validation.json.

    Compares the edge frequency observed in a normal-production window with
    the edge frequency in a fault window, so a judge can see which edges
    appear only when the machine misbehaves. This is a windowed comparison of
    two recorded windows, not a live monitor.
    """
    payload = _load("causrca_validation.json")
    if payload is None:
        return None
    window = payload.get("windowed_rediscovery") or {}
    deltas = window.get("edge_deltas") or []
    if not deltas:
        return None
    rows = []
    for item in deltas:
        edge = item.get("edge") or []
        rows.append({
            "edge": " -> ".join(str(x) for x in edge),
            "normal_freq": float(item.get("normal_freq", 0.0)),
            "fault_freq": float(item.get("fault_freq", 0.0)),
            "delta": float(item.get("delta", 0.0)),
        })
    return {
        "subsystem": payload.get("subsystem"),
        "target_alarm": payload.get("target_alarm"),
        "n_normal": window.get("n_normal"),
        "n_fault": window.get("n_fault"),
        "note": window.get("note"),
        "rows": rows,
    }


def load_regime_drift() -> dict | None:
    """Descriptive graph drift over the Chambers archive, from regime_drift.json.

    Returns the per-step edge add/remove/sign-flip events with bootstrap
    stability. This is a recorded archive replay, NOT real-time learning.
    """
    payload = _load("regime_drift.json")
    if payload is None or not payload.get("steps"):
        return None
    return payload


def load_chamber_fix() -> dict | None:
    """Causal Chambers fix engine read straight from chamber_fix.json.

    Returns the discovered intervention, cost, SEM prediction, both evaluators'
    predictions on the same proposal, per-lever effect sizes with experimenter
    arm verification, and baselines (correlation / ml_recourse).
    """
    payload = _load("chamber_fix.json")
    if payload is None:
        return None
    return payload


def fix_rows(fix: FixView) -> pd.DataFrame:
    """Per-lever effect table as a DataFrame for st.dataframe."""
    if not fix.lever_effect_alone:
        return pd.DataFrame()
    df = pd.DataFrame(fix.lever_effect_alone)
    cols = [
        "variable",
        "effect",
        "best_p_fail",
        "best_pct",
        "cheapest_pct",
        "no_effect",
        "is_ancestor_of_failure",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df[cols]


def summary_table(board: ScoreboardView) -> pd.DataFrame:
    """Three-method comparison as a DataFrame."""
    rows = []
    for method, s in (board.fix_summary or {}).items():
        rows.append(
            {
                "method": method,
                "n": s.get("n"),
                "success_rate": s.get("success_rate"),
                "ci_low": s.get("ci_low"),
                "ci_high": s.get("ci_high"),
                "mean_cost": s.get("mean_cost"),
            }
        )
    return pd.DataFrame(rows)
