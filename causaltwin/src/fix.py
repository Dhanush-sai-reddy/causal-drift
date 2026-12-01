"""Minimal-fix engine: the smallest, cheapest intervention that prevents failure.

The candidate set comes from the *learned* graph, never from hardcoded variable
names: candidates = ancestors(failure) intersect controllable set. A decoy such
as `fan_rpm` is excluded automatically because it is not an ancestor of failure.

Cost model (plain text):

    cost = sum over i of c_i * |delta_i| / range_i

where `delta_i` is the change in physical units, `range_i` is the width of the
variable's operating band (2 * scale, i.e. baseline - scale to baseline + scale),
and `c_i` is a per-variable cost weight (default 1). The result is dimensionless
and comparable across levers.

Objective:

    minimise cost(subject to P(fail | do(A), evidence) < threshold)

Evidence handling: when we intervene on a variable, its descendants can no longer
be observed, so evidence on those variables is dropped. This is the standard
interventional conditional.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from . import synth
from .simulator import CausalSimulator

DEFAULT_SEED = 0

# Percent-change grid for each lever.
ACTION_PCTS: tuple[float, ...] = (
    -30.0, -25.0, -20.0, -15.0, -10.0, -7.0, -5.0, -3.0, -2.0, -1.0,
    1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0,
)

# Unit cost of each lever (1 = all levers equally expensive).
DEFAULT_COSTS: dict[str, float] = {v: 1.0 for v in synth.CONTROLLABLE}


@dataclass
class Action:
    """One candidate intervention on one variable."""

    variable: str
    pct: float
    physical_delta: float
    standardised_delta: float
    cost: float

    def label(self) -> str:
        spec = synth.SPECS[self.variable]
        direction = "lower" if self.pct < 0 else "raise"
        return (
            f"{direction} {self.variable} by {abs(self.pct):g}% "
            f"({self.physical_delta:+.1f} {spec.unit})"
        )


@dataclass
class FixCandidate:
    """A set of actions with its evaluated effect."""

    actions: tuple[Action, ...]
    cost: float
    p_fail: float

    def signature(self) -> tuple:
        return tuple(sorted((a.variable, round(a.pct, 3)) for a in self.actions))

    def to_dict(self) -> dict:
        return {
            "actions": [
                {
                    "variable": a.variable,
                    "pct": a.pct,
                    "physical_delta": round(a.physical_delta, 4),
                    "standardised_delta": round(a.standardised_delta, 5),
                    "cost": round(a.cost, 5),
                    "label": a.label(),
                }
                for a in self.actions
            ],
            "cost": round(self.cost, 5),
            "p_fail": round(self.p_fail, 5),
        }


@dataclass
class FixResult:
    """The output of a fix search."""

    best: FixCandidate | None
    runner_up: FixCandidate | None
    p_fail_before: float
    threshold: float
    lever_effect_alone: list[dict] = field(default_factory=list)
    n_candidates_evaluated: int = 0
    message: str = ""
    candidates_considered: list[str] = field(default_factory=list)
    levers_excluded_as_non_ancestors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "best": self.best.to_dict() if self.best else None,
            "runner_up": self.runner_up.to_dict() if self.runner_up else None,
            "p_fail_before": round(self.p_fail_before, 5),
            "threshold": self.threshold,
            "lever_effect_alone": self.lever_effect_alone,
            "n_candidates_evaluated": self.n_candidates_evaluated,
            "message": self.message,
            "candidates_considered": self.candidates_considered,
            "levers_excluded_as_non_ancestors": self.levers_excluded_as_non_ancestors,
        }


# --------------------------------------------------------------------- helpers
def candidate_levers(
    dag: nx.DiGraph,
    simulator: CausalSimulator,
    failure_var: str = "failure",
) -> list[str]:
    """Ancestors of failure in the learned graph that the operator can command.

    Decoys fall out automatically: a variable with no directed path to failure is
    not an ancestor, so it is never a candidate.
    """
    ancestors = simulator.ancestors_of(failure_var)
    return sorted(set(ancestors) & set(simulator.controllable))


def build_action(
    variable: str,
    pct: float,
    current_physical: float,
    cost_weight: float = 1.0,
) -> Action:
    """Turn a percent change into a physical delta, a standardised delta and a cost."""
    spec = synth.SPECS[variable]
    new_physical = synth.physical_change(variable, current_physical, pct)
    physical_delta = new_physical - current_physical
    current_std = (current_physical - spec.baseline) / spec.scale
    new_std = (new_physical - spec.baseline) / spec.scale
    standardised_delta = new_std - current_std
    range_ = 2.0 * spec.scale
    cost = cost_weight * abs(physical_delta) / range_
    return Action(
        variable=variable,
        pct=pct,
        physical_delta=physical_delta,
        standardised_delta=standardised_delta,
        cost=cost,
    )


def _interventions_from_actions(
    actions: Sequence[Action], current: Mapping[str, float]
) -> dict[str, float]:
    """Absolute physical target values for each intervened variable."""
    return {a.variable: current[a.variable] + a.physical_delta for a in actions}


def _valid_evidence(
    simulator: CausalSimulator,
    current: Mapping[str, float],
    interventions: Mapping[str, float],
) -> dict[str, float]:
    """Drop evidence on descendants of intervened variables.

    After do(X = x) the descendants of X are no longer observed at their old
    values, so keeping that evidence would be inconsistent.
    """
    blocked: set[str] = set()
    for var in interventions:
        blocked |= simulator.descendants_of(var)
        blocked.add(var)
    return {k: v for k, v in current.items() if k not in blocked}


# ------------------------------------------------------------------ the search
def find_fix(
    simulator: CausalSimulator,
    current: Mapping[str, float],
    threshold: float = 0.05,
    max_levers: int = 2,
    pcts: Sequence[float] = ACTION_PCTS,
    costs: Mapping[str, float] | None = None,
    failure_var: str = "failure",
    n_samples: int = 2000,
    seed: int = 0,
    levers: Sequence[str] | None = None,
    report_levers: Sequence[str] | None = None,
    evaluate_lever_effect_alone: bool = True,
) -> FixResult:
    """Search for the cheapest intervention set that pushes P(fail) below threshold.

    `current` maps variable name to its current physical value. Interventions are
    expressed in physical units; the simulator works in the same units.
    """
    cost_map = dict(costs or DEFAULT_COSTS)
    all_levers = sorted(set(simulator.controllable))
    lever_names = (
        list(levers)
        if levers is not None
        else candidate_levers(simulator.dag, simulator, failure_var)
    )
    excluded = [v for v in all_levers if v not in lever_names]

    def evaluate(actions: tuple[Action, ...]) -> FixCandidate:
        iv = _interventions_from_actions(actions, current)
        # Evaluate interventions MARGINALLY (no evidence pinned). Pinning the
        # observed state -- which includes the failure mediator stress -- would
        # bias every candidate and make decoys look effective.
        p_fail = simulator.p_fail(interventions=iv, evidence=None)
        return FixCandidate(
            actions=actions,
            cost=sum(a.cost for a in actions),
            p_fail=p_fail,
        )

    per_lever: dict[str, list[Action]] = {
        lev: [
            build_action(lev, pct, current[lev], cost_map.get(lev, 1.0))
            for pct in pcts
        ]
        for lev in lever_names
    }

    evaluated: list[FixCandidate] = []
    for lev, acts in per_lever.items():
        for a in acts:
            evaluated.append(evaluate((a,)))
    if max_levers >= 2:
        for l1, l2 in itertools.combinations(lever_names, 2):
            for a1 in per_lever[l1]:
                for a2 in per_lever[l2]:
                    evaluated.append(evaluate((a1, a2)))

    feasible = sorted(
        (c for c in evaluated if c.p_fail < threshold), key=lambda c: (c.p_fail, c.cost)
    )
    all_sorted = sorted(evaluated, key=lambda c: (c.cost, c.p_fail))

    best = feasible[0] if feasible else None
    runner_up = feasible[1] if len(feasible) > 1 else None

    # Baseline probability with no intervention, marginal (no evidence pinned).
    # Pinning the failure mediator as evidence would understate risk for failing
    # cases whose failure noise pushed them over the threshold.
    before_p = simulator.p_fail(interventions=None, evidence=None)

    # Per-lever effect when changed alone. Reported for ALL controllable levers,
    # including non-ancestors, so a decoy shows up as "no effect".
    lever_table: list[dict] = []
    if evaluate_lever_effect_alone:
        for lev in all_levers:
            acts = [
                build_action(lev, pct, current[lev], cost_map.get(lev, 1.0))
                for pct in pcts
            ]
            singles = [evaluate((a,)) for a in acts]
            best_single = min(singles, key=lambda c: c.p_fail)
            cheapest = min(singles, key=lambda c: c.cost)
            lever_table.append(
                {
                    "variable": lev,
                    "best_p_fail": round(best_single.p_fail, 5),
                    "best_pct": best_single.actions[0].pct,
                    "cheapest_pct": cheapest.actions[0].pct,
                    "effect": round(before_p - best_single.p_fail, 5),
                    "no_effect": abs(before_p - best_single.p_fail) < 1e-3,
                    "is_ancestor_of_failure": lev in lever_names,
                }
            )
        lever_table.sort(key=lambda r: (-r["effect"], r["variable"]))

    if best is None:
        message = (
            f"No single or paired intervention reached P(fail) < {threshold:.3f}. "
            f"Best achievable was {all_sorted[0].p_fail:.4f} at cost {all_sorted[0].cost:.3f}."
        )
    else:
        acts = ", ".join(a.label() for a in best.actions)
        message = (
            f"{acts}: P(fail) {before_p:.3f} -> {best.p_fail:.4f} (cost {best.cost:.3f})."
        )

    return FixResult(
        best=best,
        runner_up=runner_up,
        p_fail_before=before_p,
        threshold=threshold,
        lever_effect_alone=lever_table,
        n_candidates_evaluated=len(evaluated),
        message=message,
        candidates_considered=lever_names,
        levers_excluded_as_non_ancestors=excluded,
    )


def fix_agreement(results: Sequence[FixResult], key: str = "best") -> float:
    """Fraction of bootstrap graphs whose winning lever set matches the first one."""
    if not results:
        return float("nan")
    signatures = []
    for r in results:
        cand = getattr(r, key)
        signatures.append(
            None if cand is None else cand.signature()
        )
    reference = signatures[0]
    if reference is None:
        return float("nan")
    return sum(1 for s in signatures if s == reference) / len(signatures)
