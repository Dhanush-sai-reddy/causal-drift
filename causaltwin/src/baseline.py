"""Correlation-based and ML-recourse baselines.

These represent what a system that does *not* do causal inference would
recommend. Both search the same action grid and use the same cost model as the
causal fix engine, so the comparison is about the reasoning, not the search
space.

(a) Correlation baseline: take the controllable variable with the largest
    absolute correlation with failure, move it in the direction that lowers
    that correlation.

(b) ML-recourse baseline: train a gradient-boosted classifier on failure, then
    search the same grid for the controllable change that minimises the model's
    predicted P(fail). This is what a purely predictive system recommends.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from . import synth
from .fix import Action, FixCandidate, build_action
from .simulator import CausalSimulator


@dataclass
class BaselineResult:
    """A baseline's recommendation for one case."""

    method: str
    lever: str | None
    pct: float | None
    cost: float
    p_fail_model: float
    interventions: dict[str, float]
    message: str
    label: str = ""


def correlation_baseline(
    frame: pd.DataFrame,
    current: Mapping[str, float],
    controllable: Sequence[str],
    failure_var: str = "failure",
    pcts: Sequence[float] | None = None,
    costs: Mapping[str, float] | None = None,
    cost_map: Mapping[str, float] | None = None,
) -> BaselineResult:
    """(a) Pick the controllable variable most correlated with failure.

    The direction is the one that reduces the absolute correlation. We then pick
    the percent change in that direction that maximises the correlation drop
    (evaluated on the observed data), which is the most a correlation-only system
    can justify.
    """
    from .fix import ACTION_PCTS

    pcts = list(pcts or ACTION_PCTS)
    y = frame[failure_var].astype(float)
    if y.std() == 0:
        return BaselineResult("correlation", None, None, 0.0, float("nan"), {},
                              "no variance in failure label")

    corrs = {v: float(frame[v].corr(y)) for v in controllable}
    lever = max(corrs, key=lambda v: abs(corrs[v]))
    r0 = corrs[lever]
    # Direction that lowers the absolute correlation with failure.
    direction = -1.0 if r0 > 0 else 1.0

    best_pct, best_r = None, abs(r0)
    for pct in pcts:
        signed = direction * abs(pct)
        new_phys = synth.physical_change(lever, current[lever], signed)
        spec = synth.SPECS[lever]
        col = frame[lever].to_numpy(dtype=float)
        # shift the whole column by the same physical delta and recompute r
        shifted = col + (new_phys - current[lever])
        r = float(np.corrcoef(shifted, y.to_numpy())[0, 1])
        if abs(r) < best_r:
            best_r, best_pct = abs(r), signed

    if best_pct is None:
        return BaselineResult("correlation", lever, None, 0.0, float("nan"), {},
                              f"no improving change for {lever}")

    weight = (cost_map or {}).get(lever, 1.0)
    act = build_action(lever, best_pct, current[lever], weight)
    iv = {lever: current[lever] + act.physical_delta}
    return BaselineResult(
        method="correlation",
        lever=lever,
        pct=best_pct,
        cost=act.cost,
        p_fail_model=float("nan"),
        interventions=iv,
        message=(
            f"Correlation baseline: {lever} has the largest |r| with failure "
            f"({r0:+.3f}); moving it {abs(best_pct):g}% reduces |r| to {best_r:.3f}."
        ),
        label=act.label(),
    )


def ml_recourse_baseline(
    frame: pd.DataFrame,
    current: Mapping[str, float],
    controllable: Sequence[str],
    model=None,
    failure_var: str = "failure",
    pcts: Sequence[float] | None = None,
    cost_map: Mapping[str, float] | None = None,
    seed: int = 0,
) -> BaselineResult:
    """(b) Train a classifier, then minimise its predicted P(fail) over the grid.

    The model sees all variables, so it can find a good *predictive* direction.
    It has no notion of do(), so it happily recommends a decoy.
    """
    from sklearn.ensemble import GradientBoostingClassifier

    from .fix import ACTION_PCTS

    pcts = list(pcts or ACTION_PCTS)
    if model is None:
        model = GradientBoostingClassifier(
            random_state=seed, n_estimators=150, max_depth=3
        )
        model.fit(frame.to_numpy(dtype=float), frame[failure_var].astype(int))
        model.feature_names_ = list(frame.columns)

    base = current.copy()
    best: tuple[float, float, str, float] | None = None  # (p_fail, cost, lever, pct)
    for lever in controllable:
        weight = (cost_map or {}).get(lever, 1.0)
        for pct in pcts:
            act = build_action(lever, pct, base[lever], weight)
            changed = dict(base)
            changed[lever] = base[lever] + act.physical_delta
            # Keep the model's training column order and fill anything the
            # simulator does not track (e.g. the failure column itself).
            features = list(getattr(model, "feature_names_", None) or frame.columns)
            row = pd.DataFrame(
                [{k: changed.get(k, float(frame[k].iloc[0])) for k in features}]
            )
            p = float(model.predict_proba(row.to_numpy(dtype=float))[0, 1])
            key = (p, act.cost, lever, pct)
            if best is None or (key[0], key[1]) < (best[0], best[1]):
                best = key

    if best is None:
        return BaselineResult("ml_recourse", None, None, 0.0, float("nan"), {},
                              "no controllable variable to search")

    p_fail, cost, lever, pct = best
    act = build_action(lever, pct, base[lever], (cost_map or {}).get(lever, 1.0))
    return BaselineResult(
        method="ml_recourse",
        lever=lever,
        pct=pct,
        cost=act.cost,
        p_fail_model=p_fail,
        interventions={lever: base[lever] + act.physical_delta},
        message=(
            f"ML-recourse baseline: the classifier's predicted P(fail) is lowest at "
            f"{act.label()} (model P(fail) {p_fail:.4f})."
        ),
        label=act.label(),
    )


def correlation_baseline_flip(
    frame: pd.DataFrame,
    current: Mapping[str, float],
    controllable: Sequence[str],
    failure_var: str = "failure",
) -> str:
    """Which variable the correlation baseline would pick, as a string."""
    y = frame[failure_var].astype(float)
    corrs = {v: float(frame[v].corr(y)) for v in controllable}
    return max(corrs, key=lambda v: abs(corrs[v]))
