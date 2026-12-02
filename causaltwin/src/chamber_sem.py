"""Structural equation model for a Causal Chambers sensor, with do() support.

The model is a local linear SEM around a reference operating point:

    mu(x) = mu_ref + sum over parents p of  b_p * (x_p - p_ref)
    y     = mu(x) + eps,   eps ~ Normal(0, sigma)

Why this is identifiable from the data
--------------------------------------
Each manipulated variable p is randomised in its own experiment, with every
other manipulated variable held constant.  The slope of the target on p
within that experiment is therefore an unconfounded causal effect, and it is
free of any between-experiment confounding because the comparison is made
inside one experiment.

The reference point anchors the level.  We pick one experiment and one of
its arms; `mu_ref` is the observed target mean in that arm and `p_ref` is
the fixed value each parent had there.

`do(X=x)` sets the intervened parent to x and leaves every other parent at
its reference value.  The prediction is then

    P(target > threshold) = 1 - Phi((threshold - mu) / sigma)

Locality caveat: a slope estimated in another experiment is the local slope
at that experiment's settings for the other parents, not at the reference
settings.  We state that assumption rather than hide it, and
`scripts/run_chamber_fix.py` checks the prediction against real arms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class ParentEffect:
    """The estimated causal effect of one parent on the target."""
    parent: str
    slope: float
    n_experiments: int
    experiments: list[str] = field(default_factory=list)
    x_low: float = 0.0
    x_high: float = 1.0
    p_value: float = 1.0


@dataclass
class TargetSEM:
    """A fitted linear SEM for one sensor."""
    target: str
    parents: list[str]
    effects: dict[str, ParentEffect]
    mu_ref: float
    sigma: float
    reference_experiment: str
    reference_arm: str
    reference_values: dict[str, float]
    n_reference_rows: int = 0

    def mu(self, interventions: dict[str, float] | None = None) -> float:
        """Predicted mean of the target under the given do() interventions."""
        total = self.mu_ref
        for name, effect in self.effects.items():
            ref = self.reference_values.get(name, 0.0)
            value = ref if not interventions else interventions.get(name, ref)
            total += effect.slope * (value - ref)
        return total

    def p_fail(self, interventions: dict[str, float] | None = None,
               threshold: float = 0.0) -> float:
        """P(target > threshold) under the given do() interventions."""
        mu = self.mu(interventions)
        if self.sigma <= 0:
            return 0.0 if mu <= threshold else 1.0
        z = (threshold - mu) / self.sigma
        return float(1.0 - stats.norm.cdf(z))


def within_experiment_slope(x: np.ndarray, y: np.ndarray,
                            x_low: float, x_high: float) -> tuple[float, float]:
    """Slope of y on x from a two-arm randomised contrast, plus its p value.

    The slope is (mean of the high arm - mean of the low arm) divided by the
    gap in x, which is the causal effect per unit of the manipulated value.
    """
    low = x < x_high
    a, b = y[low], y[~low]
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return 0.0, 1.0
    gap = x_high - x_low
    if gap == 0:
        return 0.0, 1.0
    slope = (float(np.mean(b)) - float(np.mean(a))) / gap
    p = float(stats.ks_2samp(a, b).pvalue)
    return slope, p


def fit_target_sem(
    experiments,
    target: str,
    parents: list[str],
    reference_experiment: str,
    reference_arm: str = "high",
) -> TargetSEM:
    """Fit the local linear SEM for `target` given `parents`.

    `reference_experiment` names the experiment whose arm defines the
    operating point.  `reference_arm` is "high" or "low" and says which of
    that experiment's two randomised arms is the current operating point.
    """
    by_name = {e.name: e for e in experiments}

    effects: dict[str, ParentEffect] = {}
    for parent in parents:
        contributing = [e for e in experiments if e.target == parent]
        slopes: list[float] = []
        pvalues: list[float] = []
        used: list[str] = []
        for exp in contributing:
            if target not in exp.frame.columns:
                continue
            x = exp.frame[parent].to_numpy(dtype=float)
            y = exp.frame[target].to_numpy(dtype=float)
            slope, p = within_experiment_slope(x, y, exp.x_low, exp.x_high)
            slopes.append(slope)
            pvalues.append(p)
            used.append(exp.name)
        if not slopes:
            effects[parent] = ParentEffect(parent, 0.0, 0)
            continue
        # Weight by the number of rows in the contrast, so the estimate with
        # the most data dominates.  All contrasts are unconfounded.
        weights = []
        for exp in contributing:
            weights.append(float(exp.n_low * exp.n_high))
        weights = weights[:len(slopes)] or [1.0] * len(slopes)
        wsum = float(sum(weights))
        slope = float(sum(s * w for s, w in zip(slopes, weights)) / wsum)
        # Combined p value across the contributing experiments.
        combined = float(stats.combine_pvalues(pvalues, method="fisher")[1]) \
            if len(pvalues) > 1 else pvalues[0]
        ref = by_name.get(used[0])
        effects[parent] = ParentEffect(
            parent=parent, slope=slope, n_experiments=len(used),
            experiments=used, x_low=ref.x_low if ref else 0.0,
            x_high=ref.x_high if ref else 1.0, p_value=combined)

    # Reference operating point.
    ref_exp = by_name[reference_experiment]
    arm = (ref_exp.frame[ref_exp.target] >= ref_exp.x_high).astype(int)
    mask = arm == (1 if reference_arm == "high" else 0)
    ref_rows = ref_exp.frame[mask]
    mu_ref = float(ref_rows[target].mean())
    # Pooled within-arm noise of the target in the reference experiment.
    spread = []
    for level in (0, 1):
        group = ref_exp.frame[arm == level][target].dropna().to_numpy(float)
        if len(group) > 1:
            spread.append(float(np.var(group, ddof=1)))
    sigma = float(math.sqrt(sum(spread) / len(spread))) if spread else 0.0

    reference_values = {
        p: float(ref_rows[p].iloc[0]) for p in parents if p in ref_rows.columns
    }
    # The reference experiment's own manipulated variable takes the arm value.
    if ref_exp.target in reference_values:
        reference_values[ref_exp.target] = float(
            ref_exp.x_high if reference_arm == "high" else ref_exp.x_low)

    return TargetSEM(
        target=target, parents=list(parents), effects=effects, mu_ref=mu_ref,
        sigma=sigma, reference_experiment=reference_experiment,
        reference_arm=reference_arm, reference_values=reference_values,
        n_reference_rows=int(len(ref_rows)))


def lever_range(effect: ParentEffect) -> float:
    """The manipulable range of a lever, used to normalise intervention cost."""
    return float(abs(effect.x_high - effect.x_low))


def intervention_cost(interventions: dict[str, float], sem: TargetSEM,
                      unit_cost: float = 1.0) -> float:
    """Cost of an intervention set.

    cost = sum over i of c_i * |delta_i| / range_i
    where delta_i is how far lever i was moved from its reference value and
    range_i is the span of values the lever was actually randomised over.
    A lever moved across its whole randomised range costs c_i.
    """
    total = 0.0
    for name, value in interventions.items():
        effect = sem.effects.get(name)
        if effect is None:
            continue
        ref = sem.reference_values.get(name, 0.0)
        span = lever_range(effect)
        if span <= 0:
            continue
        total += unit_cost * abs(value - ref) / span
    return float(total)
