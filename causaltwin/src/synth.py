"""Synthetic pump: a structural causal model whose true rules we wrote ourselves.

Why this exists: the causRCA data lets us score graph recovery against an expert
graph, but it cannot prove that a *fix* works -- we cannot re-run a CNC lathe with
"speed lowered by 7%". The synthetic machine can: we keep the exogenous noise of
every row, so a counterfactual is a deterministic recomputation from that same
noise.

Standardised structural equations (noise terms are independent N(0, sigma)):

    load      = N(0, 1)                              # uncontrollable root
    speed     = 0.5*load + N(0, 0.8)                # controllable
    valve     = N(0, 1)                              # controllable
    temp      = 0.9*load + 0.4*speed + N(0, 0.5)    # DECOY: correlates with failure, no path to it
    vibration = 0.8*speed + 0.5*load + N(0, 0.5)    # true cause
    pressure  = 0.7*valve - 0.3*speed + N(0, 0.5)   # true cause
    fan_rpm   = 0.8*temp + N(0, 0.5)                # controllable DECOY: descendant of temp, sink
    stress    = 1.0*vibration + 0.9*pressure + N(0, 0.3)
    failure   = 1 if stress + N(0, 0.3) > threshold else 0

Physical units: x = baseline + scale * z, so z is in units of the +/- scale band.
The cost model therefore uses range_i = 1.0 (standardised) for every variable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import networkx as nx
import numpy as np
import pandas as pd

DEFAULT_SEED: Final[int] = 0

# Calibrated so the failure rate is about 6.5 percent (see calibrate_threshold).
# calibrate_threshold(n=200_000, seed=12345) -> 2.031715; verified rate on the
# 10k seed-0 sample is 6.44 percent.
FAILURE_THRESHOLD: Final[float] = 2.031715

# Order matters: topological order of the standardised equations.
ORDER: Final[tuple[str, ...]] = (
    "load",
    "speed",
    "valve",
    "temp",
    "vibration",
    "pressure",
    "fan_rpm",
    "stress",
)

CONTINUOUS_VARS: Final[tuple[str, ...]] = ORDER
FAILURE_VAR: Final[str] = "failure"
ALL_VARS: Final[tuple[str, ...]] = ORDER + (FAILURE_VAR,)


@dataclass(frozen=True)
class VarSpec:
    """Physical mapping and role of one variable."""

    baseline: float
    scale: float
    unit: str
    controllable: bool
    role: str  # "root" | "normal" | "decoy" | "target"


# Decoy roles are metadata for the demo and for tests only. Nothing in the fix
# engine reads them -- exclusion of decoys must come from the learned graph.
SPECS: Final[dict[str, VarSpec]] = {
    "load": VarSpec(100.0, 20.0, "%", False, "root"),
    "speed": VarSpec(1500.0, 100.0, "rpm", True, "normal"),
    "valve": VarSpec(50.0, 10.0, "%", True, "normal"),
    "temp": VarSpec(70.0, 5.0, "C", False, "decoy"),
    "vibration": VarSpec(4.0, 1.0, "mm/s", False, "normal"),
    "pressure": VarSpec(5.0, 1.0, "bar", False, "normal"),
    "fan_rpm": VarSpec(2000.0, 200.0, "rpm", True, "decoy"),
    "stress": VarSpec(50.0, 10.0, "index", False, "normal"),
    "failure": VarSpec(0.0, 1.0, "", False, "target"),
}

CONTROLLABLE: Final[frozenset[str]] = frozenset(
    v for v, s in SPECS.items() if s.controllable
)

# The true causal edges, as (parent, child) pairs.
TRUE_EDGES: Final[tuple[tuple[str, str], ...]] = (
    ("load", "speed"),
    ("load", "temp"),
    ("speed", "temp"),
    ("speed", "vibration"),
    ("load", "vibration"),
    ("valve", "pressure"),
    ("speed", "pressure"),
    ("temp", "fan_rpm"),
    ("vibration", "stress"),
    ("pressure", "stress"),
    ("stress", "failure"),
)


def true_dag() -> nx.DiGraph:
    """The ground-truth causal graph, including the binary failure node."""
    g = nx.DiGraph()
    for v in ALL_VARS:
        g.add_node(v, **SPECS[v].__dict__)
    g.add_edges_from(TRUE_EDGES)
    return g


def to_physical(z: np.ndarray) -> np.ndarray:
    """Standardised values -> physical units, column by column."""
    out = np.empty_like(z, dtype=float)
    for i, v in enumerate(ORDER):
        spec = SPECS[v]
        out[:, i] = spec.baseline + spec.scale * z[:, i]
    return out


def to_standardised(x: np.ndarray) -> np.ndarray:
    """Physical units -> standardised values."""
    out = np.empty_like(x, dtype=float)
    for i, v in enumerate(ORDER):
        spec = SPECS[v]
        out[:, i] = (x[:, i] - spec.baseline) / spec.scale
    return out


def _sample_standardised(
    n: int, seed: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Sample the SCM. Returns (standardised matrix, exogenous noise per equation)."""
    rng = np.random.default_rng(seed)
    idx = {v: i for i, v in enumerate(ORDER)}
    z = np.zeros((n, len(ORDER)), dtype=float)
    noise: dict[str, np.ndarray] = {}

    e = rng.normal(0.0, 1.0, n)
    z[:, idx["load"]] = e
    noise["load"] = e

    e = rng.normal(0.0, 0.8, n)
    z[:, idx["speed"]] = 0.5 * z[:, idx["load"]] + e
    noise["speed"] = e

    e = rng.normal(0.0, 1.0, n)
    z[:, idx["valve"]] = e
    noise["valve"] = e

    e = rng.normal(0.0, 0.5, n)
    z[:, idx["temp"]] = (
        0.9 * z[:, idx["load"]] + 0.4 * z[:, idx["speed"]] + e
    )
    noise["temp"] = e

    e = rng.normal(0.0, 0.5, n)
    z[:, idx["vibration"]] = (
        0.8 * z[:, idx["speed"]] + 0.5 * z[:, idx["load"]] + e
    )
    noise["vibration"] = e

    e = rng.normal(0.0, 0.5, n)
    z[:, idx["pressure"]] = (
        0.7 * z[:, idx["valve"]] - 0.3 * z[:, idx["speed"]] + e
    )
    noise["pressure"] = e

    e = rng.normal(0.0, 0.5, n)
    z[:, idx["fan_rpm"]] = 0.8 * z[:, idx["temp"]] + e
    noise["fan_rpm"] = e

    e = rng.normal(0.0, 0.3, n)
    z[:, idx["stress"]] = (
        1.0 * z[:, idx["vibration"]] + 0.9 * z[:, idx["pressure"]] + e
    )
    noise["stress"] = e

    e = rng.normal(0.0, 0.3, n)
    noise["failure"] = e
    return z, noise


def sample(
    n: int = 10_000, seed: int = DEFAULT_SEED
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Sample the machine.

    Returns:
        frame: physical-unit values with a boolean `failure` column.
        noise: the exogenous noise of each equation, so a true counterfactual can
            be recomputed from exactly the same noise.
    """
    z, noise = _sample_standardised(n, seed)
    phys = to_physical(z)
    frame = pd.DataFrame(phys, columns=list(ORDER))
    fail = (z[:, ORDER.index("stress")] + noise["failure"] > FAILURE_THRESHOLD).astype(int)
    frame[FAILURE_VAR] = fail
    return frame, noise


def recompute(
    noise: dict[str, np.ndarray],
    interventions: dict[str, float],
    threshold: float = FAILURE_THRESHOLD,
) -> np.ndarray:
    """TRUE counterfactual: recompute the SCM from fixed noise under do(...).

    `interventions` maps a variable name to its new *standardised* value.
    The intervened node is cut from its parents; every descendant is recomputed
    from the same exogenous noise.

    `noise` may hold full arrays (one entry per sampled row) or single scalars
    (one row). The return value follows the same shape: an array when the noise
    was an array, a bool when the noise was a scalar.

    Returns the boolean failure vector (or a single bool for scalar noise).
    """
    scalar = np.ndim(noise["load"]) == 0
    if scalar:
        noise = {k: np.array([v], dtype=float) for k, v in noise.items()}
    n = len(noise["load"])
    idx = {v: i for i, v in enumerate(ORDER)}
    for var in interventions:
        if var not in idx:
            raise KeyError(f"unknown variable {var!r}")
    z = np.zeros((n, len(ORDER)), dtype=float)

    # Topological propagation: an intervened node is fixed (cut from its parents);
    # every descendant is recomputed from the intervened value down the graph.
    for v in ORDER:
        if v in interventions:
            z[:, idx[v]] = float(interventions[v])
            continue
        if v == "load":
            z[:, idx[v]] = noise["load"]
        elif v == "speed":
            z[:, idx[v]] = 0.5 * z[:, idx["load"]] + noise["speed"]
        elif v == "valve":
            z[:, idx[v]] = noise["valve"]
        elif v == "temp":
            z[:, idx[v]] = (
                0.9 * z[:, idx["load"]] + 0.4 * z[:, idx["speed"]] + noise["temp"]
            )
        elif v == "vibration":
            z[:, idx[v]] = (
                0.8 * z[:, idx["speed"]] + 0.5 * z[:, idx["load"]] + noise["vibration"]
            )
        elif v == "pressure":
            z[:, idx[v]] = (
                0.7 * z[:, idx["valve"]] - 0.3 * z[:, idx["speed"]] + noise["pressure"]
            )
        elif v == "fan_rpm":
            z[:, idx[v]] = 0.8 * z[:, idx["temp"]] + noise["fan_rpm"]
        elif v == "stress":
            z[:, idx[v]] = (
                1.0 * z[:, idx["vibration"]] + 0.9 * z[:, idx["pressure"]] + noise["stress"]
            )

    fail = z[:, idx["stress"]] + noise["failure"] > threshold
    if n == 1 and np.ndim(noise["load"]) == 0:
        return bool(fail[0])
    return fail


def physical_change(var: str, current: float, pct: float) -> float:
    """Apply a percentage change to a physical value, return the new physical value."""
    return current * (1.0 + pct / 100.0)


def standardised_change(var: str, current_std: float, pct: float) -> float:
    """Apply a percentage change in physical units, return the new standardised value.

    The percentage applies to the physical value, so the standardised shift
    depends on the baseline, not on the current row.
    """
    spec = SPECS[var]
    current_phys = spec.baseline + spec.scale * current_std
    new_phys = physical_change(var, current_phys, pct)
    return (new_phys - spec.baseline) / spec.scale


def calibrate_threshold(
    n: int = 200_000, seed: int = 12345, target_rate: float = 0.065
) -> float:
    """Find the stress threshold that yields approximately `target_rate` failures."""
    z, noise = _sample_standardised(n, seed)
    stress = z[:, ORDER.index("stress")] + noise["failure"]
    quantile = 1.0 - target_rate
    return float(np.quantile(stress, quantile))


def describe(var: str) -> str:
    """Human-readable physical description of a variable."""
    s = SPECS[var]
    role = {"root": "uncontrollable root", "decoy": "decoy", "target": "target"}.get(
        s.role, "normal"
    )
    tag = "controllable" if s.controllable else "not controllable"
    return (
        f"{var} (baseline {s.baseline:g} {s.unit} +/- {s.scale:g}, {tag}, {role})"
    )
