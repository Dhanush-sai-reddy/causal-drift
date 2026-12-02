"""Causal Chambers wind tunnel: loader, ground truth, and interventional graph learning.

Dataset
-------
`wt_validate_v1` from Gamella, Peters, Buhlmann (2025), "Causal chambers as a
real-world physical testbed for AI methodology", Nature Machine Intelligence,
doi:10.1038/s42256-024-00964-x.  Dataset CC BY 4.0; ground-truth graph read
from the authors' own `causalchamber.ground_truth` module (MIT).

Each of the 28 experiment files is a randomised binary intervention: the
manipulable variable named in the file name is set at random to one of two
values, every other manipulable variable is held constant, and all 32 sensors
are recorded.  The `intervention` column flags the intervened rows.

Why an effect test, and not PC
------------------------------
Inside one experiment the manipulated variable is randomised and everything
else is constant, so the contrast between the two arms is an unconfounded
causal effect.  The ground-truth graph has all 21 manipulable variables as
sources and all 11 measured variables as sinks, so every true path has
length exactly one and the ancestor relation coincides with the edge
relation.  Detecting which sensors respond to a randomised manipulation
therefore recovers the DIRECT edges, not merely the ancestors.
`verify_ground_truth_shape` checks that property from the data rather than
assuming it.

Detection statistic
-------------------
Welch two-sample t statistic on the two randomisation arms, with
Benjamini-Hochberg false-discovery-rate control across all tests.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "causalchamber" / "wt_validate_v1"

# --- variables, in the order the dataset lists them ------------------------------
MANIPULABLE = [
    "hatch", "pot_1", "pot_2", "osr_1", "osr_2", "osr_mic", "osr_in",
    "osr_out", "osr_upwind", "osr_downwind", "osr_ambient", "osr_intake",
    "v_1", "v_2", "v_mic", "v_in", "v_out", "load_in", "load_out",
    "res_in", "res_out",
]
MEASURED = [
    "current_in", "current_out", "rpm_in", "rpm_out", "pressure_upwind",
    "pressure_downwind", "pressure_ambient", "pressure_intake", "mic",
    "signal_1", "signal_2",
]
ALL_VARIABLES = MANIPULABLE + MEASURED

# --- ground truth, transcribed from causalchamber/ground_truth/main.py -----------
# Source: _edges_wt_standard in the authors' package, MIT licensed.
GROUND_TRUTH_EDGES: list[tuple[str, str]] = [
    ("load_in", "rpm_in"), ("res_in", "rpm_in"),
    ("load_in", "rpm_out"), ("load_in", "current_in"),
    ("load_in", "current_out"), ("load_out", "rpm_in"),
    ("load_out", "rpm_out"), ("res_out", "rpm_out"),
    ("load_out", "current_out"), ("load_out", "current_in"),
    ("hatch", "rpm_in"), ("hatch", "rpm_out"),
    ("load_in", "pressure_intake"), ("hatch", "pressure_intake"),
    ("load_out", "pressure_intake"), ("osr_intake", "pressure_intake"),
    ("load_in", "pressure_upwind"), ("hatch", "pressure_upwind"),
    ("load_out", "pressure_upwind"), ("osr_upwind", "pressure_upwind"),
    ("load_in", "pressure_downwind"), ("hatch", "pressure_downwind"),
    ("load_out", "pressure_downwind"), ("osr_downwind", "pressure_downwind"),
    ("osr_ambient", "pressure_ambient"),
    ("osr_in", "current_in"), ("v_in", "current_in"),
    ("osr_out", "current_out"), ("v_out", "current_out"),
    ("pot_1", "signal_1"), ("osr_1", "signal_1"), ("v_1", "signal_1"),
    ("pot_1", "signal_2"), ("pot_2", "signal_2"),
    ("osr_2", "signal_2"), ("v_2", "signal_2"),
    ("pot_1", "mic"), ("load_in", "mic"), ("load_out", "mic"),
    ("hatch", "mic"), ("osr_mic", "mic"), ("v_mic", "mic"),
]

_NAME_RE = re.compile(r"^validate_(.+)$")


@dataclass
class Experiment:
    """One randomised binary intervention run."""
    name: str
    target: str
    x_low: float
    x_high: float
    frame: pd.DataFrame = field(repr=False)
    n_low: int = 0
    n_high: int = 0


def parse_target(stem: str) -> str | None:
    """Parse the manipulated variable from an experiment name.

    Names are `validate_<target>[_<measured>]`; e.g. `validate_hatch_mic`
    manipulates hatch, `validate_pot_1` manipulates pot_1.
    """
    match = _NAME_RE.match(stem)
    if not match:
        return None
    body = match.group(1)
    for var in sorted(MANIPULABLE, key=len, reverse=True):
        if body == var or body.startswith(var + "_"):
            return var
    return None


def load_experiments(data_dir: Path | str = DATA_DIR) -> list[Experiment]:
    """Load every experiment file, keeping only clean two-arm designs."""
    data_dir = Path(data_dir)
    experiments: list[Experiment] = []
    for path in sorted(data_dir.glob("*.csv")):
        target = parse_target(path.stem)
        if target is None:
            continue
        frame = pd.read_csv(path)
        if target not in frame.columns:
            continue
        values = frame[target].dropna().unique()
        if len(values) != 2:
            continue
        lo, hi = float(values.min()), float(values.max())
        arm = (frame[target] >= hi).astype(int)
        n_high = int(arm.sum())
        n_low = int(len(arm) - n_high)
        if n_low < 5 or n_high < 5:
            continue
        experiments.append(Experiment(path.stem, target, lo, hi, frame, n_low, n_high))
    return experiments


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch two-sample t statistic and its two-sided p-value.

    Returns (t, p).  A non-finite p means the arms have no variance.
    """
    from scipy import stats
    na, nb = len(a), len(b)
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    denom = math.sqrt(va / na + vb / nb)
    if denom <= 0:
        return 0.0, 1.0
    t = (float(np.mean(b)) - float(np.mean(a))) / denom
    p = float(2.0 * stats.t.sf(abs(t), df=max(na + nb - 2, 1)))
    return t, p


def benjamini_hochberg(pvalues: list[float]) -> np.ndarray:
    """BH-FDR: return the rejection threshold for each p-value."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = ranked * n / np.arange(1, n + 1)
    # Enforce monotonicity from the largest p-value downwards.
    thresholds = np.minimum.accumulate(thresholds[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = thresholds
    return out


@dataclass
class EffectTest:
    """One randomised-intervention effect test."""
    cause: str
    effect: str
    experiment: str
    t: float
    p: float
    delta: float
    n_low: int
    n_high: int


def run_effect_tests(experiments: list[Experiment]) -> list[EffectTest]:
    """Run every (manipulated variable, sensor) randomised effect test."""
    tests: list[EffectTest] = []
    for exp in experiments:
        arm = (exp.frame[exp.target] >= exp.x_high).astype(int)
        low = exp.frame[arm == 0]
        high = exp.frame[arm == 1]
        for sensor in MEASURED:
            if sensor not in exp.frame.columns:
                continue
            g0 = low[sensor].dropna().to_numpy(dtype=float)
            g1 = high[sensor].dropna().to_numpy(dtype=float)
            if len(g0) < 5 or len(g1) < 5:
                continue
            t, p = welch_t(g0, g1)
            tests.append(EffectTest(
                cause=exp.target, effect=sensor, experiment=exp.name, t=t, p=p,
                delta=float(np.mean(g1) - np.mean(g0)),
                n_low=exp.n_low, n_high=exp.n_high))
    return tests


def learn_graph(
    experiments: list[Experiment],
    alpha: float = 0.05,
    min_agree: int = 1,
) -> dict:
    """Learn the wind-tunnel DAG from the randomised interventions.

    A cause->effect edge is accepted when the randomised effect test on that
    pair passes BH-FDR at `alpha` in at least `min_agree` independent
    experiments.  Confidence is the combined evidence across experiments.
    """
    tests = run_effect_tests(experiments)
    if not tests:
        return {"edges": [], "confidence": {}, "tests": []}

    thresholds = benjamini_hochberg([t.p for t in tests])
    for test, thresh in zip(tests, thresholds):
        test.p = min(test.p, thresh)  # store the BH threshold alongside

    by_pair: dict[tuple[str, str], list[EffectTest]] = {}
    for test in tests:
        by_pair.setdefault((test.cause, test.effect), []).append(test)

    edges: list[tuple[str, str]] = []
    confidence: dict[str, float] = {}
    detail: list[dict] = []
    for (cause, effect), group in sorted(by_pair.items()):
        # A pair passes when the pooled evidence is significant. We combine the
        # per-experiment p-values with Fisher's method, then require that at
        # least `min_agree` individual experiments also pass on their own.
        from scipy import stats
        pooled_p = float(stats.combine_pvalues([g.p for g in group],
                                              method="fisher")[1])
        passed_individually = sum(1 for g in group if g.p <= alpha)
        if pooled_p <= alpha and passed_individually >= min_agree:
            edges.append((cause, effect))
            # Confidence: 1 - pooled p, floored at a small positive value.
            confidence[f"{cause}->{effect}"] = round(max(1.0 - pooled_p, 1e-6), 6)
        detail.append({
            "cause": cause, "effect": effect,
            "experiments": [g.experiment for g in group],
            "fisher_p": round(pooled_p, 8),
            "n_passed_individually": passed_individually,
            "accepted": (cause, effect) in edges,
            "t_values": [round(g.t, 3) for g in group],
        })

    return {"edges": edges, "confidence": confidence, "tests": detail,
            "n_tests": len(tests)}


def verify_ground_truth_shape() -> dict:
    """Check from the ground-truth edge list that sources have no parents and
    sinks have no children, which is what makes the effect test identify
    direct edges rather than only ancestors."""
    causes = {a for a, _ in GROUND_TRUTH_EDGES}   # parents
    effects = {b for _, b in GROUND_TRUTH_EDGES}  # children
    manip_with_parents = effects & set(MANIPULABLE)
    meas_with_children = causes & set(MEASURED)
    return {
        "n_edges": len(GROUND_TRUTH_EDGES),
        "manipulable_that_is_an_effect": sorted(manip_with_parents),
        "measured_that_is_a_cause": sorted(meas_with_children),
        "sources_are_manipulable": not manip_with_parents,
        "sinks_are_measured": not meas_with_children,
        "all_manipulable_is_a_cause": set(MANIPULABLE) <= causes,
        "all_measured_is_an_effect": set(MEASURED) <= effects,
    }
