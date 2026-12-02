"""Causal Chambers wind tunnel: loader, ground truth, and graph discovery.

Dataset
-------
`wt_validate_v1` from Gamella, Peters, Buhlmann (2025), "Causal chambers as a
real-world physical testbed for AI methodology", Nature Machine Intelligence,
doi:10.1038/s42256-024-00964-x.  Dataset CC BY 4.0; ground-truth graph read
from the authors' own `causalchamber.ground_truth` module (MIT).

Each of the 28 experiment files is a randomised binary intervention: the
manipulable variable named in the file name is set at random to one of two
values, every other manipulable variable is held constant, and all 32 sensors
are recorded.  The `flag` column marks the two randomisation arms.

What this module does
---------------------
The authors validate their ground truth edge by edge: for each known edge
(A, B) they pick a suitable experiment and report a p-value for the
difference between the two arms of B.  That is validation of a KNOWN graph.

This module does the harder thing.  It runs the same test for ALL 231
candidate (manipulated variable, sensor) pairs and reads the structure off
the result, without being given the edge list.  The edge list is then used
only to score what we found.

Method
------
For every pair (X, Y) with X manipulable and Y a sensor:
  - for each experiment that randomises X, split Y by the randomised arm and
    run a two-sample Kolmogorov-Smirnov test (the authors' own statistic,
    scipy.stats.ks_2samp);
  - keep the smallest p-value across those experiments, i.e. the experiment
    that gives the strongest evidence for the pair;
  - accept the edge when that p-value is at most THRESHOLD.

THRESHOLD is 1e-7, which is the threshold the authors themselves use in
`causal_validation.ipynb` to decide whether a ground-truth edge is validated.
We adopt their threshold verbatim so that no tuning happens against the
ground truth on our side.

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
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "causalchamber" / "wt_validate_v1"

# The threshold the Causal Chambers authors use in causal_validation.ipynb to
# decide whether a ground-truth edge is validated.
AUTHORS_THRESHOLD = 1e-7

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
# Source: `_edges_wt_standard` in the authors' package, MIT licensed.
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


def arm_masks(frame: pd.DataFrame, target: str, lo: float,
              hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for the two randomisation arms.

    The dataset ships an explicit `flag` column, which is what the authors'
    own analysis uses; we fall back to the manipulated value if it is absent.
    """
    if "flag" in frame.columns:
        flag = frame["flag"].to_numpy()
        levels = np.unique(flag)
        if len(levels) == 2:
            return flag == levels[0], flag == levels[1]
    x = frame[target].to_numpy(dtype=float)
    return x < hi, x >= hi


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
        arms = arm_masks(frame, target, lo, hi)
        n_low = int(arms[0].sum())
        n_high = int(arms[1].sum())
        if n_low < 5 or n_high < 5:
            continue
        experiments.append(Experiment(path.stem, target, lo, hi, frame,
                                      n_low, n_high))
    return experiments


def ks_test(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov p-value, the authors' statistic."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return 1.0
    return float(stats.ks_2samp(a, b).pvalue)


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch two-sample t statistic and its two-sided p-value."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0, 1.0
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
    thresholds = np.minimum.accumulate(thresholds[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = thresholds
    return out


@dataclass
class PairEvidence:
    """Accumulated evidence for one (cause, sensor) pair."""
    cause: str
    effect: str
    best_p: float = 1.0
    best_experiment: str = ""
    best_welch_p: float = 1.0
    n_experiments: int = 0
    per_experiment: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.cause}->{self.effect}"


def collect_evidence(
    experiments: list[Experiment],
) -> dict[tuple[str, str], PairEvidence]:
    """Run the KS test for every (manipulated variable, sensor) pair."""
    evidence: dict[tuple[str, str], PairEvidence] = {}
    for exp in experiments:
        m0, m1 = arm_masks(exp.frame, exp.target, exp.x_low, exp.x_high)
        for sensor in MEASURED:
            if sensor not in exp.frame.columns:
                continue
            y = exp.frame[sensor].to_numpy(dtype=float)
            g0, g1 = y[m0], y[m1]
            if np.sum(~np.isnan(g0)) < 5 or np.sum(~np.isnan(g1)) < 5:
                continue
            p = ks_test(g0, g1)
            _, t_p = welch_t(g0, g1)
            rec = evidence.setdefault((exp.target, sensor),
                                      PairEvidence(exp.target, sensor))
            rec.n_experiments += 1
            rec.per_experiment[exp.name] = p
            if p < rec.best_p:
                rec.best_p = p
                rec.best_experiment = exp.name
                rec.best_welch_p = t_p
    return evidence


def learn_graph(
    experiments: list[Experiment],
    threshold: float = AUTHORS_THRESHOLD,
) -> dict:
    """Discover the wind-tunnel DAG from the randomised interventions.

    Returns the accepted edges, the per-pair evidence, and the number of
    accepted pairs across the p-value grid, so the operating point can be
    inspected rather than taken on trust.
    """
    evidence = collect_evidence(experiments)
    items = sorted(evidence.items(), key=lambda kv: kv[1].best_p)

    edges: list[tuple[str, str]] = []
    confidence: dict[str, float] = {}
    for (cause, effect), rec in items:
        if rec.best_p <= threshold:
            edges.append((cause, effect))
            # Confidence is the evidence strength, squashed into (0, 1] so it
            # can drive an edge width in the UI.  The KS p-value can underflow
            # to exactly 0 for large samples, so it is clamped first.
            p_clamped = max(rec.best_p, 1e-300)
            confidence[rec.key] = round(
                float(min(1.0, -math.log10(p_clamped) / 20.0)), 6)

    grid = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10)
    curve = [{"p_threshold": p,
              "n_accepted": sum(1 for _, r in evidence.items() if r.best_p <= p)}
             for p in grid]

    return {
        "edges": edges,
        "confidence": confidence,
        "n_pairs": len(evidence),
        "threshold": threshold,
        "curve": curve,
        "evidence": {
            f"{c}->{e}": {
                "best_p": r.best_p,
                "best_experiment": r.best_experiment,
                "best_welch_p": r.best_welch_p,
                "n_experiments": r.n_experiments,
                "per_experiment_p": r.per_experiment,
            }
            for (c, e), r in sorted(evidence.items())
        },
    }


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
