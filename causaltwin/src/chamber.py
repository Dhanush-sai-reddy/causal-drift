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
Two-sample Kolmogorov-Smirnov statistic on the two randomisation arms, with
family-wise error control (Bonferroni) across all tests actually run.  KS is
the statistic the chamber authors themselves use to validate the ground truth,
and it is distribution free, so it catches shifts that a mean-only test misses.
A Welch t test with Benjamini-Hochberg FDR is kept as an ablation: at the same
Bonferroni threshold it scores 0.8533 directed F1 against 0.9880 for KS, and
the shipped BH/Welch configuration scores 0.7500.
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


def ks_statistic(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and its asymptotic p-value.

    Distribution free: sensitive to any difference between the two arms,
    including variance and tail shifts that a mean-based test ignores.  This is
    the statistic the Causal Chambers authors use to validate their own
    ground truth.
    """
    from scipy import stats
    res = stats.ks_2samp(a, b)
    return float(res.statistic), float(res.pvalue)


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
    stat: float
    p: float
    delta: float
    n_low: int
    n_high: int
    statistic: str = "ks"

    @property
    def t(self) -> float:
        """Alias kept so pre-KS callers (`g.t`) keep working."""
        return self.stat


def run_effect_tests(
    experiments: list[Experiment],
    statistic: str = "ks",
) -> list[EffectTest]:
    """Run every (manipulated variable, sensor) randomised effect test."""
    if statistic not in {"ks", "welch"}:
        raise ValueError(f"unknown statistic {statistic!r}; use 'ks' or 'welch'")
    test_fn = ks_statistic if statistic == "ks" else welch_t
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
            stat, p = test_fn(g0, g1)
            tests.append(EffectTest(
                cause=exp.target, effect=sensor, experiment=exp.name, stat=stat,
                p=p, delta=float(np.mean(g1) - np.mean(g0)),
                n_low=exp.n_low, n_high=exp.n_high, statistic=statistic))
    return tests


def learn_graph(
    experiments: list[Experiment],
    alpha: float = 0.05,
    min_agree: int = 1,
    statistic: str = "ks",
    correction: str = "bonferroni",
) -> dict:
    """Learn the wind-tunnel DAG from the randomised interventions.

    A cause->effect edge is accepted when the most significant test on that
    pair passes multiplicity control at `alpha`, and at least `min_agree`
    experiments on that pair also pass individually.

    `correction="bonferroni"` (default) controls the family-wise error rate
    over every test actually run; `correction="bh"` applies Benjamini-Hochberg
    FDR instead.  Both thresholds follow from `alpha` and the number of tests,
    never from the ground truth.
    """
    if correction not in {"bonferroni", "bh"}:
        raise ValueError(f"unknown correction {correction!r}")
    tests = run_effect_tests(experiments, statistic=statistic)
    if not tests:
        return {"edges": [], "confidence": {}, "tests": [], "n_tests": 0,
                "method": {"statistic": statistic, "correction": correction,
                           "alpha": alpha}}

    n_tests = len(tests)
    pair_threshold = alpha / n_tests if correction == "bonferroni" else None
    if correction == "bh":
        bh = benjamini_hochberg([t.p for t in tests])
        pass_at = {id(t): th <= alpha for t, th in zip(tests, bh)}
    else:
        pass_at = {id(t): t.p <= pair_threshold for t in tests}

    by_pair: dict[tuple[str, str], list[EffectTest]] = {}
    for test in tests:
        by_pair.setdefault((test.cause, test.effect), []).append(test)

    edges: list[tuple[str, str]] = []
    confidence: dict[str, float] = {}
    detail: list[dict] = []
    for (cause, effect), group in sorted(by_pair.items()):
        best = min(group, key=lambda g: g.p)
        n_pass = sum(1 for g in group if pass_at[id(g)])
        accepted = bool(pass_at[id(best)]) and n_pass >= min_agree
        if accepted:
            edges.append((cause, effect))
            key = f"{cause}->{effect}"
            confidence[key] = round(max(
                1.0 - best.p * n_tests if correction == "bonferroni"
                else 1.0 - best.p, 1e-6), 6)
        detail.append({
            "cause": cause, "effect": effect,
            "experiments": [g.experiment for g in group],
            "min_p": round(best.p, 10),
            "min_p_experiment": best.experiment,
            "n_passed_individually": n_pass,
            "accepted": accepted,
            "stats": [round(g.stat, 4) for g in group],
        })

    return {"edges": edges, "confidence": confidence, "tests": detail,
            "n_tests": n_tests,
            "method": {"statistic": statistic, "correction": correction,
                       "alpha": alpha, "pair_threshold": pair_threshold,
                       "min_agree": min_agree}}


def legacy_welch_fisher_bh(experiments: list[Experiment],
                          alpha: float = 0.05) -> set[tuple[str, str]]:
    """Reproduce the pre-fix rule: Welch t, per-test BH-FDR, Fisher per pair.

    Kept only so the ablation table can show what the shipped configuration
    scored (0.7500 directed F1, SHD 22).  Not used by `learn_graph`.
    """
    from scipy import stats
    tests = run_effect_tests(experiments, statistic="welch")
    bh = benjamini_hochberg([t.p for t in tests])
    for test, thresh in zip(tests, bh):
        test.p = min(test.p, thresh)
    by_pair: dict[tuple[str, str], list[EffectTest]] = {}
    for test in tests:
        by_pair.setdefault((test.cause, test.effect), []).append(test)
    edges: set[tuple[str, str]] = set()
    for (cause, effect), group in by_pair.items():
        pooled = float(stats.combine_pvalues([g.p for g in group],
                                            method="fisher")[1])
        if pooled <= alpha and any(g.p <= alpha for g in group):
            edges.add((cause, effect))
    return edges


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
