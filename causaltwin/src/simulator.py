"""Causal simulators implementing the CONTRACT interface (section 5).

    class CausalSimulator(ABC):
        target: str                                  # alarm / failure node
        controllable: set[str]                       # operator-changeable variables
        def ancestors_of(self, node: str) -> set[str]
        def action_space(self) -> dict[str, list]    # candidate values per controllable var
        def p_fail(self, interventions: dict, evidence: dict | None = None) -> float
        def cost(self, var: str, value, current) -> float   # = c_var * |change| / range_var

The fix engine depends only on this interface, so the same search code runs
against the synthetic continuous machine and the causRCA discrete BN.

Plain-text cost formula:

    cost = c_var * |value - current| / range_var

with c_var = 1 by default ("operator-defined assumption", labelled wherever
shown) and range_var the width of the variable's operating band.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Mapping

import networkx as nx
import numpy as np
import pandas as pd


class CausalSimulator(abc.ABC):
    """Common interface for causal simulators (CONTRACT section 5)."""

    def __init__(self, target: str = "failure", seed: int = 0) -> None:
        self.target = target
        # failure_var is a backwards-compatible alias for code written before
        # the CONTRACT was frozen; `target` is the canonical name.
        self.failure_var = target
        self.controllable: set[str] = set()
        self.dag: nx.DiGraph = nx.DiGraph()
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._fitted = False

    # ------------------------------------------------------------- to implement
    @abc.abstractmethod
    def fit(self, df: pd.DataFrame, dag: nx.DiGraph) -> None:
        """Fit mechanisms from `df` under the structure `dag`."""

    @abc.abstractmethod
    def p_fail(
        self,
        interventions: Mapping[str, float] | None = None,
        evidence: Mapping[str, float] | None = None,
    ) -> float:
        """P(failure node) under do(interventions) with optional evidence.

        Evidence may only contain non-descendants of intervened nodes; a
        descendant's observed value predates the intervention, so conditioning
        on it is inconsistent with do(). Violations raise ValueError.
        """

    # ------------------------------------------------------------- shared logic
    def ancestors_of(self, node: str) -> set[str]:
        """All nodes with a directed path to `node` (excluding `node`)."""
        if node not in self.dag:
            return set()
        return set(nx.ancestors(self.dag, node))

    def descendants_of(self, node: str) -> set[str]:
        if node not in self.dag:
            return set()
        return set(nx.descendants(self.dag, node))

    def check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("simulator used before fit()")

    def action_space(self) -> dict[str, list]:
        """Candidate values for each controllable variable, in backend units.

        Base implementation returns none. Backends that know the operating
        grid override this; the fix engine iterates over it.
        """
        return {}

    def cost(self, var: str, value, current) -> float:
        """cost = c_var * |value - current| / range_var with c_var = 1.

        The base class does not know operating ranges, so range_var = 1 and
        cost is the absolute change. Continuous/Discrete backends override
        with real ranges.
        """
        return float(abs(float(value) - float(current)))


# ------------------------------------------------------- continuous (synthetic)
@dataclass
class LinearMechanism:
    """Least-squares mechanism: child = intercept + sum(coef * parent) + noise."""

    parents: list[str]
    coef: np.ndarray
    intercept: float
    residual_sd: float
    residuals: np.ndarray = field(default_factory=lambda: np.empty(0))

    def predict(self, parent_values: np.ndarray) -> np.ndarray:
        if not self.parents:
            return np.full(parent_values.shape[0], self.intercept)
        return self.intercept + parent_values @ self.coef


class ContinuousSimulator(CausalSimulator):
    """Additive-noise simulator for the synthetic pump (physical units).

    One regressor per non-root node over its graph parents; the failure node
    gets a classifier over its parents. Under do(X = x) the intervened node is
    cut from its parents and fixed; descendants are recomputed by topological
    propagation; P(failure) is estimated by Monte Carlo over bootstrap draws
    of the fitted residuals.
    """

    def __init__(
        self,
        target: str = "failure",
        seed: int = 0,
        n_samples: int = 5000,
        regressor: str = "linear",
    ) -> None:
        super().__init__(target=target, seed=seed)
        self.regressor = regressor
        self.n_samples = int(n_samples)
        self.mechanisms: dict[str, LinearMechanism] = {}
        self.classifier = None
        self.classifier_parents: list[str] = []
        self._ranges: dict[str, float] = {}      # var -> observed max - min
        self._action_grid: dict[str, list[float]] = {}

    # ------------------------------------------------------------- fitting
    def fit(self, df: pd.DataFrame, dag: nx.DiGraph) -> None:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression

        self.dag = nx.DiGraph(dag)
        self.mechanisms = {}
        self.classifier = None
        self.classifier_parents = []
        order = list(nx.topological_sort(self.dag))
        target = self.target

        for node in order:
            if node == target:
                continue
            parents = sorted(self.dag.predecessors(node))
            if not parents:
                x = df[node].to_numpy(dtype=float)
                self.mechanisms[node] = LinearMechanism(
                    parents=[],
                    coef=np.zeros(0),
                    intercept=float(x.mean()),
                    residual_sd=float(x.std(ddof=1)) or 1e-6,
                    residuals=x - x.mean(),
                )
                continue

            x = df[parents].to_numpy(dtype=float)
            y = df[node].to_numpy(dtype=float)
            if self.regressor == "gradient_boosting":
                model = GradientBoostingRegressor(random_state=self.seed)
            else:
                model = LinearRegression()
            model.fit(x, y)
            pred = model.predict(x)
            resid = y - pred
            sd = float(resid.std(ddof=1)) if resid.size > 1 else 1e-6

            if isinstance(model, LinearRegression):
                intercept = float(model.intercept_)
                coef = np.asarray(model.coef_, dtype=float)
            else:
                # Local linear surrogate of the GBM around the mean, so the
                # mechanism still supports analytic do() propagation.
                base = float(model.predict(np.zeros((1, x.shape[1])))[0])
                delta = 1e-4
                grad = np.zeros(x.shape[1])
                mean_row = x.mean(axis=0, keepdims=True)
                for j in range(x.shape[1]):
                    step = np.zeros((1, x.shape[1]))
                    step[0, j] = delta
                    grad[j] = float(
                        (model.predict(mean_row + step)[0] - base) / delta
                    )
                intercept = base
                coef = grad

            self.mechanisms[node] = LinearMechanism(
                parents=parents,
                coef=coef,
                intercept=intercept,
                residual_sd=sd,
                residuals=resid,
            )

        # failure classifier over the graph parents of the target
        if target in df.columns and target in self.dag:
            parents = sorted(self.dag.predecessors(target))
            self.classifier_parents = parents
            if parents:
                clf = LogisticRegression(max_iter=2000, random_state=self.seed)
                clf.fit(df[parents].to_numpy(dtype=float), df[target].astype(int))
                self.classifier = clf
            else:
                self.classifier = None
                self._constant_rate = float(df[target].astype(int).mean())

        # operating ranges and action grids for the controllable variables
        self._ranges = {}
        self._action_grid = {}
        for var in self.controllable:
            if var in df.columns:
                col = df[var].to_numpy(dtype=float)
                lo = float(np.nanmin(col))
                hi = float(np.nanmax(col))
                span = hi - lo if hi > lo else 1.0
                self._ranges[var] = span
                self._action_grid[var] = [float(v) for v in np.linspace(lo, hi, 11)]

        self._fitted = True

    # ------------------------------------------------------------- inference
    def p_fail(
        self,
        interventions: Mapping[str, float] | None = None,
        evidence: Mapping[str, float] | None = None,
    ) -> float:
        """Monte-Carlo P(failure) under do(...) with optional evidence.

        `interventions` pins variables to values (do(): cut from parents).
        `evidence` pins observed variables to values; it may only contain
        non-descendants of intervened nodes, otherwise ValueError is raised.
        Values are in the same units as the fitted data.
        """
        self.check_fitted()
        iv = dict(interventions or {})
        ev = dict(evidence or {})

        for var in iv:
            blocked = self.descendants_of(var)
            bad = sorted(set(ev) & blocked)
            if bad:
                raise ValueError(
                    "evidence on "
                    + ", ".join(repr(b) for b in bad)
                    + " is a descendant of intervened node "
                    + repr(var)
                    + "; evidence may only contain non-descendants of "
                      "intervened nodes"
                )
        # An intervention fixes the variable, so it wins over evidence.
        for var in iv:
            ev.pop(var, None)

        target = self.target
        if target in ev and not iv:
            return float(ev[target])

        rng = np.random.default_rng(self.seed)
        order = list(nx.topological_sort(self.dag))
        n = self.n_samples
        values: dict[str, np.ndarray] = {}

        for node in order:
            if node == target:
                continue
            if node in iv:
                values[node] = np.full(n, float(iv[node]))
                continue
            if node in ev:
                values[node] = np.full(n, float(ev[node]))
                continue
            mech = self.mechanisms.get(node)
            if mech is None:
                values[node] = np.zeros(n)
                continue
            if not mech.parents:
                if mech.residuals.size:
                    draw = rng.choice(mech.residuals, size=n, replace=True)
                else:
                    draw = rng.normal(0.0, mech.residual_sd, n)
                values[node] = mech.intercept + draw
                continue
            pv = np.column_stack([values[p] for p in mech.parents])
            if mech.residuals.size:
                draw = rng.choice(mech.residuals, size=n, replace=True)
            else:
                draw = rng.normal(0.0, mech.residual_sd, n)
            values[node] = mech.predict(pv) + draw

        if self.classifier is not None and self.classifier_parents:
            x = np.column_stack([values[p] for p in self.classifier_parents])
            p = self.classifier.predict_proba(x)[:, 1]
        else:
            p = np.full(n, getattr(self, "_constant_rate", 0.0))
        return float(p.mean())

    # ------------------------------------------------------------- interface
    def action_space(self) -> dict[str, list]:
        """Candidate physical values for each controllable variable.

        Eleven points spanning the observed operating range of each
        controllable variable in the fitted graph.
        """
        return {
            var: list(vals)
            for var, vals in self._action_grid.items()
            if var in self.controllable
        }

    def cost(self, var: str, value, current) -> float:
        """cost = |value - current| / range_var (c_var = 1).

        range_var is the observed operating band (max - min) of `var` in the
        fit data; variables never seen during fit fall back to range 1.
        """
        span = self._ranges.get(var)
        if not span or span <= 0:
            span = 1.0
        return abs(float(value) - float(current)) / span

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _topological_order(dag: nx.DiGraph) -> list[str]:
        return list(nx.topological_sort(dag))

    @staticmethod
    def _subset(dag: nx.DiGraph, target: str) -> nx.DiGraph:
        """Ancestors of target plus target, with the induced subgraph."""
        keep = {target} | set(nx.ancestors(dag, target))
        return dag.subgraph(keep).copy()
