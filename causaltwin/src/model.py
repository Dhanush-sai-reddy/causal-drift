"""Discrete Bayesian-network simulator for causRCA (CONTRACT section 5 / B4).

DiscreteBNSimulator(CausalSimulator):

    fit(df, dag)           discretise continuous columns, fit CPTs with BDeu
    p_fail(interventions, evidence=None) -> float   # manual do() + VariableElimination
    action_space()         # {var: [other states]} per controllable (io == input) var
    cost(var, value, current) = c / (n_states - 1) per flip, c = 1

do() is implemented MANUALLY: copy the BN, remove every incoming edge of each
intervened node, replace its CPD with a point mass on the intervened value, then
run VariableElimination. Evidence may only contain non-descendants of intervened
nodes (the evidence rule).

The BDeu equivalent sample size and the 3-bin discretisation are
operator-defined assumptions, labelled as such wherever shown.
"""
from __future__ import annotations

from typing import Mapping

import networkx as nx
import numpy as np
import pandas as pd

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.parameter_estimator import DiscreteBayesianEstimator

from .simulator import CausalSimulator

DEFAULT_ESS = 5.0  # BDeu equivalent sample size (operator-defined assumption)
N_BINS = 3         # continuous/int variables -> 3 quantile bins


class DiscreteBNSimulator(CausalSimulator):
    """Discrete BN interventional simulator (manual do())."""

    def __init__(self, target: str = "failure", seed: int = 0,
                 equivalent_sample_size: float = DEFAULT_ESS) -> None:
        super().__init__(target=target, seed=seed)
        self.model: DiscreteBayesianNetwork | None = None
        self.inference = None
        self.equivalent_sample_size = float(equivalent_sample_size)
        self.state_names: dict[str, list] = {}
        self.n_states: dict[str, int] = {}
        self.discretized: dict[str, np.ndarray] = {}  # var -> bin edges
        self.controllable_states: dict[str, list] = {}

    # ------------------------------------------------------------- fitting
    def fit(self, df: pd.DataFrame, dag: nx.DiGraph) -> None:
        self.dag = nx.DiGraph(dag)
        self.model = DiscreteBayesianNetwork(self.dag.edges())
        self.state_names = {}
        self.n_states = {}
        self.discretized = {}

        # bin continuous/int columns; booleans stay 0/1
        df_disc = df.copy()
        for col in df_disc.columns:
            if col not in self.dag.nodes:
                continue
            # Any binary column is already discrete, even if stored as float
            # (e.g. an alarm column of 0.0/1.0). Without this, qcut on a
            # 90%-zero column can collapse it to a single bin, which made the
            # failure state vanish and p_fail() return 1.0 for every query.
            if df_disc[col].nunique(dropna=True) <= 2:
                df_disc[col] = df_disc[col].astype(int)
                self.discretized[col] = None
            elif df_disc[col].dtype.kind in "bi":  # bool / int already discrete-ish
                df_disc[col], edges = pd.qcut(
                    df_disc[col], N_BINS, retbins=True, duplicates="drop"
                )
                df_disc[col] = df_disc[col].cat.codes
                self.discretized[col] = edges
            else:
                df_disc[col], edges = pd.qcut(
                    df_disc[col], N_BINS, retbins=True, duplicates="drop"
                )
                df_disc[col] = df_disc[col].cat.codes
                self.discretized[col] = edges

        for node in self.dag.nodes:
            vals = sorted(df_disc[node].dropna().unique().tolist())
            self.state_names[node] = [str(v) for v in vals]
            self.n_states[node] = len(vals)

        est = DiscreteBayesianEstimator(
            prior_type="BDeu", equivalent_sample_size=self.equivalent_sample_size
        )
        try:
            self.model.fit(df_disc, estimator=est)
        except TypeError:  # older pgmpy signature
            self.model.fit(df_disc, DiscreteBayesianEstimator(
                prior_type="BDeu",
                equivalent_sample_size=self.equivalent_sample_size,
            ))
        # capture the ACTUAL state names pgmpy assigned (may be np.int64 etc.)
        self.cpd_state_names: dict[str, list] = {}
        for cpd in self.model.get_cpds():
            self.cpd_state_names[cpd.variable] = list(cpd.state_names[cpd.variable])
        self.inference = VariableElimination(self.model)
        self._fitted = True

    # ------------------------------------------------------------- helpers
    def check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("simulator used before fit()")

    def _to_state_index(self, var: str, value) -> int:
        names = self.cpd_state_names.get(var, self.state_names.get(var, []))
        # match by equality first, then nearest numeric
        for i, n in enumerate(names):
            try:
                if float(n) == float(value):
                    return i
            except (TypeError, ValueError):
                if str(n) == str(value):
                    return i
        return int(min(range(len(names)), key=lambda i: abs(float(names[i]) - float(value))))

    # ------------------------------------------------------------- interface
    def action_space(self) -> dict[str, list]:
        """For each controllable (io == input) var, the states it can flip to."""
        return {
            var: list(self.state_names[var])
            for var in self.controllable
            if var in self.state_names
        }

    def cost(self, var: str, value, current) -> float:
        """cost = c / (n_states - 1) per flip, c = 1."""
        n = self.n_states.get(var, 2)
        denom = max(n - 1, 1)
        return 1.0 / denom if str(value) != str(current) else 0.0

    # ------------------------------------------------------------- do() inference
    def _interventional_model(
        self, interventions: Mapping[str, float], evidence: Mapping[str, float] | None
    ) -> DiscreteBayesianNetwork:
        """Copy the BN; cut incoming edges of intervened nodes; point-mass CPDs.

        For an intervened node I: remove all edges INTO I (I becomes an exogenous
        root), replace its CPD with a point mass on the intervened value. Edges
        OUT of I stay, so children's CPDs still condition on I's fixed value — a
        valid interventional BN that VariableElimination can evaluate.
        """
        import copy

        model = DiscreteBayesianNetwork()
        model.add_nodes_from(self.model.nodes())
        # keep all edges except those into an intervened node
        for u, v in self.model.edges():
            if v in interventions:
                continue  # cut parent -> intervened node
            model.add_edge(u, v)

        # CPDs: intervened -> point mass; others -> copy of fitted CPD
        for node in model.nodes():
            if node in interventions:
                idx = self._to_state_index(node, interventions[node])
                values = np.zeros((self.n_states[node], 1))
                values[idx] = 1.0
                cpd = TabularCPD(
                    node,
                    self.n_states[node],
                    values,
                    state_names={node: self.cpd_state_names[node]},
                )
            else:
                cpd = copy.deepcopy(self.model.get_cpds(node))
            model.add_cpds(cpd)
        model.check_model()
        return model

    def p_fail(
        self,
        interventions: Mapping[str, float] | None = None,
        evidence: Mapping[str, float] | None = None,
    ) -> float:
        """P(target) under do(interventions) with optional evidence.

        Evidence may only contain non-descendants of intervened nodes.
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
                    + " is a descendant of intervened node " + repr(var)
                )

        model = self._interventional_model(iv, ev)
        infer = VariableElimination(model)
        target = self.target
        if target in iv:
            return 1.0 if str(iv[target]) in self.state_names[target] else 0.0

        query_vars = [target]
        evidence_use = {k: v for k, v in ev.items() if k in model.nodes()}
        try:
            q = infer.query(query_vars, evidence=evidence_use, show_progress=False)
        except Exception:
            # fallback: no evidence
            q = infer.query(query_vars, show_progress=False)
        values = np.asarray(q.values).ravel()
        # P(target == 1 / "alarm"/failure state)
        names = self.state_names[target]
        if len(names) < 2:
            # Target was constant in the fit data, so P(failure) is not
            # estimable. Returning 1.0 here silently corrupted AUROC.
            return float("nan")
        # failure state = the last state (assumed alarm/failure = high bin)
        fail_idx = len(names) - 1
        return float(values[fail_idx])
