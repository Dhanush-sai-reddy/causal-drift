"""Oracle replay for causRCA (CONTRACT section 6 / B4-B5).

Fits a DiscreteBayesianNetwork on the EXPERT subgraph structure (ground truth)
using real_op data, then applies recommended fixes as do() on the oracle to
report fix success. Labelled semi-synthetic everywhere: parents outside the
subsystem act as hidden confounders, so results are indicative, not proof.

Reuses DiscreteBNSimulator for the do() engine.
"""
from __future__ import annotations

from typing import Mapping

import networkx as nx
import pandas as pd

from . import load
from .model import DiscreteBNSimulator


def expert_dag(subsystem: str = "hydraulics") -> nx.DiGraph:
    """Build the expert subgraph DAG for a subsystem from all_edges.csv."""
    edges = pd.read_csv(load.data_dir() / "expert_graph" / "all_edges.csv")
    labels = set(load.subsystem_nodes(subsystem))
    g = nx.DiGraph()
    g.add_nodes_from(labels)
    for _, r in edges.iterrows():
        s, t = r["source_label"], r["target_label"]
        if s in labels and t in labels:
            g.add_edge(s, t)
    return g


class OracleSimulator(DiscreteBNSimulator):
    """DiscreteBN simulator fitted on the EXPERT graph (ground truth structure).

    Same do() engine as DiscreteBNSimulator, but the DAG comes from the expert
    graph rather than a learned graph. Fit CPTs from real_op data (BDeu).
    """

    def fit_expert(self, df: pd.DataFrame, subsystem: str = "hydraulics") -> None:
        dag = expert_dag(subsystem)
        # keep only columns present in df
        cols = [c for c in dag.nodes if c in df.columns]
        sub_dag = dag.subgraph(cols).copy()
        self.dag = sub_dag
        super().fit(df[cols], sub_dag)
        self.subsystem = subsystem


def oracle_p_fail(
    df: pd.DataFrame,
    current: Mapping[str, float],
    interventions: Mapping[str, float],
    subsystem: str = "hydraulics",
    seed: int = 0,
) -> float:
    """P(failure/target) under do(interventions) on the expert-graph oracle.

    `current` is a dict of current variable values (used only to pick the
    target alarm if not given). Returns the oracle's P(alarm) after the fix.
    """
    from . import model as _m

    sim = OracleSimulator(target="failure", seed=seed, equivalent_sample_size=5.0)
    sim.controllable = set(load.subsystem_nodes(subsystem))
    sim.fit_expert(df, subsystem=subsystem)
    # pick a representative alarm target present in the graph
    alarms = [n for n in sim.dag.nodes if n.startswith("Hyd_A_") or n.startswith("CLF_") or n.startswith("F_")]
    target = alarms[0] if alarms else list(sim.dag.nodes)[-1]
    sim.target = target
    return sim.p_fail(interventions=dict(interventions), evidence=None)


def apply_fix_on_oracle(
    df: pd.DataFrame,
    current: Mapping[str, float],
    actions,
    subsystem: str = "hydraulics",
    seed: int = 0,
) -> float:
    """Apply a list of (var, pct) or {var: value} interventions on the oracle.

    Returns post-fix P(alarm). Lower is better.
    """
    if hasattr(actions, "__iter__") and not isinstance(actions, dict):
        iv = {v: float(c) for v, c in actions}
    else:
        iv = dict(actions)
    return oracle_p_fail(df, current, iv, subsystem=subsystem, seed=seed)
