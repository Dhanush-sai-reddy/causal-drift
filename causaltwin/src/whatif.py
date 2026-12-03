"""Live what-if evaluation for the synthetic pump panel.

The stored demo case reports the effect at one fixed percentage. The UI slider
needs P(fail) at the percentage the user actually selected, so this module
re-evaluates do(lever = x) with the same fitted simulator and learned graph
that produced the committed results. No number is invented or interpolated.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import networkx as nx
import pandas as pd

from src import fix, simulator, synth

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    with open(ROOT / "results" / name) as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _simulator() -> simulator.ContinuousSimulator:
    graph = _load("synth_graph.json")["learned"]
    dag = nx.DiGraph()
    dag.add_nodes_from(list(synth.ORDER) + ["failure"])
    dag.add_edges_from(tuple(e) for e in graph["edges"])
    dag.add_edges_from((parent, "failure") for parent in graph["failure_parents"])

    frame = pd.read_parquet(ROOT / "data" / "synth.parquet")
    sim = simulator.ContinuousSimulator(seed=0, n_samples=5000)
    sim.fit(frame, dag)
    sim.controllable = set(synth.CONTROLLABLE)
    return sim


@lru_cache(maxsize=None)
def p_fail_for(lever: str, pct: float) -> float:
    """P(failure) under do(lever changed by pct percent) from the demo case."""
    current = _load("synth_demo_case.json")["current"]
    action = fix.build_action(lever, pct, current[lever])
    interventions = {lever: current[lever] + action.physical_delta}
    return float(_simulator().p_fail(interventions=interventions))
