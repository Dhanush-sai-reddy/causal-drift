#!/usr/bin/env python
"""Fix load_causrca_graph in views.py to read edges from causrca_regimes.json"""
from pathlib import Path

path = Path("causaltwin/src/views.py")
content = path.read_text()

old_func = '''def load_causrca_graph() -> GraphView | None:
    payload = _load("causrca_graph.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("causrca_graph.json")
        is_mock = payload is not None
    if payload is None:
        return None

    learned = payload.get("learned", payload)
    expert = payload.get("expert", payload.get("true", {}))

    nodes = sorted({n for e in _edges_from(learned, "edges") for n in e})
    for e in _edges_from(expert, "edges"):
        nodes = sorted(set(nodes) | set(e))
    target = payload.get("target", payload.get("alarm", "failure"))

    controllable: set[str] = set()
    try:
        from src import load as causrca_load

        g, meta = causrca_load.load_expert_graph()
        controllable = {n for n, m in meta.items() if getattr(m, "io", "") == "input"}
    except Exception:  # noqa: BLE001
        pass

    return GraphView(
        name="causRCA (CNC vertical lathe)",
        nodes=nodes,
        learned_edges=_edges_from(learned, "edges"),
        true_edges=_edges_from(expert, "edges"),
        confidence=_conf_from(learned),
        comments={
            (u, v): c
            for (u, v), c in (payload.get("edge_comments", {}) or {}).items()
        },
        controllable=controllable,
        decoys=set(),
        target=target,
        metrics=payload.get("metrics", {}) or {},
        is_mock=is_mock,
    )'''

new_func = '''def load_causrca_graph() -> GraphView | None:
    payload = _load("causrca_graph.json")
    is_mock = False
    if payload is None:
        payload = _load_mock("causrca_graph.json")
        is_mock = payload is not None
    if payload is None:
        return None

    # Read edges from results/causrca_regimes.json (per-subsystem data)
    regimes = _load("causrca_regimes.json")
    hydraulics = regimes.get("subsystems", {}).get("hydraulics", {}) if regimes else {}

    learned_edges = []
    true_edges = []
    confidence: dict[tuple[str, str], float] = {}
    if hydraulics:
        # fault_injected_only_dig_twin has edges list
        fault_edges = hydraulics.get("fault_injected_only_dig_twin", {}).get("edges", [])
        for e in fault_edges:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                learned_edges.append((str(e[0]), str(e[1])))
        # observational_only_real_op also has edges
        obs_edges = hydraulics.get("observational_only_real_op", {}).get("edges", [])
        for e in obs_edges:
            if isinstance(e, (list, tuple)) and len(e) == 2:
                true_edges.append((str(e[0]), str(e[1])))
    nodes = sorted({n for e in learned_edges for n in e} | {n for e in true_edges for n in e})
    target = hydraulics.get("target_alarm", "failure") if hydraulics else "failure"

    controllable: set[str] = set()
    try:
        from src import load as causrca_load

        g, meta = causrca_load.load_expert_graph()
        controllable = {n for n, m in meta.items() if getattr(m, "io", "") == "input"}
    except Exception:  # noqa: BLE001
        pass

    return GraphView(
        name="causRCA (CNC vertical lathe)",
        nodes=nodes,
        learned_edges=learned_edges,
        true_edges=true_edges,
        confidence=confidence,
        comments={},
        controllable=controllable,
        decoys=set(),
        target=target,
        metrics=payload.get("per_subsystem", {}).get("hydraulics", {}).get("fault_injected_only_dig_twin", {}).get("metrics", {}) or {},
        is_mock=is_mock,
    )'''

if old_func not in content:
    print("ERROR: Could not find old function in views.py")
    exit(1)

content = content.replace(old_func, new_func)
path.write_text(content)
print("Updated views.py successfully")