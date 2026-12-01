
"""Build mock causRCA results so the UI boots before stream-b lands.

These files are clearly marked "mock": true and the app shows a warning banner
when it falls back to them. They are NOT real measurements and must be replaced
by the real causRCA results before the submission.

Run:  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_mock.py
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "mock")
os.makedirs(OUT, exist_ok=True)


def dump(name: str, payload: dict) -> None:
    path = os.path.join(OUT, name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {os.path.relpath(path, ROOT)}")


MOCK_LEARNED = [
    ["Hyd_Pressure", "Hyd_Valve_P_Up"],
    ["Hyd_Pressure", "Hyd_A_700202"],
    ["LP_Pump_On", "Hyd_Pump_On"],
    ["Hyd_Pump_On", "Hyd_A_700202"],
    ["Hyd_A_700202", "M_ErrorActive"],
]
MOCK_EXPERT = [
    ["Hyd_Pressure", "Hyd_Valve_P_Up"],
    ["Hyd_Pressure", "Hyd_A_700202"],
    ["LP_Pump_On", "Hyd_Pump_On"],
    ["Hyd_Pump_On", "Hyd_A_700202"],
    ["Hyd_A_700202", "M_ErrorActive"],
    ["HP_Pump_isOff", "Hyd_A_700202"],
]
MOCK_CONF = {
    "Hyd_Pressure->Hyd_Valve_P_Up": 0.92,
    "Hyd_Pressure->Hyd_A_700202": 0.71,
    "LP_Pump_On->Hyd_Pump_On": 0.88,
    "Hyd_Pump_On->Hyd_A_700202": 0.64,
    "Hyd_A_700202->M_ErrorActive": 0.96,
}
MOCK_COMMENTS = {
    "Hyd_Pressure->Hyd_Valve_P_Up": "When hydraulic pressure rises above the alarm limit the accumulation valve is closed to stop a leak.",
    "Hyd_Pressure->Hyd_A_700202": "When hydraulic pressure is out of normal range for at least 5 seconds -> Alarm 700202 is triggered.",
    "LP_Pump_On->Hyd_Pump_On": "The low-pressure pump command drives the hydraulic pump.",
    "Hyd_Pump_On->Hyd_A_700202": "Hydraulic pump running raises circuit pressure.",
    "Hyd_A_700202->M_ErrorActive": "Hydraulic pressure out of norm alarm triggers an error state.",
    "HP_Pump_isOff->Hyd_A_700202": "High pressure pump protection interacts with the hydraulic alarm.",
}

dump("causrca_graph.json", {
    "mock": True,
    "note": "MOCK DATA -- placeholders until stream-b produces the real causRCA results.",
    "dataset": "causRCA (CNC vertical lathe)",
    "subsystem": "hydraulics",
    "target": "M_ErrorActive",
    "alpha": 0.01,
    "indep_test": "chisq",
    "metrics": {
        "shd": 1,
        "adjacency_precision": 1.0,
        "adjacency_recall": 0.8333,
        "adjacency_f1": 0.9091,
        "directed_precision": 0.8333,
        "directed_recall": 0.8333,
        "directed_f1": 0.8333,
        "orientation_accuracy": 1.0,
        "n_true_edges": 6,
        "n_learned_edges": 5,
    },
    "learned": {"edges": MOCK_LEARNED, "edge_confidence": MOCK_CONF},
    "expert": {"edges": MOCK_EXPERT},
    "edge_comments": MOCK_COMMENTS,
    "published_baselines": {
        "note": "From the causRCA paper (Mehling et al., Procedia CIRP 139, 2026), Table 3.",
        "hydraulics": {"pc_f1": 0.40, "pc_shd": 13, "fci_f1": 0.40, "fci_shd": 13,
                        "fges_f1": 0.27, "fges_shd": 33, "pcmci_f1": 0.16, "pcmci_shd": 37},
        "coolant": {"pc_f1": 0.29, "pc_shd": 14},
        "probe": {"pc_f1": 0.37, "pc_shd": 10},
    },
})

dump("causrca_fix.json", {
    "mock": True,
    "note": "MOCK DATA -- placeholders until stream-b produces the real causRCA results.",
    "n_cases": 41,
    "target": "M_ErrorActive",
    "summary": {
        "causal": {"n": 41, "success_rate": 0.6585, "ci_low": 0.5122, "ci_high": 0.8049,
                    "mean_cost": 0.61},
        "correlation": {"n": 41, "success_rate": 0.5366, "ci_low": 0.3902, "ci_high": 0.6829,
                         "mean_cost": 0.58},
    },
    "interventional": {
        "auroc": 0.71,
        "accuracy": 0.6341,
        "n": 41,
        "mapping": "MOCK: the forced variable and its faulty value are read from the dig_twin "
                   "run metadata (causes.json / historised manipulated variables).",
    },
    "root_cause_ranking": {"map_at_3": 0.77},
    "metrics": {"shd": 1, "adjacency_f1": 0.9091, "directed_f1": 0.8333,
                 "orientation_accuracy": 1.0},
})
