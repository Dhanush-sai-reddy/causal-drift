"""Generate the Status column of docs/coverage_matrix.md from real JSON keys.

No hardcoded "done". Each check is (label, json file, dotted key path or None).
Writes results/coverage.json; verify_doc_claims.py asserts the matrix agrees.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
OUT = RESULTS / "coverage.json"


def load(name):
    p = RESULTS / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def get(obj, path):
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


CHECKS = [
    ("working causal engine (synthetic graph)", "synth_graph.json", "learned.edges"),
    ("working causal engine (chamber graph)", "chamber_graph.json", "learned_edges"),
    ("dynamic causal graph", "regime_drift.json", "steps"),
    ("what-if simulator", "synth_demo_case.json", "fix"),
    ("intervention recommendation engine", "chamber_fix.json", "causal"),
    ("confidence / explanation layer", "chamber_graph.json", "confidence"),
    ("demo on real data", "chamber_graph.json", "metrics"),
    ("correlation vs intervention", "synth_fix.json", "summary"),
    ("downstream effect prediction", "lever_effects.json", "levers"),
    ("smallest intervention", "chamber_fix.json", "causal.cost"),
    ("continuous graph updating", "regime_drift.json", "steps"),
]


def main():
    rows = []
    for label, fname, path in CHECKS:
        data = load(fname)
        value = get(data, path) if data is not None else None
        if value is None:
            status = "missing"
        elif isinstance(value, (list, dict)) and len(value) == 0:
            status = "partial"
        else:
            status = "done"
        rows.append({"check": label, "json": fname, "key": path, "status": status})
    payload = {"checks": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    for r in rows:
        print(f"  {r['status']:8s} {r['check']:42s} {r['json']}:{r['key']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
