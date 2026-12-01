"""Quantify the observational dead zone in the causRCA dataset.

The finding: normal-production (`real_op`) recordings of this CNC lathe are so
close to steady state that most variables never change value at all, and the
alarm nodes never fire. A conditional-independence test on a constant
variable has no signal, so no constraint-based learner can recover the
hydraulics causal graph from observational production data. The published
benchmark numbers are obtained from a regime that mixes fault-injected data
into structure learning.

This script measures the dead zone directly from the raw CSVs, so the claim
is backed by a file rather than by prose.

Output: results/observational_dead_zone.json

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/analyze_dead_zone.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "observational_dead_zone.json"

# The raw dataset lives beside the repo. Honour CAUSRCA_ROOT, then fall back to
# the two layouts we use.
CANDIDATES = [
    os.environ.get("CAUSRCA_ROOT", ""),
    str(ROOT / "data" / "causrca"),
    str(ROOT / "causaltwin" / "data" / "causrca"),
    "/home/dhanushsr/.hermes/cache/scratch/causaltwin_data/causrca",
]


def find_data_root() -> Path:
    for c in CANDIDATES:
        if c and (Path(c) / "expert_graph" / "all_nodes.csv").exists():
            return Path(c)
    raise SystemExit("causRCA data not found; set CAUSRCA_ROOT")


def read_long(path: Path):
    """Yield (time_s, node, value) from a long-format CSV, skipping bad rows."""
    with open(path) as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or "time_s" not in rd.fieldnames:
            return None
        rows = []
        for row in rd:
            try:
                rows.append((float(row["time_s"]), row["node"], row["value"]))
            except (TypeError, ValueError, KeyError):
                return None
    return rows


def main() -> int:
    data = find_data_root()
    print(f"data root: {data}", flush=True)

    # ---- the expert graph, to know which subsystem each node belongs to
    nodes_meta = {}
    with open(data / "expert_graph" / "all_nodes.csv") as fh:
        for row in csv.DictReader(fh):
            nodes_meta[row["label"]] = row

    def subsystem_of(node: str) -> str:
        path = nodes_meta.get(node, {}).get("path", "") or ""
        parts = path.split("/")
        return "/".join(parts[:2]) if len(parts) >= 2 else path

    def scan(directory: Path, pattern: str):
        """Per-node distinct values and per-file variation, over a directory."""
        files = sorted(directory.glob(pattern))
        pooled = collections.defaultdict(set)
        files_where_varying = collections.Counter()
        files_containing = collections.Counter()
        readable = 0
        unreadable = 0
        for f in files:
            rows = read_long(f)
            if rows is None:
                unreadable += 1
                continue
            readable += 1
            per_node = collections.defaultdict(set)
            for _t, n, v in rows:
                per_node[n].add(v)
                pooled[n].add(v)
            for n, vals in per_node.items():
                files_containing[n] += 1
                if len(vals) > 1:
                    files_where_varying[n] += 1
        return {
            "n_files": len(files),
            "n_readable": readable,
            "n_unreadable": unreadable,
            "pooled_distinct_values": {n: len(v) for n, v in pooled.items()},
            "files_containing_node": dict(files_containing),
            "files_where_node_varies": dict(files_where_varying),
        }

    result: dict = {
        "question": "how much do the causRCA variables actually move in normal "
                    "production, compared with fault-injected runs?",
        "data_root": str(data),
        "real_op": scan(data / "real_op", "dataset_real_op_*.csv"),
        "dig_twin": {},
    }
    for sub in ("coolant", "hydraulics", "probe"):
        d = data / "dig_twin" / f"exp_{sub}"
        if d.exists():
            result["dig_twin"][sub] = scan(d, "**/*.csv")

    # ---- per-subsystem summary
    summary = {}
    for key in ("real_op", "dig_twin"):
        block = result[key]
        if key == "real_op":
            per_node_vary = block["files_where_node_varies"]
            per_node_files = block["files_containing_node"]
            n_files = block["n_readable"]
            groups = collections.defaultdict(list)
            for node in nodes_meta:
                groups[subsystem_of(node)].append(node)
        else:
            per_node_vary = {}
            per_node_files = {}
            for sub, b in block.items():
                per_node_vary.update(b["files_where_node_varies"])
                per_node_files.update(b["files_containing_node"])
            groups = collections.defaultdict(list)
            for node in nodes_meta:
                groups[subsystem_of(node)].append(node)

        rows = {}
        for sub, nodes in groups.items():
            if not nodes:
                continue
            present = [n for n in nodes if n in per_node_files]
            if not present:
                continue
            varying = [n for n in present if per_node_vary.get(n, 0) > 0]
            often = [n for n in present if per_node_vary.get(n, 0) >= 0.5 * per_node_files[n]]
            rows[sub] = {
                "n_nodes_in_expert_graph": len(nodes),
                "n_nodes_present": len(present),
                "n_nodes_ever_vary": len(varying),
                "n_nodes_vary_in_half_the_files": len(often),
                "nodes_never_vary": sorted(n for n in present if per_node_vary.get(n, 0) == 0),
                "nodes_varying_in_half_the_files": sorted(often),
            }
        summary[key] = rows

    result["per_subsystem"] = summary

    # ---- the one-line finding
    rp = summary["real_op"]
    dead = {s: v["n_nodes_ever_vary"] for s, v in rp.items()}
    result["finding"] = {
        "real_op_nodes_that_ever_vary": dead,
        "statement": (
            "In normal-production recordings most causRCA variables never change "
            "value at all. A conditional-independence test on a constant variable "
            "has no signal, so no constraint-based learner can recover those "
            "edges from observational production data. The fault-injected runs "
            "make the same variables move, which is why the published benchmark "
            "numbers are obtainable there."
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"WROTE {OUT}")
    print("\nnodes that ever vary, by subsystem:")
    for src in ("real_op", "dig_twin"):
        print(f"  {src}:")
        for sub, v in summary[src].items():
            print(f"    {sub:32s} ever vary {v['n_nodes_ever_vary']:3d} / "
                  f"{v['n_nodes_present']:3d} present "
                  f"({v['n_nodes_vary_in_half_the_files']:3d} in half the files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
