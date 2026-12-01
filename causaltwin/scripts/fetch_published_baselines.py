"""Save the causRCA authors' OWN published baseline numbers as a JSON file.

Source of truth (fetched, not transcribed from the paper's prose):
  https://raw.githubusercontent.com/causalgraph/causRCA/main/eval/cd/results/evaluation_results.csv

This is the file the authors' own eval/cd/cd_eval.py writes, so it is the
authoritative version of their Table 3. We use it instead of paraphrasing
the PDF so every comparison in the UI is traceable to a file.

The metric is castle's MetricsDAG, whose docstring defines a true positive as
"an edge estimated with correct direction", so F1 here is direction-sensitive
and comparable with our directed F1.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/fetch_published_baselines.py
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "published_baselines.json"

URL = ("https://raw.githubusercontent.com/causalgraph/causRCA/main/"
       "eval/cd/results/evaluation_results.csv")

# causRCA calls the hydraulics subsystem "hydraulic" in its results file.
NAME_MAP = {"hydraulic": "hydraulics", "coolant": "coolant", "probe": "probe",
            "full": "full"}

FIELDS = ("dataset", "model", "approach", "runtime", "fdr", "tpr", "fpr",
          "shd", "nnz", "precision", "recall", "F1", "gscore")


def main() -> int:
    with urllib.request.urlopen(URL, timeout=60) as fh:
        raw = fh.read().decode("utf-8", "replace")

    rows = []
    for row in csv.DictReader(io.StringIO(raw)):
        clean = {}
        for k, v in row.items():
            k = (k or "").strip()
            v = (v or "").strip()
            if k in FIELDS:
                clean[k] = v
        if not clean.get("dataset"):
            continue
        # numeric fields
        for k in ("runtime", "fdr", "tpr", "fpr", "precision", "recall", "F1", "gscore"):
            if k in clean:
                try:
                    clean[k] = float(clean[k])
                except ValueError:
                    clean[k] = None
        for k in ("shd", "nnz"):
            if k in clean:
                try:
                    clean[k] = int(float(clean[k]))
                except ValueError:
                    clean[k] = None
        clean["subsystem"] = NAME_MAP.get(clean["dataset"], clean["dataset"])
        rows.append(clean)

    payload = {
        "source_url": URL,
        "source": "causRCA authors' own evaluation_results.csv (the file their "
                  "eval/cd/cd_eval.py writes) - authoritative version of their "
                  "Table 3, not a transcription from the PDF",
        "metric": "castle MetricsDAG; a true positive is 'an edge estimated "
                  "with correct direction', so F1 is direction-sensitive and "
                  "comparable with our directed F1",
        "note": "all rows are the authors' UN-TUNED default configurations",
        "rows": rows,
        "best_per_subsystem": {},
    }

    by_sub: dict = {}
    for r in rows:
        if r["F1"] is None:
            continue
        cur = by_sub.get(r["subsystem"])
        if cur is None or r["F1"] > cur["F1"]:
            by_sub[r["subsystem"]] = r
    payload["best_per_subsystem"] = by_sub

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"WROTE {OUT}")
    for sub, r in by_sub.items():
        print(f"  {sub:12s} best published: {r['model']:14s} F1={r['F1']:.4f} "
              f"shd={r['shd']} nnz={r['nnz']} P={r['precision']:.4f} R={r['recall']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
