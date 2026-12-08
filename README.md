# Causal Drift — CausalTwin

**Causal root-cause analysis with provable minimal fixes.**
SpectoV National Hackathon SNH'26 (AI track, problem SNH-AI-01).

Most ML models answer *"failure is 82% likely."* CausalTwin answers **why** —
and **what to do**:

> "Temperature is merely correlated; lowering speed by 7% prevents the failure;
> changing fan_rpm does nothing."

All code, data scripts, results, and the full write-up live in
[`causaltwin/`](causaltwin/) — see [`causaltwin/README.md`](causaltwin/README.md)
for setup, datasets, and the complete results table.

## What it does

1. **Causal discovery** — learns a causal graph from data (bootstrap PC +
   BIC orientation) with per-edge confidence.
2. **What-if simulation** — `do(X = x)` → predicted P(failure)
   (`causaltwin/src/simulator.py`, `whatif.py`).
3. **Minimal-fix engine** — cheapest intervention on controllable variables
   that pushes P(failure) below a threshold, robust across plausible graphs
   (`causaltwin/src/fix.py`).
4. **Ground-truth validation** — every number below is re-derived from
   `causaltwin/results/*.json` by `scripts/verify_*_claims.py`.

## Validation (headline numbers)

| Dataset | Type | Directed F1 |
|---|---|---|
| Synthetic pump (own SCM) | Known DAG, true counterfactuals | 1.000 (SHD 0) |
| causRCA (Fraunhofer IWU CNC lathe) | Real expert graph | 0.450 |
| Sachs 2005 (single-cell signalling) | Real 20-edge ground truth | 0.465 (PC baseline: 0.348) |
| Causal Chambers (wind tunnel hardware) | Randomised interventions, expert graph | 0.988 |

## Quick start

All commands run from this repo root; dataset downloads are checksum-verified
and not committed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r causaltwin/requirements.txt

# Fetch real datasets (SHA/MD5-verified), then regenerate all results (~25 min)
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_causrca.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_chamber.py
PYTHONWARNINGS=ignore bash causaltwin/scripts/run_all.sh

# UI (Streamlit, reads results/*.json; falls back to mock data with a banner)
cd causaltwin && streamlit run app.py
# Tests
.venv/bin/python -m pytest causaltwin/tests -q
```

## Repo map

```
causal-drift/
├── README.md          ← you are here
├── causaltwin/        ← everything (app.py, src/, scripts/, results/, tests/)
└── research/          ← cited research dossier behind the design
```

Canonical copy of this project. The private `causaltwin-snh26` repo is a
near-duplicate kept for hackathon submission history — do not contribute there.
