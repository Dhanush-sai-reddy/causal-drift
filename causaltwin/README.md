# CausalTwin

Causal root-cause analysis with provable fixes, for SpectoV National Hackathon SNH'26
(AI track, problem SNH-AI-01: "CausalTwin: AI That Discovers Why a System Is Failing").

Most ML models answer "failure is 82% likely". CausalTwin answers **why** and **what to do**:

> "temperature is merely correlated; lowering speed by 7% prevents the failure; changing fan_rpm
> does nothing."

## What it delivers

1. A causal graph learned from data, with per-edge confidence.
2. A what-if simulator: `do(X = x)` and the predicted P(failure).
3. A minimal-fix engine: the smallest, cheapest intervention on controllable variables that pushes
   P(failure) below a threshold.
4. Validation against ground truth, so the claims are provable rather than merely shown.

Two data sources:

- **Synthetic** (`src/synth.py`) - a pump with a known structural causal model we wrote ourselves.
  Lets us *prove* a fix works by applying it to the true SCM with the same exogenous noise.
- **causRCA** (`src/load.py`) - real CNC vertical-lathe data from Fraunhofer IWU with an
  expert-validated ground-truth causal graph, so graph recovery can be scored.

## Layout

```
causaltwin/
  data/                 raw causRCA + cached parquet
  results/              json outputs and figures
  src/
    simulator.py        CausalSimulator interface + Continuous/Discrete backends
    synth.py            synthetic SCM, true simulator, true counterfactual
    discover.py         bootstrap PC, stability filter, tier constraints
    load.py             causRCA loader and preprocessing
    model.py            discrete BN: fit CPTs, manual do(), inference
    fix.py              ancestors, subset search, cost model, bootstrap agreement
    baseline.py         correlation-based and ML-recourse baselines
    eval.py             F1, SHD, MAP@3, fix success rate, interventional check
  tests/
  app.py                Streamlit UI
```

## Setup

```bash
cd /home/dhanushsr/Downloads/hackathons/spectov
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  numpy pandas scipy scikit-learn networkx statsmodels matplotlib plotly \
  causal-learn dowhy streamlit pgmpy pytest pyarrow tqdm
```

## Running

Every command is run from the project root with warnings suppressed
(pgmpy/dowhy emit harmless SyntaxWarnings on import).

```bash
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/smoke_phase0.py
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py
```

## Conventions

- Every random process takes a seed (default 0); results are reproducible.
- Math is written in plain text, e.g. `cost = sum over i of c_i * |delta_i| / range_i`.
- Structure comes from data and explicit constraints only. No LLM is used to guess causal edges
  from variable names.
- Observational (`real_op`) and fault-injected (`dig_twin`) data are never pooled for structure
  learning.
- `fisherz` is used only on continuous data; boolean/categorical data uses `chisq` or `gsq`.
- All result numbers are written to `results/*.json` so the UI and slides read from files.

## Status

Phase 0 (setup) complete. See `results/phase0_versions.json`.
