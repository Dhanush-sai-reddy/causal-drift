# CausalTwin

Causal root-cause analysis with provable fixes, for SpectoV National Hackathon SNH'26
(AI track, problem SNH-AI-01: "CausalTwin: AI That Discovers Why a System Is Failing").

Most ML models answer "failure is 82% likely". CausalTwin answers **why** and **what to do**:

> "temperature is merely correlated; lowering speed by 7% prevents the failure; changing fan_rpm does nothing."

## What it delivers
1. A causal graph learned from data, with per-edge confidence.
2. A what-if simulator: `do(X = x)` -> predicted P(failure).
3. A minimal-fix engine: cheapest intervention on controllable variables that pushes P(failure) below a threshold, robust across plausible graphs.
4. Validation against ground truth so claims are provable.

Two data sources:
- **Synthetic** (Stream A): a pump with a known SCM we wrote. Proves fixes work via true counterfactuals (same exogenous noise).
- **causRCA** (Stream B): real CNC vertical-lathe data from Fraunhofer IWU with an expert ground-truth graph. Scores graph recovery.
- **UI** (Stream C): Streamlit app reading results/*.json (falls back to results/mock/ with a visible MOCK DATA banner).

## Layout (all in `causaltwin/`, single tree)
```
causaltwin/
  app.py                  Streamlit UI
  src/
    simulator.py          CausalSimulator interface (CONTRACT section 5)
    synth.py              synthetic SCM + true counterfactual
    discover.py           bootstrap PC + GES, stability selection
    fix.py                minimal-fix engine
    baseline.py           correlation + ML-recourse baselines
    eval.py               graph + fix metrics
    eval_real.py          interventional AUROC/Brier, MAP@3, fixes
    model.py              DiscreteBNSimulator + manual do()
    load.py               causRCA loader (long->wide 500ms grid)
    oracle.py             expert-graph simulator (semi-synthetic)
    discover_real.py      PC/GES for real_op data
  scripts/
    run_synth.py          Phase 1: synthetic pump headline experiment
    run_regimes.py        Stream B: 3-regime causRCA graph experiment
    finalize_gate_b.py    writes results/causrca_graph.json
    make_figures.py       slide figures
    run_all.sh            regenerate every results JSON
  results/
    synth_graph.json      graph metrics (SHD=0, directed F1=1.0)
    synth_fix.json        3-method fix comparison + success_vs_budget curve
    synth_demo_case.json  one worked example
    synth_summary.json    headline metrics
    causrca_graph.json    Gate B results (adjacency F1, comparisons)
    causrca_regimes.json  per-subsystem per-regime metrics
    causrca_validation.json interventional AUROC/Brier/MAP@3
    figures/*.png         slide figures
  tests/
    test_synth.py         synthetic SCM tests
    test_fix.py           fix engine tests
    test_load.py          causRCA loader tests
    test_model.py         simulator tests
    test_app.py           Streamlit UI smoke tests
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
Every command is run from the project root with `PYTHONWARNINGS=ignore`
(pgmpy/dowhy emit harmless SyntaxWarnings on import).

```bash
# Tests
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q

# Stream A (synthetic + fix engine)
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py

# Stream B (causRCA graph experiment)
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/finalize_gate_b.py

# Or regenerate everything:
bash causaltwin/scripts/run_all.sh

# Stream C (UI)
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py --server.port 8501
```

## Conventions (hard rules)
- Every random process takes a seed (default 0); results reproducible; seed stored in every results file.
- Math in plain text: `cost = sum over i of c_i * |delta_i| / range_i`. No Unicode math symbols.
- Structure from data + explicit constraints only. No LLM guessing edges from names.
- Never pool real_op (observational) with dig_twin (fault-injected) for structure learning.
- `fisherz` only on continuous data; `chisq`/`gsq` for discrete.
- Never invent numbers: missing/N/A values are null.
- All figures read from results/*.json; no hardcoded numbers in UI text.

## Results JSON contract
- `results/synth_graph.json` — graph + metrics (SHD=0, directed F1=1.0)
- `results/synth_fix.json` — 3-method fix comparison + success_vs_budget curve
- `results/synth_demo_case.json` — one worked example
- `results/synth_summary.json` — headline metrics
- `results/causrca_graph.json` — Gate B results (3 regimes + published baseline comparison)
- `results/causrca_regimes.json` — per-subsystem per-regime metrics
- `results/causrca_validation.json` — interventional AUROC/Brier/MAP@3, fixes
- `results/figures/*.png` — slide figures

## Gate status
- **Gate A: PASSED.** Graph SHD=0 / directed F1=1.0. Causal fix success 1.000
  [1.000, 1.000] vs correlation 0.995 / ml_recourse 0.056 (641 cases).
- **Gate B: PASSED.** Best adjacency F1 0.6207 >= 0.25 threshold.
  - Hydraulics: adjF1 real_op=0.0 dig_twin=0.6207 pooled=0.6207 published PC=0.40
  - Coolant:    adjF1 real_op=0.0 dig_twin=0.5385 pooled=0.5385 published PC=0.29
  - Probe:      adjF1 real_op=0.3158 dig_twin=0.4000 pooled=0.4000 published PC=0.37
- Honest finding: real_op is near steady-state (only 2 of 17 hydraulics variables
  ever vary). dig_twin fault-injected data recovers the graph; real_op alone does not.
  Regime (ii) dig_twin-only is our headline (CONTRACT-compliant, no pooling).
