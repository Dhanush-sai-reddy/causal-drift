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

## Layout (each stream is its own git worktree/branch)
```
spectov/                          Stream A: main tree, branch stream-a
  causaltwin/src/simulator.py     CausalSimulator interface (CONTRACT section 5)
  causaltwin/src/synth.py         synthetic SCM + true counterfactual
  causaltwin/src/discover.py      bootstrap PC + GES, stability selection
  causaltwin/src/fix.py           minimal-fix engine
  causaltwin/src/baseline.py      correlation + ML-recourse baselines
  causaltwin/src/eval.py          graph + fix metrics
  causaltwin/scripts/run_synth.py headline experiment
  causaltwin/results/synth_*.json outputs
  causaltwin/tests/*.py           tests

../ct-real/                       Stream B: branch stream-b
  causaltwin/src/load.py          causRCA loader (long->wide 500ms grid)
  causaltwin/src/model.py         DiscreteBNSimulator + manual do()
  causaltwin/src/oracle.py        expert-graph simulator (semi-synthetic)
  causaltwin/src/eval_real.py     interventional AUROC/Brier, MAP@3, fixes
  causaltwin/results/causrca_*.json outputs

../ct-ui/                         Stream C: branch stream-c
  causaltwin/app.py               Streamlit UI
  causaltwin/results/mock/*.json  mock results (flagged mock: true)
  causaltwin/scripts/run_all.sh   regenerate every results JSON
  causaltwin/docs/*.md            demo script, limitations, judge Q&A
  README.md                       this file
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
# Stream A (synthetic + fix engine)
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py

# Stream B (causRCA validation) -- run from ../ct-real
PYTHONWARNINGS=ignore .venv/bin/python -c "
import sys; sys.path.insert(0,'causaltwin')
from src import eval_real
eval_real.run_all(subsystem='hydraulics', seed=0)
"

# Stream C (UI)
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run ct-ui/causaltwin/app.py
```

Or regenerate everything:
```bash
bash ct-ui/causaltwin/scripts/run_all.sh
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
See CONTRACT section 5: results/synth_graph.json, results/synth_fix.json,
results/causrca_graph.json, results/causrca_validation.json.

## Status
- Stream A: DONE. GATE A passed: graph SHD=0 / directed F1=1.0; causal fix success
  1.000 [1.000,1.000] vs correlation 0.995 / ml_recourse 0.056 (641 cases).
- Stream B: GATE B NOT MET. real_op is near steady-state (2/17 hydraulics vars
  vary); best directed F1 Hydraulics 0.0, Coolant 0.154 (< 0.25). Reported
  honestly in results/causrca_graph.json. Oracle validation (expert graph) in
  results/causrca_validation.json.
- Stream C: UI + mock data done; regenerate mock with run_all.sh when real
  results exist.
