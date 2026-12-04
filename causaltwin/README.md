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

Four datasets, and every number in this README is re-derived from
`results/*.json` by a script:
- **Synthetic pump**: an SCM we wrote, with a known DAG. Proves fixes work via
  true counterfactuals (same exogenous noise). SHD 0, directed F1 1.000.
- **causRCA**: real CNC vertical-lathe data from Fraunhofer IWU with an expert
  ground-truth graph. Directed F1 0.4500 on hydraulics without ever pooling
  fault data into structure learning.
- **Sachs 2005**: real single-cell signalling data, 20-edge ground-truth
  network. Directed F1 0.4651 against PC default 0.3478 on the same data.
- **Causal Chambers wind tunnel**: real hardware with randomised interventions
  and a 42-edge expert graph. Directed F1 0.9880, and the fix is verified
  against runs the experimenters actually performed.
- **UI**: a Streamlit app reading results/*.json (falls back to
  results/mock/ with a visible MOCK DATA banner).

## Layout (all in `causaltwin/`, single tree)
```
causaltwin/
  app.py                  Streamlit UI
  src/
    simulator.py          CausalSimulator interface (CONTRACT section 5)
    synth.py              synthetic SCM + true counterfactual
    discover.py           bootstrap PC stability + BIC orientation (GES optional)
    fix.py                minimal-fix engine
    baseline.py           correlation + ML-recourse baselines
    eval.py               graph + fix metrics
    eval_real.py          interventional AUROC/Brier, MAP@3, fixes
    model.py              DiscreteBNSimulator + manual do()
    load.py               causRCA loader (long->wide 500ms grid)
    oracle.py             expert-graph simulator (semi-synthetic)
    discover_real.py      PC for real_op data (GES optional)
    chamber.py            Causal Chambers wind-tunnel loader + effect-test learner
  scripts/
    run_synth.py          Phase 1: synthetic pump headline experiment
    run_regimes.py        Stream B: 3-regime causRCA graph experiment
    finalize_gate_b.py    writes results/causrca_graph.json
    run_sachs.py          second real dataset (Sachs 2005) benchmark
    run_chamber_fix.py    chamber fix engine, baselines, arm validation
    chamber_sem.py        local linear SEM with do() and P(fail)   [src/]
    download_causrca.py   fetch causRCA, verify the published MD5
    download_chamber.py   fetch Causal Chambers, verify the published MD5
    verify_doc_claims.py  re-derive every number quoted in the pitch docs
    verify_chamber_claims.py  same, for the chamber writeup
    make_figures.py       the slide figures
    make_chamber_figure.py the chamber figure
    make_dead_zone_figure.py  the observational-dead-zone figure
    # analysis and audit, not part of the headline pipeline
    views.py               UI adapter: results/*.json -> renderable objects  [src/]
    analyze_dead_zone.py   measures the observational dead zone in causRCA
    check_metric_comparability.py  proves which of our metrics matches the paper's
    fetch_published_baselines.py    pulls the causRCA authors' own results CSV
    run_tuning.py          alpha x threshold x CI-test sweep on causRCA
    compare_causrca_learner.py  learner comparison on causRCA
    compare_sachs_prep.py        Sachs preprocessing sensitivity
    compare_chamber_rules.py    the chamber rule ablation
    make_mock.py           stand-in results so the UI boots before the pipeline runs
    # exploratory only, not used in any reported result
    check_tuebingen_pairs.py
    experiment_probe.py
    run_chamber.py        third real dataset (Causal Chambers wind tunnel)
    make_figures.py       slide figures
    run_all.sh            regenerate every results JSON
  results/
    synth_graph.json      graph metrics (SHD=0, directed F1=1.0)
    synth_fix.json        5-method fix comparison (causal, correlation, ML-recourse, do-nothing, random lever) + success_vs_budget curve
    synth_demo_case.json  one worked example
    synth_summary.json    headline metrics
    causrca_graph.json    Gate B results (directed F1, comparisons)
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

From the repository root (the directory containing `causaltwin/`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r causaltwin/requirements.txt
```

Or with `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r causaltwin/requirements.txt
```

`run_all.sh` finds the interpreter itself: it uses `$PYTHON` if you set it,
otherwise `.venv/bin/python`, otherwise whatever `python3` is on your PATH.
So an activated conda or uv environment works without changing anything.

Then fetch the two datasets and regenerate every result:

```bash
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_causrca.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_chamber.py
PYTHONWARNINGS=ignore bash causaltwin/scripts/run_all.sh
```

The full run takes about 25 minutes, most of it the synthetic proof suite.
`bash causaltwin/scripts/run_all.sh b` reproduces just the causRCA results in
about a minute.

## Data

The datasets are not in the repo. Both download scripts verify the checksum the
publisher publishes, so a corrupted or substituted download cannot silently
change a result.

```bash
# causRCA - Zenodo record 15876410, Apache-2.0, 3.6 MB
# dataset_causRCA.zip, md5 5d57a40184697a4c2bf9eef7c385ebb5
# 94-node expert graph with 113 edges, 170 normal-operation recordings,
# 106 fault-injected recordings.
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_causrca.py

# Causal Chambers wind tunnel - Nature Machine Intelligence 2025, CC BY 4.0
# wt_validate_v1.zip, md5 bde214eb50abc801307bf7d4aadcafc9
# 28 randomised-intervention experiments, 23,449 rows, 32 sensors.
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_chamber.py
```

Both land in `causaltwin/data/`. The synthetic pump needs no download; its
data is generated by `scripts/run_synth.py`.

Sources:
- causRCA: Mehling, Pieper, Lueke, Dobelt, Ihlenfeldt, "causRCA: Real-World
  Dataset for Causal Discovery and Root Cause Analysis in Machinery",
  Procedia CIRP 139, 2026. doi:10.5281/zenodo.15876410
- Causal Chambers: Gamella, Peters, Buhlmann, "Causal chambers as a real-world
  physical testbed for AI methodology", Nature Machine Intelligence, 2025.
  doi:10.1038/s42256-024-00964-x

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

# Second real dataset (Sachs 2005) and third (Causal Chambers wind tunnel)
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_sachs.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber_fix.py

# Or regenerate everything (about six minutes; the synthetic pump is the slow part)
bash causaltwin/scripts/run_all.sh

# Stream C (UI)
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py --server.port 8501
```

### Checking the claims

```bash
# Every number quoted in the pitch docs is re-derived from results/*.json
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_doc_claims.py

# Every number quoted in the chamber writeup is re-derived the same way
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_chamber_claims.py

# The UI runs with no exception and the headline numbers are on screen
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/test_app_e2e.py
```

`verify_doc_claims.py` and `verify_chamber_claims.py` exit non-zero if any
quoted number stops matching the result files.

## Research and disclosure documents

| document | what it is for |
|---|---|
| `docs/chamber_analysis.md` | the Causal Chambers writeup: why that testbed, why not PC, the ablation, the robustness checks, the fix engine, the fair comparison, and the limitations |
| `docs/benchmark_analysis.md` | the observational dead zone in the causRCA benchmark, with the variation audit that supports it |
| `docs/scalability.md` | measured cost on every dataset, where the limits are, and the extrapolation to a larger machine |
| `docs/dependencies.md` | disclosure: datasets, licences, checksums, every library, and what we implemented ourselves |
| `docs/demo_script.md` | the 90-second demo, with a fallback for every beat |
| `docs/judge_qa.md` | twelve hard questions with honest answers |
| `docs/limitations.md` | what this cannot do |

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
- `results/synth_fix.json` — 5-method fix comparison (causal, correlation, ML-recourse, do-nothing, random lever) + success_vs_budget curve
- `results/synth_demo_case.json` — one worked example
- `results/synth_summary.json` — headline metrics
- `results/causrca_graph.json` — Gate B results (3 regimes + published baseline comparison)
- `results/causrca_regimes.json` — per-subsystem per-regime metrics
- `results/causrca_validation.json` — interventional AUROC/Brier/MAP@3, fixes (negative result, see notes)
- `results/sachs_benchmark.json` — second real dataset (Sachs 2005): PC default vs our stability method vs ground truth, plus GES ablations
- `results/chamber_graph.json` — third real dataset (Causal Chambers wind tunnel): 42-edge ground truth, randomised-intervention effect test F1 0.9880 (SHD 1) plus the rule ablation table
- `results/sachs_prep_sensitivity.json` — unsupervised preprocessing sensitivity for Sachs (raw/z-score/rank-Gaussian/log1p)
- `results/causrca_learner_comparison.json` — our stability/BDeu learner on dig_twin vs the authors' PC vote (negative result on F1, better SHD)
- `results/figures/*.png` — slide figures

## Gate status
- **Gate A: PASSED.** Graph SHD=0 / directed F1=1.0. Causal fix success 1.000
  [1.000, 1.000] vs correlation 0.995 / ml_recourse 0.056 / random_lever 0.167 /
  do_nothing 0.000 (641 cases each). Success-vs-budget (150 cases): 0.120 at
  ±3%, 0.293 at ±5%, 0.793 at ±10%, 0.933 at ±15%, 1.000 at ±20%.
- **Gate B: PASSED.** Best **directed** F1 0.4500 >= 0.25 threshold. This is the
  *same metric* the causRCA paper reports (verified against the authors' own
  `castle` library: max abs diff 0.0000), so the comparison is apples-to-apples.
  - Hydraulics: directedF1 real_op=0.0000 dig_twin=0.4500 pooled=0.4500 published PC=0.40 → **competitive / above** (no published CI)
  - Coolant:    directedF1 real_op=0.0000 dig_twin=0.3636 pooled=0.3636 published PC=0.29 → **competitive / above** (no published CI)
  - Recording-level resampling (20 subsets of 80% of the fault runs):
    hydraulics mean 0.4186, at/above published 17/20; coolant mean 0.3514,
    20/20; **probe mean 0.3501, only 6/20** - our full-set probe score is the
    resamples range from 0.2564 to 0.4737; only 6 of 20 reach the published
    0.37 baseline.
    We report this rather than quote the point estimate alone.
  - Probe:      directedF1 real_op=0.2609 dig_twin=0.3200 pooled=0.3200 published PC=0.3704 → below
  - (Skeleton/adjacency F1 is higher but is NOT comparable to the paper; it is
    reported separately in `results/causrca_tuning.json` and never used as the headline.)
- Honest finding: real_op is near steady-state (only 2 of 17 hydraulics variables
  ever vary). dig_twin fault-injected data recovers the graph; real_op alone does not.
  Regime (ii) dig_twin-only is our headline (CONTRACT-compliant, no pooling).
- **Interventional validation on causRCA is a negative result, not a win.** The
  target alarm is constant in real_op and `Hyd_Pressure` is a rail (10000) that
  appears *after* the alarm in fault runs, so P(alarm | do(cause)) is not reliably
  estimable. The valid interventional test is the synthetic SCM (ground-truth
  counterfactuals), where our method is exact. See `results/causrca_validation.json`.
- **Second real dataset: Sachs 2005.** 7466 real single-cell measurements, 11
  phosphoproteins, 20-edge ground-truth network. Our PC-bootstrap stability
  selection + BIC orientation reaches directed F1 **0.4651** (SHD 24) vs standard
  PC default **0.3478** (SHD 57) on the same data — a 58% SHD reduction. GES is
  kept as an ablation (GES alone 0.2041 / SHD 48; our method + GES union 0.3448 /
  SHD 47) and is off by default. Reproduce with `scripts/run_sachs.py`; numbers in
  `results/sachs_benchmark.json`.
- **Third real dataset: Causal Chambers wind tunnel (Nature MI 2025).** 28 randomised
  binary-intervention experiments, 23,449 rows, 42-edge ground-truth graph. Our
  randomised-intervention effect test (two-sample KS with Bonferroni over all 308
  tests, both fixed before scoring) reaches directed F1 **0.9880** (P 1.0000,
  R 0.9762, SHD 1, zero spurious) against the authors' graph. Same rule with a
  Welch t test scores 0.8533; the previously shipped Welch + BH-FDR rule scores
  0.7500. Leave-one-experiment-out F1 stays in [0.9500, 0.9880] (28 fits) and a
  30-shuffle label permutation gives mean F1 0.0031 (max 0.0465), so the score is
  neither one-experiment-driven nor noise. Caveat: the design randomises only
  manipulable variables and the true
  graph is source-sink shaped, so direction is identifiable by construction; this
  measures effect detection, not PC-style orientation from observational data.
  Reproduce with `scripts/run_chamber.py`; numbers in `results/chamber_graph.json`.
