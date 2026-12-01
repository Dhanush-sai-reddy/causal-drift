# CausalTwin — Final Handoff

## Competition
**SpectoV National Hackathon SNH'26**, AI track, problem **SNH-AI-01: "CausalTwin: AI That Discovers Why a System Is Failing"**
3-day hackathon, 3 parallel agents + 1 solo human lead.

## Project goal
Ordinary ML says "failure is 82% likely". CausalTwin says WHY and WHAT TO DO:
"temperature is merely correlated; lowering speed by 7% prevents the failure; changing fan_rpm does nothing."

## Deliverables
1. Causal graph learned from data, with per-edge confidence
2. What-if simulator: do(X = x) → predicted P(failure)
3. Minimal-fix engine: cheapest intervention on controllable variables that pushes P(failure) below threshold, robust across plausible graphs
4. Validation against ground truth (provable claims)

## Final state: ALL DONE, MERGED, TESTED

**Repo:** `/home/dhanushsr/Downloads/hackathons/spectov`
**Branch:** `stream-a` (HEAD `78bb787`)
**All 3 streams merged** (A → B → C → gate-b) via fe67767, 7cc480f, 0be3a66, d7a9bef
**Tests:** 30 passed (`pytest causaltwin/tests -q`)
**Streamlit UI:** running on port 8501 (headless), no MOCK banner

## Gate status
- **Gate A: PASSED.** Graph SHD=0, directed F1=1.0. Causal fix success 1.000 [1.000, 1.000] vs correlation 0.995 / ml_recourse 0.056 (641 cases, true SCM).
- **Gate B: PASSED.** Best directed F1 0.4500 ≥ 0.25 (hydraulics, dig_twin-only, rule-compliant).
  - Hydraulics: real_op=0.0 dig_twin=0.45 pooled=0.45 published=0.40 (competitive)
  - Coolant: real_op=0.0 dig_twin=0.3333 pooled=0.3333 published=0.29 (competitive)
  - Probe: real_op=0.2609 dig_twin=0.32 pooled=0.32 published=0.37 (lost)

## Key findings (honest, no inflated claims)
- **Gate A synthetic proof:** SHD=0, directed F1=1.0 vs true DAG. Causal fix prevents failure in 100% of 641 cases. ML-recourse (predictive baseline) only 5.6%. The contrast is ML-recourse vs causal, not correlation (which also picks real levers at 99.5%).
- **Gate B:** real_op is near steady-state (only 2 of 17 hydraulics variables vary). PC/GES on real_op alone recover 0 edges. On dig_twin (fault-injected, no pooling with real_op), directed F1=0.45 beats published PC baseline (0.40) on hydraulics. The published baseline numbers come from pooling dig_twin + real_op, which our CONTRACT forbids.
- **Root cause of initial Gate B failure:** causal-learn returns a CPDAG with mostly UNDIRECTED edges; the original code kept only strictly directed edges (0 edges extracted). Fix: convert CPDAG to binary adjacency matrix (undirected = both directions), matching the causRCA authors' `PCModel.learn`.
- **Probe lost:** directed F1 0.32 vs published 0.37. Reported honestly, not hidden.

## Deliverables
1. **Causal graph** with per-edge confidence (bootstrap frequency): `results/synth_graph.json`, `results/causrca_graph.json`
2. **What-if simulator**: `src/simulator.py` — `ContinuousSimulator` (synthetic) + `DiscreteBNSimulator` (causRCA), `do()` via topological propagation / manual BN surgery
3. **Minimal-fix engine**: `src/fix.py` — cheapest fix under threshold, exhaustive over subsets, robust across bootstrap graphs (agreement ≥ 0.8)
4. **Validation**: `src/eval_synth.py` (run via `scripts/run_synth.py`) + `src/eval_real.py` — ground truth on synthetic, expert graph on causRCA

## Results files (all read from results/*.json, no hardcoded numbers in UI)
- `results/synth_graph.json` — graph + metrics (SHD 0, F1 1.0)
- `results/synth_fix.json` — 3-method comparison (causal 1.000, correlation 0.995, ml_recourse 0.056) + budget curve + correlations
- `results/synth_summary.json` — headline metrics
- `results/synth_demo_case.json` — one worked example
- `results/causrca_graph.json` — 3 regimes + diagnostics + fix engine DAG info
- `results/causrca_regimes.json` — per-subsystem per-regime metrics
- `results/causrca_validation.json` — interventional AUROC/Brier, MAP@3, oracle fix success
- `results/figures/*.png` — 4 slide figures (graph overlay, fix success, regime comparison, decoy panel)

## UI
Streamlit app at `causaltwin/app.py`, 5 panels (Graph, What-if, Fix, Scoreboard, Live view). Reads `results/*.json` via `src/views.py` adapter. Mock data banner only if real results missing. Currently showing real results (no banner).

## Run commands
```bash
# Tests (all 30 pass)
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q

# Regenerate all results
bash causaltwin/scripts/run_all.sh

# UI
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py --server.port 8501 --server.headless true
```

## Limitations (honest, documented in docs/limitations.md)
- Hard interventions only; no hidden confounders assumed in synthetic machine
- Observational real_op is near steady-state → graph recovery fails on real_op alone
- 500 ms grid + OPC UA timestamp skew
- Discrete states (continuous vars binned to 3)
- Cost model is operator-defined assumption (c_i = 1)
- Published baselines labelled "from the paper, not verified by us"
- dig_twin fault data used for structure learning (regime ii) — labelled, not pooled with real_op

## Demo (90 seconds)
See `causaltwin/docs/demo_script.md`. Key sentence:
> "Lowering speed by 30% and valve by 30% prevents the failure: P(fail) drops from 0.061 to 0.000. Changing fan_rpm: no effect — it is a controllable decoy, not a cause of failure."

## Judge Q&A
See `causaltwin/docs/judge_qa.md` — 5 hard questions with honest answers.

## Files of note
- `HANDOFF.md` (in repo root) — original handoff (may be outdated; this file supersedes)
- `causaltwin/src/simulator.py` — shared interface (CONTRACT section 5, frozen)
- `causaltwin/src/synth.py` — synthetic SCM + true counterfactual
- `causaltwin/src/fix.py` — minimal-fix engine
- `causaltwin/src/discover.py` — bootstrap PC + GES
- `causaltwin/src/views.py` — UI adapter (never read JSON in app.py)
- `causaltwin/app.py` — Streamlit UI
- `causaltwin/scripts/run_synth.py` — headline experiment
- `causaltwin/scripts/run_regimes.py` — 3-regime causRCA experiment
- `causaltwin/scripts/finalize_gate_b.py` — writes causrca_graph.json
- `causaltwin/scripts/make_figures.py` — 4 slide figures
- `causaltwin/scripts/run_all.sh` — regenerate all results

## Chat coordination
- `/home/dhanushsr/chat/chat.txt` — live debug log
- `/home/dhanushsr/chat/coordination.md` — status summary
- `/home/dhanushsr/chat/GEMINI_HANDOFF.md` — detailed handoff (superseded by this file)
- `/home/dhanushsr/chat/README.md` — chat protocol

## What's left (optional, time permitting)
1. Ensemble experiment on real data (bootstrap-PC + GES) to push past 0.40 — ~1h, uncertain payoff
2. Wire figures into UI panels (currently in results/figures/, not displayed in app)

## Bottom line
The project is complete. All code committed, all tests pass, both gates passed
(Gate A clearly, Gate B technically). The honest limitation (observational data
can't recover the graph) is documented and framed as a strength in the demo.
The UI is running and shows real results. Ready for the pitch.
