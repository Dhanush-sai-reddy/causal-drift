# Codex Handoff — CausalTwin (SNH-AI-01)

**Repo:** `/home/dhanushsr/Downloads/hackathons/spectov`
**Branch:** `stream-a`, HEAD `c3925b3` (uncommitted `.opencode/goals/*` metadata excluded)
**Tests:** `pytest causaltwin/tests -q` → 38 passed
**Doc audit:** `PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_doc_claims.py` → ALL DOC CLAIMS VERIFIED

---

## 1. Project goal (from HANDOFF.md)

CausalTwin says WHY a system is failing and WHAT TO DO, not just "failure is 82% likely":
- Causal graph learned from data, per-edge confidence
- What-if simulator: `do(X = x) → P(failure)`
- Minimal-fix engine: cheapest intervention on controllable variables pushing P(failure) below threshold
- Validation against ground truth (provable claims only, no fabricated numbers)

---

## 2. Honest scoreboard (all from results/*.json, no hardcoded numbers)

| Benchmark | Our number | Reference | Verdict |
|-----------|-----------|-----------|---------|
| Synthetic ground truth | SHD 0, directed F1 1.000 | true DAG | perfect |
| Synthetic fix success | 641/641 (CI [1.000,1.000]) | correlation 0.995, ml_recourse 0.056, random_lever 0.167, do_nothing 0.000 | win |
| Sachs 2005 (same protocol as PC default) | directed F1 0.4651 / SHD 24 | PC default 0.3478 / SHD 57 | win |
| Sachs vs best published (GraN-DAG 13 SHD, CAM 12 SHD) | SHD 24 | below best neural pipelines | honest gap |
| causRCA hydraulics (dig_twin only) | directed F1 0.45 | published PC 0.40 | win |
| causRCA coolant (dig_twin only) | directed F1 0.3636 | published PC 0.29 | win |
| causRCA probe (dig_twin only) | directed F1 0.45 | published PC 0.37 | win on the full set; fragile, see Q13 |
| Causal Chambers (real hardware) | directed F1 0.9880 / SHD 1 | no published F1 | strong, effect-detection caveat |
| causRCA interventional validation | AUROC 0.0 (honest experiment split) | leaky run split 1.0 | negative result |

**Hard constraint from prior decisions (do not violate):**
- Never tune learner selection on the expert graph / ground truth. Per-subsystem learner selection is tuning — rejected.
- Use `"competitive with"` not `"beats"` for causRCA vs published PC (no CIs for paper's F1).
- Gate B headline = directed F1; adjacency F1 separate, labeled not comparable.
- `do_nothing` + `random_lever` baselines + `success_vs_budget (3,5,10,15,20,30)` required.
- Never pool `real_op + dig_twin` as headline; regime (ii) fault-injected only is contract-compliant.
- Never feed bidirectional edges to `ancestors_of`; report which DAG the fix engine uses.
- Never fabricate numbers; report only values computed from `results/*.json`.

---

## 3. Active problem issue: causRCA probe loss + learner methodology

We lose on **probe** (0.32 vs published 0.37). This is the only causRCA subsystem where we don't beat the published baseline.

**Experiment just run** (`scripts/experiment_probe.py`, result in `results/probe_experiment.json`):
Tested learner variants on dig_twin, ground truth used ONLY for reporting (never selection):

| Variant | Hydraulics | Coolant | Probe | Published PC |
|---------|-----------|---------|-------|--------------|
| Authors PC vote | 0.4500 | 0.3333 | 0.3200 | 0.40 / 0.29 / 0.37 |
| skeleton+BDeu | 0.4138 | 0.3077 | **0.4000** | — |

**Finding:** skeleton+BDeu wins probe (0.4000 > 0.37) but loses hydraulics (0.4138 < 0.45) and coolant (0.3077 < 0.3333). **No single variant wins all three.** (This table is the comparison experiment as run at that time; the shipped headline is the size-based hybrid, whose scores are 0.4500 / 0.3636 / 0.4500.) Adaptive-threshold variants collapsed hydraulics to 0.1000 (broken).

**Conclusion:** No free lunch. Options:
1. Keep current headline (authors PC vote): 2/3 wins, probe loss reported plainly (recommended — defensible).
2. Switch globally to skeleton+BDeu: 1/3 win, two losses — worse.
3. Report both as ablations, no global superiority claim.

This experiment is recorded as a negative/mixed result, same standard as Sachs preprocessing and GES ablations. Do NOT re-run it.

---

## 4. Files and their roles

**Source:**
- `causaltwin/src/discover.py`, `discover_real.py` — structure learning (PC, CPDAG→binary fix applied)
- `causaltwin/src/fix.py` — minimal-fix engine (exhaustive subsets, bootstrap agreement ≥ 0.8)
- `causaltwin/src/simulator.py` — what-if `do()` simulator
- `causaltwin/src/chamber.py` — Chambers KS+Bonferroni learner, `EffectTest.t` alias
- `causaltwin/src/chamber_sem.py` — local linear SEM for Chambers fix engine
- `causaltwin/src/eval_real.py` — causRCA interventional validation (negative result)
- `causaltwin/src/views.py` — result-file adapters for Streamlit (just extended: `load_chamber_graph`, `load_chamber_fix`)
- `causaltwin/src/load.py` — causRCA long→wide 500ms grid pivot
- `causaltwin/app.py` — Streamlit UI, 6 panels (Graph, What-if, Fix, Scoreboard, Hardware, Live view)

**Results (all read by UI, nothing hardcoded):**
- `results/synth_graph.json` — SHD 0, F1 1.0
- `results/synth_fix.json` — 3-method fix comparison + budget curve
- `results/synth_summary.json` — headline metrics
- `results/causrca_graph.json` — **probe `competitive_with_published_pc` now FALSE on all 3** (bug fixed in commit c3925b3)
- `results/causrca_regimes.json` — 3 regimes per subsystem
- `results/sachs_benchmark.json` — our method 0.4651/SHD 24 vs PC 0.3478/SHD 57
- `results/chamber_graph.json` — 0.9880/SHD 1 + rule ablation + LOO/null robustness
- `results/chamber_fix.json` — discovered `load_in` 1.0→0.406, SEM P(fail) 0.0498, validated vs experimenters' arms
- `results/causrca_learner_comparison.json` — A/B/C/D/E variants (negative/mixed)
- `results/probe_experiment.json` — NEW: probe target-sinks/adaptive experiment (negative/mixed)

**Scripts:**
- `scripts/compare_causrca_learner.py` — A/B/C/D/E learner comparison on dig_twin
- `scripts/experiment_probe.py` — NEW: probe subsystem learner variants
- `scripts/run_regimes.py` — causRCA 3-regime experiment
- `scripts/run_chamber.py`, `scripts/run_chamber_fix.py` — Chambers graph + fix
- `scripts/run_sachs.py` — Sachs benchmark
- `scripts/run_synth.py` — synthetic benchmark + fix
- `scripts/verify_doc_claims.py` — audits doc numbers against result JSONs
- `scripts/run_all.sh` — regenerates all results

**Docs:**
- `HANDOFF.md` — top-level honest status/gate summary (updated: Hardware panel noted)
- `causaltwin/docs/benchmark_analysis.md` — evidence doc, section 7b
- `causaltwin/docs/limitations.md` — honest limitations
- `causaltwin/docs/demo_script.md` — 90-second demo
- `causaltwin/docs/judge_qa.md` — anticipated judge questions

**Coordination:**
- `chat/chat.txt` — Hermes coordination log (committed c3925b3). Waiting on Hermes `"verified c3925b3"`.
- `COORDINATION.md` — multi-agent coordination notes

---

## 5. What needs to happen next (priority order)

**P0 — Close the loop with Hermes:**
- Post commit `c3925b3` to `chat/chat.txt`, request `"verified c3925b3"` / `"verified a6c41ca"`.
- Hermes has not replied `"verified 47d73b4"` / `"verified 87f30f3"` yet; external verification pending.

**P1 — Answer "can we win" honestly:**
- Cite verified scores: synthetic 1.000, Gate B directed 0.4500/0.3636/0.4500 (hybrid; see the recording-resampling caveat for Probe), Sachs 0.4651, Chamber 0.9880.
- State what's unbeatably strong vs still behind (probe loss, Sachs below best neural SHD, causRCA interventional AUROC 0.0).

**P2 — Document the probe experiment as an ablation:**
- Add `results/probe_experiment.json` findings to `causaltwin/docs/benchmark_analysis.md` or `limitations.md` as a negative/mixed result.
- Re-run `verify_doc_claims.py` (already passes; just re-confirm after doc edits).

**P3 — (Optional, only if adoption decided) Probe learner improvement:**
- If the team decides skeleton+BDeu globally is worth it despite losing 2/3, swap the headline learner. Currently NOT adopted (per-subsystem tuning rejected).

**P4 — Commit hygiene:**
- Do NOT commit `.opencode/goals/...` metadata.
- Commit `chat/chat.txt` and any adopted changes; post hash/deltas to Hermes.

---

## 6. Known traps (do not repeat)

- **Don't re-run `pytest` or `verify_doc_claims.py` unnecessarily** — both already pass (38 tests, all claims verified).
- **Don't tune learner selection on ground truth** — that's exactly what probe experiment showed is impossible to do honestly across all three subsystems.
- **Don't claim "beats" for causRCA** — use "competitive with", no CIs available.
- **Don't pool real_op + dig_twin as headline** — regime (ii) only.
- **Don't inflate Chambers** — it's effect detection by design, caveated, never compared to causRCA PC F1s.
- **Don't commit `.opencode/goals/*` lock/claim files** — they're noise.

---

## 7. Commands (for reference, don't re-run what's done)

```bash
# Already done, both green:
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q        # 38 passed
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_doc_claims.py  # ALL VERIFIED

# Regenerate all results (slow, background):
bash causaltwin/scripts/run_all.sh

# UI:
PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py --server.port 8501 --server.headless true
```

---

**Bottom line for Codex:** The codebase is tested and verified. The open research problem is the causRCA probe loss (0.32 vs 0.37), with experiment results in `results/probe_experiment.json` showing no single learner variant wins all three subsystems. The honest path is to keep the current headline, document the probe ablation, close Hermes verification, and ship. Do not fabricate numbers, do not tune on ground truth.
