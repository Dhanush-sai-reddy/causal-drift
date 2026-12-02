# CausalTwin - 90-Second Demo Script

**Goal:** Show the judge that CausalTwin finds the *cause* (not just correlation) and recommends a *provable fix*.

## Setup (done before demo)
- `results/synth_graph.json` and `results/synth_fix.json` generated (or mock data showing).
- Streamlit running: `PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run ct-ui/causaltwin/app.py`

## Script

| Time | What you say / do | What the screen shows |
|------|-------------------|-----------------------|
| 0-10s | "A standard ML model says this pump has an 82% chance of failing. But it can't tell you why, or what to do." | Scoreboard: P(failure) high. |
| 10-25s | "Here's the causal graph learned from data. Edge thickness = confidence. Note: **temperature** correlates with failure but has **no causal path** to it — it's a decoy. **fan_rpm** is operator-controllable but also a decoy (a sink, not a cause)." | Graph tab: temp and fan_rpm highlighted as decoys (gray); speed/valve/vibration/pressure as causes (orange/blue). |
| 25-40s | "The true causes are **vibration** and **pressure**, driven by **speed** and **valve**. Let me simulate: what if we lower speed?" | What-if tab: drag speed slider down; watch P(failure) drop. Note fan_rpm slider does nothing. |
| 40-60s | "The fix engine recommends: lower speed by 30% and valve by 30%. Cost 3.62. P(fail) 0.061 -> 0.000. The correlation baseline would wrongly pick speed alone (cost 2.29, less reliable); the ML-recourse baseline picks fan_rpm (a decoy) — cost 0.03 but it doesn't prevent failure." | Fix tab: best fix, runner-up, cost table, per-lever effect, baseline fixes beside it, agreement & identifiability badges, the plain-English sentence. |
| 60-75s | "We PROVE this works: we apply each fix to the TRUE pump SCM with the *same exogenous noise* as the original failure. Causal fix prevents failure in 100% of cases; correlation 99.5%; ML-recourse 5.6%." | Scoreboard: causal 1.000 [1.000,1.000] vs baselines. |
| 75-90s | "On the real causRCA CNC data, we are competitive with the published PC baseline on 2 of 3 subsystems and above it on those two (Hydraulics F1 0.4500 vs 0.40, Coolant F1 0.3333 vs 0.29) — and we did it without pooling fault data into structure learning. We also show you the table proving what pooling buys the original authors, and exactly where normal-production data alone hits a wall." | Scoreboard regime table + limitations box. |
| 90-105s | "To prove this isn't tuned to one dataset, here is a second real benchmark: Sachs 2005, 7466 single-cell measurements, 20-edge ground-truth network. Standard PC scores directed F1 0.35 / SHD 57; our stability-selection method scores 0.465 / SHD 24 on the same data. And where the causRCA intervention test cannot be trusted, we say so instead of inventing a number." | Sachs comparison bar + honest negative-result note. |
| 105-115s | "Third real dataset: the Causal Chambers wind tunnel from Nature Machine Intelligence 2025 — 28 randomised interventions, 23,449 rows, 42 true edges. Our randomised effect test recovers 41 of them: directed F1 0.988, one miss, zero false edges. That is the authors' own KS statistic with a Bonferroni cutoff of 0.05 over 308 tests, so the threshold never saw the answer. And I'll say the caveat myself: direction is identifiable by design here, so that tests effect detection, not orientation from passive data." | Chamber metrics + caveat. |

**Key sentence to read aloud:**
> "Lowering speed by 30% and valve by 30% prevents the failure: P(fail) drops from 0.061 to 0.000. Changing fan_rpm: no effect — it is a controllable decoy, not a cause of failure."

## Hard judge questions (answers in docs/judge_qa.md)
- "How do you know it's not fitting correlations?"
- "What if PC gets an edge wrong?"
- "Hidden confounders?"
- "Why discretize?"
- "Why not RL or DiCE?"
