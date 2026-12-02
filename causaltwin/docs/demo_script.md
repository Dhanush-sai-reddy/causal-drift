# CausalTwin - 90-Second Demo Script

**Goal:** Show the judge that CausalTwin finds the *cause* (not just correlation),
recommends a *provable* fix, and that the fix is verified against runs somebody
else actually performed.

## Setup (done before the demo)

- Regenerate every result file: `PYTHONWARNINGS=ignore bash causaltwin/scripts/run_all.sh all`
  (about six minutes; the synthetic pump is the slow part).
- Start the UI:
  `PYTHONWARNINGS=ignore .venv/bin/python -m streamlit run causaltwin/app.py`
- Check it boots and shows no MOCK banner. `causaltwin/tests/test_app_e2e.py`
  does this in two seconds and asserts the numbers below are on screen.
- Open the **5 Hardware** tab before you start, so the switch is instant.

## Script

| Time | What you say / do | What the screen shows |
|------|-------------------|-----------------------|
| 0-8s | "A standard ML model says this pump has an 82% chance of failing. It cannot tell you why, and it cannot tell you what to do." | Scoreboard: P(failure) high. |
| 8-22s | "Here is the causal graph learned from data, with edge thickness as confidence. Two things to notice. **Temperature** correlates with failure but has **no causal path** to it. **fan_rpm** is operator-controllable and also does nothing. Both are decoys." | Graph tab: temp and fan_rpm in gray; speed, valve, vibration, pressure as causes. |
| 22-34s | "The true causes are vibration and pressure, driven by speed and valve. Let me ask what happens if we lower speed." | What-if tab: drag the speed slider down; P(failure) drops. The fan_rpm slider does nothing. |
| 34-50s | "The fix engine recommends lowering speed by 30% and valve by 30%. Cost 3.62. But the real test is whether it *works*: we apply each fix to the **true pump SCM with the same exogenous noise** as the original failure. Causal fix prevents failure in **100%** of cases. Correlation prevents it in 99.5% - it picks speed, which is a genuine cause, so it nearly works. ML recourse prevents it in **5.6%**, because it picks a decoy." | Fix tab, then Scoreboard: causal 1.000 [1.000, 1.000] against the baselines. |
| 50-72s | "Now the same thing on **real hardware**. This is the Causal Chambers wind tunnel, a Nature Machine Intelligence 2025 testbed. The tunnel's microphone is over its acoustic limit. Our engine, using a graph we discovered from the randomised interventions, says: reduce the inlet load from 1 to 0.406. Cost 0.60. Predicted failure risk 4.98%, under the 5% cap." | Hardware tab: chamber metrics, the discovered fix, the three-method comparison. |
| 72-84s | "Now the part I would not be able to claim on synthetic data. The correlation baseline says 'turn the microphone trim down' - cheaper, cost 0.05, and its own model says the risk is **zero**. **The experimenters already ran that arm.** 108 rows. It failed **every single time**." | Hardware tab: the arm-verification table and the red banner. |
| 84-92s | "Two more things, quickly. On the real CNC data we are above the published PC baseline on 2 of 3 subsystems without ever pooling fault data into structure learning - and we found *why* the published benchmark is hard: 8 of the 17 hydraulics variables are never even recorded during normal production, so zero there is the correct answer, not a broken pipeline. And here is our scoreboard: four datasets, two wins, one loss, and the loss is on the screen." | Scoreboard: causRCA regime table, the dead-zone figure, the full scoreboard. |

**The key sentence to read aloud** (say it slowly, then stop talking):

> "The baseline's recommendation was not a theory. It was an experiment. They ran it. It failed 108 times out of 108."

## If you are running long, cut in this order

1. The What-if beat (8-34s) - the graph and the fix tab carry it.
2. The Sachs beat in Q&A - keep it in the docs, drop it from the script.
3. The causalRCA beat (84-92s) - keep only the dead-zone sentence.

**Never cut:** the 50-84s block. That is the demo.

## If the live demo breaks

Every number above is in `results/*.json` and there is a figure for each beat:

- `results/figures/graph_synthetic_learned_vs_true.png` - the graph and the decoys.
- `results/figures/fix_success_rates.png` - the 100% against 5.6%.
- `results/figures/chamber_fix.png` - the chamber: the trim potentiometer with
  the 100% failure arm, and the three-method comparison.
- `results/figures/causrca_regimes_vs_paper.png` - the three regimes against
  the published PC baseline.
- `results/figures/observational_dead_zone.png` - the dead-zone finding.

Open the PNG and keep talking. The numbers do not depend on the browser.

## Hard judge questions (answers in docs/judge_qa.md)

- "How do you know it's not fitting correlations?" (Q1)
- "What if PC gets an edge wrong?" (Q2)
- "Hidden confounders?" (Q3)
- "Why discretize?" (Q4)
- "Why not RL or DiCE?" (Q5)
- "How did Gate B do on the real causRCA data?" (Q6)
- "Does this work on any other real dataset?" (Q7)
- "What is your interventional AUROC on causRCA?" (Q8)
- "Your fix costs 0.60 and the baseline costs 0.05 - why is yours better?" (Q9)
- "How do you know your effect sizes are right?" (Q10)
- "Is the Causal Chambers number real, given direction is obvious there?" (Q11)
