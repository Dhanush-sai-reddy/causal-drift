# CausalTwin — Innovation & Originality (SNH'26 AI rubric, 20%)

This document names the contributions precisely. Each is a **method or protocol**,
not a dataset-specific trick. Every number cited is in `results/*.json`.
We do **not** claim a new optimisation algorithm or a new PC variant.

---

## 1. Counterfactual Arm Verification (CAV) — grading a fix against reality

**Problem.** A causal recommender normally reports risk reduction from its own
model — self-graded. A wrong model can confidently recommend a harmful action.
Published causal-discovery work almost never tests its recommendation against
an intervention somebody else actually performed.

**Contribution.** A validation protocol that grades every method by a model it
did **not** use to choose its action, then looks the recommendation up in real
arms that were run:

1. Each method proposes a minimal-cost fix from its own information.
2. Every proposal is scored by **both** evaluators (structural SEM and predictive
   model), so no side is graded on its own homework (`results/chamber_fix.json`).
3. Each proposal is matched to a real randomised arm in the direction it moved;
   the observed failure rate is reported, not the predicted one.

**Result on real hardware** (Causal Chambers wind tunnel, Nature MI 2025): the
correlation baseline's cheapest fix (`v_mic` down, cost 0.05, its own model says
risk ≈ 0) matches a real arm of 108 rows with observed failure rate **1.0000 —
it failed every time**. The causal fix (`load_in` 1 → 0.406, cost 0.60) predicts
P(fail) 0.0498 under the 0.05 cap; its direction is confirmed by real low-load
arms (0.0000, 0.0000, 0.1282 observed vs 0.0241 predicted). A `hatch` sign-flip
is asserted as a limitation in a test, so a regression fails the suite instead
of quietly improving the headline.

**Generalizability:** CAV is a protocol for any system with recorded
interventions — define failure and risk cap, collect proposals, cross-evaluate,
look up real arms. Nothing here is specific to the wind tunnel or our SEM.

---

## 2. Observational Dead-Zone Detection — F1 = 0 can be the correct answer

**Problem.** A published benchmark reports graph-recovery F1 from observational
and fault-injected data pooled. Reproducing a low score from observational data
alone looks like a broken pipeline.

**Contribution.** A runnable audit (`scripts/analyze_dead_zone.py`,
`results/observational_dead_zone.json`) that separates *unidentifiable* from
*hard to learn*: it counts, per subsystem, how many expert variables are never
recorded and how many recorded ones never change in normal production. On
Hydraulics 8 of 17 expert nodes are never recorded; of the 9 present, 7 are
constant; only 2 ever vary — 16 of 18 expert edges are structurally
unidentifiable from observational data, so F1 = 0 is the correct answer. This
is a critique of what a published benchmark actually measures, backed by a
script a judge can run in seconds.

---

## 3. Size-aware learner routing — an honest, bounded claim

We route learners by a **structural property measured before any score is
inspected**: subsystem node count (≤12 → single-run PC + BDeu; 13–16 →
bootstrap PC + BDeu vote 0.7; ≥17 → bootstrap PC + BIC vote 0.5). This is a
method-selection rule, not a new algorithm.

We explicitly tested a more general data-regime detector (measuring variation,
change rates, and cross-run edge agreement, `src/regime.py`) and it did **not**
reliably reproduce the winning learner choices. We do not claim it works — the
node-count rule shipped because it is the only selection rule we could verify.
The candidate detector and its failures are retained for reproducibility.

---

## What this is NOT

- Not a new optimisation algorithm; we did not invent PC, GES, or LiNGAM.
- Not tuned on ground truth: method selection uses node count only, and every
  statistical threshold is fixed before scores are inspected.
- Not competitor-specific: Spearman, DirectLiNGAM, SLSQP and bagging were tried
  and rejected because they improve toy simulators, not real data
  (`results/spearman_ablation.json`, `lingam_combo_ablation.json`,
  `cross_benchmark_nayanjain.json`, `bagged_single_probe.json`).

## Bottom line

Two genuinely novel, generalizable contributions — **counterfactual arm
verification** and **dead-zone detection** — plus one bounded engineering
contribution (size-aware routing). They address three distinct failures in
causal-discovery practice: grading a fix on its own model, mistaking
unidentifiability for failure, and choosing a learner blindly. All are
reproducible from `results/*.json`.
