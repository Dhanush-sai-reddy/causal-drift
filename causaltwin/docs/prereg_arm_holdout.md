# Preregistration — Held-out Arm Scoreboard (Causal Chambers)

Committed BEFORE the first run. Any change to this file after the first run is a
violation; deviations go in limitations.md, not here.

## Question
When we predict the failure rate of a real randomised arm that was NOT used in
fitting, how accurate and calibrated are the causal twin and three baselines?

## Models compared (fixed)
1. `causal` — our fix engine: structure learned by KS+Bonferroni on the training
   experiments, local linear SEM fitted on the training experiments, do() on the
   held-out arm's actual setting.
2. `correlation` — ranking by |corr(lever, mic)| pooled over training experiments,
   GBDT predictive model fitted on training experiments.
3. `ml_recourse` — gradient-boosting feature importance ranking, GBDT predictive
   model fitted on training experiments.
4. `base_rate` — constant observed failure rate over all training experiments.

## Protocol (fixed)
- Strict leave-one-experiment-out over all 28 experiments. For fold k, experiment
  k is held out entirely: no row from it enters structure learning OR parameter
  fitting. A test asserts the held-out experiment ID is absent from training frames.
- KS edge selection, SEM fitting, and baseline models are ALL re-run inside each
  fold. No learned object is reused across folds.
- For each held-out experiment, predict P(fail) at BOTH arms (low and high) using
  the arm's actual lever value (from `Experiment.x_low` / `x_high`).
- Observed P(fail) per arm = fraction of rows in that arm above the failure
  threshold (90th percentile of all mic values, computed once from the full
  archive — the threshold is a property of the data, not a fitted parameter).
- Seed 0 everywhere. Deterministic.

## Metrics (fixed)
- MAE of predicted vs observed failure rate, pooled over all 56 arm predictions.
- Brier score (mean squared error) over the same 56 predictions.
- Spearman rank correlation of predicted vs observed across arms (ties averaged).
- Bootstrap 95% CI on MAE (1000 resamples of arms, seed 0).
- Paired bootstrap CI on MAE(causal) - MAE(each baseline), 1000 resamples.

## Ship rule (fixed now, before looking at numbers)
The held-out scoreboard is the headline ONLY IF BOTH hold:
  (a) causal MAE < correlation MAE and causal MAE < ml_recourse MAE, AND
  (b) the 95% paired-bootstrap CI of (MAE(baseline) - MAE(causal)) is entirely
      above 0 for at least one baseline.
Otherwise it goes in limitations.md as an honest negative result and the current
108/108 narrative stays the headline. We do not tune thresholds after seeing
the result.

## Known risks (declared before running)
- The hatch effect flips sign between configurations; a one-slope-per-lever SEM
  will mispredict hatch arms. Report the per-lever error breakdown; do not drop
  hatch from the score.
- With 28 experiments the CIs will be wide; do not claim more than the data supports.
- Skip AUROC — arms near 0/1 make it trivially high and uninformative.

## What is NOT in scope
- No new algorithm, no learner retuning, no threshold search.
- No claim of "novel" or "first". Wording: "decision-level validation against
  real interventional arms".
- No change to any existing headline number.
