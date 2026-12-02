# Preregistration — Regime-Aware Twin + Held-out Arm Scoreboard

Committed BEFORE the first run. Any post-run change is a violation; deviations
go in limitations.md.

## Question
Does estimating a lever's effect *conditional on the configuration of the other
manipulable variables* improve out-of-sample prediction of real arms, where a
single global slope cannot (the hatch sign-flip)?

## Models compared (fixed)
1. `static` — current local linear SEM, one slope per lever (shipped fix engine).
2. `regime_aware` — same SEM, but for a lever with configuration-dependent effects,
   use a distance-weighted slope from experiments whose configuration (median
   values of all OTHER manipulable variables) is closest to the held-out
   experiment's configuration. Slopes are still unconfounded within-experiment
   contrasts; only the pooling across experiments changes.
3. `correlation`, `ml_recourse`, `base_rate` — as in prereg_arm_holdout.md.

## Protocol (fixed)
- Same strict leave-one-experiment-out over 28 experiments as arm_holdout.py.
- All structure learning (KS+Bonferroni) and all fits re-run INSIDE each fold.
- Isolation assertion: held-out experiment ID absent from training frames.
- For each held-out experiment, predict both arms at actual x_low / x_high.
- Observed = fraction of rows above the 90th-percentile mic threshold.
- Seed 0, 56 arm predictions.

## Metrics (fixed)
- MAE, Brier, Spearman (as arm_holdout.py).
- Paired bootstrap CI (1000 resamples, seed 0) on MAE(static) − MAE(regime_aware).

## Ship rule (fixed now, before results)
`regime_aware` becomes the headline ONLY IF the 95% paired-bootstrap CI of
MAE(static) − MAE(regime_aware) is ENTIRELY ABOVE 0. Otherwise it is a negative
result in limitations.md and the static fix engine stays the headline.
No threshold, distance metric, or weighting tuning after seeing results.

## Online / dynamic part (separate, no ship rule)
- Order the 28 experiments by timestamp.
- At each step re-learn the KS graph from experiments seen so far.
- Log edge add / remove events and lever-slope sign changes with bootstrap
  stability (50 resamples, seed 0) into `results/regime_drift.json`.
- This is a DESCRIPTIVE feature of the archive, not a claim of real-time learning.
  The Live view renders it only if the file exists.

## Known risks (declared)
- Few experiments per lever (1-4) → regime-weighted slopes may be noisy.
- hatch has only 3 experiments; each fold leaves 2. Report honestly.
- Configuration distance uses only recorded manipulable medians; unmeasured
  configuration differences are not available.

## Not in scope
- No new discovery algorithm, no learner retuning, no "novel" / "first" claim.
- No change to existing headline numbers.
- Wording: "regime-aware causal twin validated against real interventional arms".
