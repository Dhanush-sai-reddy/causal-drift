# Preregistration — Lever Effects Statement Table

Committed BEFORE the first run. Committed at HEAD before scripts/lever_effects.py runs.

## Question
For each controllable lever, what does a fixed relative change do to predicted
P(fail), and is the effect distinguishable from zero out of sample?

## Fixed choices (before looking at results)
- Datasets: Causal Chambers wind tunnel and synthetic pump.
- Relative changes: -10%, -20% (chosen before results; both reported).
- Failure definition: Chambers mic above 90th percentile; pump failure per its SCM.
- Bootstrap: 200 resamples of experiments (Chambers) / cases (pump), seed 0,
  structure learning and SEM re-fit inside each resample.
- `negligible` flag: True if the 95% CI on the change in P(fail) includes 0
  OR |mean change| < 0.01 (epsilon fixed here before results).
- Statements are generated from JSON only — no hardcoded numbers in the UI.

## Ship rule (fixed now)
The table ships as a Fix-tab feature if it reproduces the known qualitative
facts: (a) load_in and load_out have non-negligible effects on Chambers mic,
(b) v_mic's effect is non-negligible in magnitude, (c) the sign-flip of hatch
is visible as a wide or contradictory CI. If any of these fail, report the
table as a limitation instead. Do not tune epsilon or the change sizes.

## Not in scope
- No new algorithm, no learner retuning, no threshold search.
- No claim of "novel" or "first".
