# CausalTwin - Limitations

Honest limitations of the approach (read aloud to judges; do not overclaim).

1. **Hard interventions only.** `do(X = x)` assumes a perfect, complete intervention. Soft/partial interventions (e.g. "influence speed toward 1400 rpm") are not modelled.

2. **No hidden confounders in the synthetic machine.** The fix engine's identifiability badge uses the backdoor criterion on the *learned* graph. If an unmeasured confounder affects both a lever and failure, the estimated effect is biased. We state this wherever the badge is shown.

3. **Steady-state real_op limits graph recovery (Stream B).** The causRCA real_op recordings are near steady-state (only 2 of 17 hydraulics variables vary across 170 recordings), so PC/GES recover no edges (directed F1 = 0.0 on Hydraulics; 0.154 on Coolant). GATE B (< 0.25 directed F1) is NOT met. We report this honestly rather than inventing numbers. Fallbacks (Coolant, target-centric) were not pursued due to time.

4. **500 ms grid + OPC UA timestamp skew.** real_op timestamps reflect the *published* time of value change, not the exact change time, so chronological order across variables is not strictly guaranteed. This may affect time-sensitive analyses.

5. **Discrete states.** Continuous variables are binned into 3 quantile bins for the discrete BN; fine-grained effects are approximated.

6. **Cost model is an operator-defined assumption.** `cost = c_i * |delta_i| / range_i` with `c_i = 1` by default. This is labelled as an assumption wherever shown.

7. **Published baselines unverified.** The causRCA paper's PC baselines (Coolant F1 0.29 / SHD 14, etc.) are labelled "from the paper, not verified by us" until someone checks the PDF.

8. **Mock data in UI.** If results/*.json is missing, the app falls back to results/mock/*.json with a visible MOCK DATA banner. Regenerate with scripts/run_all.sh.
