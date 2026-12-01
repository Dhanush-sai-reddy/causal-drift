# CausalTwin - Limitations

Honest limitations of the approach (read aloud to judges; do not overclaim).

1. **Hard interventions only.** `do(X = x)` assumes a perfect, complete intervention. Soft/partial interventions (e.g. "influence speed toward 1400 rpm") are not modelled.

2. **No hidden confounders in the synthetic machine.** The fix engine's identifiability badge uses the backdoor criterion on the *learned* graph. If an unmeasured confounder affects both a lever and failure, the estimated effect is biased. We state this wherever the badge is shown.

3. **Observational production data alone is insufficient (regime i), while fault-injected data recovers the graph (regime ii).** Across all 170 `real_op` recordings, only 2 of 17 hydraulics variables ever vary (`Hyd_IsEnabled`, `Hyd_Valve_P_Up`); `Hyd_Pressure` and all alarm nodes are constant, so CI tests on `real_op` alone have no signal (directed F1 = 0.0000 on Hydraulics/Coolant, 0.2609 on Probe). On `dig_twin` fault-injected data (regime ii, our headline, without pooling `real_op` + `dig_twin`), directed F1 reaches **0.4500** on Hydraulics and **0.3333** on Coolant, beating the published PC baselines (0.40 and 0.29):

   | Subsystem | (i) `real_op` only | (ii) `dig_twin` only (headline) | (iii) pooled (paper protocol) | Published PC (from paper) |
   |---|---|---|---|---|
   | hydraulics | 0.0000 | **0.4500** | 0.4500 | 0.40 |
   | coolant | 0.0000 | **0.3333** | 0.3333 | 0.29 |
   | probe | 0.2609 | 0.3200 | 0.3200 | 0.37 |

4. **500 ms grid + OPC UA timestamp skew.** real_op timestamps reflect the *published* time of value change, not the exact change time, so chronological order across variables is not strictly guaranteed. This may affect time-sensitive analyses.

5. **Discrete states.** Continuous variables are binned into 3 quantile bins for the discrete BN; fine-grained effects are approximated.

6. **Cost model is an operator-defined assumption.** `cost = c_i * |delta_i| / range_i` with `c_i = 1` by default. This is labelled as an assumption wherever shown.

7. **Published baselines unverified.** The causRCA paper's PC baselines (Coolant F1 0.29 / SHD 14, etc.) are labelled "from the paper, not verified by us" until someone checks the PDF.

8. **Mock data in UI.** If results/*.json is missing, the app falls back to results/mock/*.json with a visible MOCK DATA banner. Regenerate with scripts/run_all.sh.
