# CausalTwin - Limitations

Honest limitations of the approach (read aloud to judges; do not overclaim).

1. **Hard interventions only.** `do(X = x)` assumes a perfect, complete intervention. Soft/partial interventions (e.g. "influence speed toward 1400 rpm") are not modelled.

2. **No hidden confounders in the synthetic machine.** The fix engine's identifiability badge uses the backdoor criterion on the *learned* graph. If an unmeasured confounder affects both a lever and failure, the estimated effect is biased. We state this wherever the badge is shown.

3. **Observational production data alone is insufficient (regime i), while fault-injected data recovers the graph (regime ii).** Across all 170 `real_op` recordings, only 2 of 17 hydraulics variables ever vary (`Hyd_IsEnabled`, `Hyd_Valve_P_Up`); `Hyd_Pressure` and all alarm nodes are constant, so CI tests on `real_op` alone have no signal (directed F1 = 0.0000 on Hydraulics/Coolant/Probe). On `dig_twin` fault-injected data (regime ii, our headline, without pooling `real_op` + `dig_twin`), directed F1 reaches **0.4500** on Hydraulics, **0.3636** on Coolant, and **0.4500** on Probe — above the published PC baselines (0.40, 0.29, 0.37) on all three subsystems:

   | Subsystem | (i) `real_op` only | (ii) `dig_twin` only (headline) | (iii) pooled (paper protocol) | Published PC (from paper) |
   |---|---|---|---|---|
   | hydraulics | 0.0000 | **0.4500** | 0.4500 | 0.40 |
   | coolant | 0.0000 | **0.3636** | 0.3636 | 0.29 |
   | probe | 0.0000 | **0.4500** | 0.4500 | 0.37 |

4. **500 ms grid + OPC UA timestamp skew.** real_op timestamps reflect the *published* time of value change, not the exact change time, so chronological order across variables is not strictly guaranteed. This may affect time-sensitive analyses.

5. **Discrete states.** Continuous variables are binned into 3 quantile bins for the discrete BN; fine-grained effects are approximated.

6. **Cost model is an operator-defined assumption.** `cost = c_i * |delta_i| / range_i` with `c_i = 1` by default. This is labelled as an assumption wherever shown.

7. **Published baselines are the authors' own CSV, not a PDF transcription.** `results/published_baselines.json` is pulled from the causRCA repo's `eval/cd/results/evaluation_results.csv` (Coolant PC F1 0.2927 / SHD 14, Hydraulics 0.40, Probe 0.3704, all untuned defaults). We re-implemented their metric with the authors' `castle` library and confirmed our `directed_f1` matches it to the last decimal (max abs diff 0.0000); our `adjacency_f1` does NOT (max abs diff 0.2052), so adjacency is never used as the headline.

8. **Interventional validation on causRCA is a negative result.** P(alarm | do(cause)) is not reliably estimable on this dataset: the target alarm is constant in `real_op`, and in `dig_twin` fault runs `Hyd_Pressure` sits at a rail (10000) that appears *after* the alarm fires, so pressure is a symptom, not a manipulable cause. Under an honest experiment-level split the AUROC is 0.0; a run-level split gives 1.0 only because the same experiment leaks into train and test. We report both and treat the synthetic SCM (ground-truth counterfactuals) as the valid interventional test.

9. **Mock data in UI.** If results/*.json is missing, the app falls back to results/mock/*.json with a visible MOCK DATA banner. Regenerate with scripts/run_all.sh.

10. **GES is off, and that is a measured choice.** causal-learn's GES returns a CPDAG and, once wired correctly, added spurious edges on both benchmarks: synthetic SHD went 0 -> 4, Sachs directed F1 0.4651 -> 0.3448 (SHD 24 -> 47). GES-only scored 0.2041 on Sachs. It remains available as `use_ges=True` and is reported as an ablation, not part of the headline method.

11. **Sachs 2005 pools all 7466 rows including intervention conditions.** This is the standard benchmark protocol, but it means the learned graph is not purely observational. It is stated in `results/sachs_benchmark.json`; the claim is only that our method beats the standard PC default on the same data, not that it beats tuned published Sachs pipelines (which do better in absolute terms).

12. **Tübingen cause-effect pairs were downloaded but are not used.** With only two variables, PC has no v-structure to orient, so the pair dataset cannot test our structure learner. Kept out of the results rather than reported as a meaningless number.

14. **Held-out arm scoreboard: our fix predictor is not the most accurate on unseen arms (negative result).** With strict leave-one-experiment-out over all 28 wind-tunnel experiments (structure learning and all models re-fit inside each fold; held-out ID isolation asserted), across 56 real arms our causal SEM scores MAE **0.1351** / Brier **0.0316** / Spearman **0.2434**. The correlation and ml_recourse baselines have slightly lower MAE (0.1281 / 0.1155) because their predictions sit near the base rate on most arms; the causal predictor is the only one with a positive rank correlation to observed failure and the best Brier. The prereg ship rule (`docs/prereg_arm_holdout.md`, committed before the run) required causal MAE strictly below both learned baselines with a paired-bootstrap CI above zero — it **failed**, so this result is reported here, not as a headline. `v_mic` arms have MAE 0.5000 (the sign-flip case already asserted in `tests/test_chamber_fix.py`); this is why we report the 108/108 baseline failure as a decision-level result, not a claim that our risk curve is calibrated on every lever. Full table: `results/arm_holdout.json`.

15. **Statement-format lever table: relative-percent changes are undefined for zero-valued levers (negative result).** `results/lever_effects.json` reports the predicted change in P(fail) for −10% and −20% changes with bootstrap CIs. The prereg (`docs/prereg_lever_effects.md`, committed before the run) required load_in, load_out and v_mic to show non-negligible effects and hatch to show a visible CI. It **failed**: load_in −20% gives −0.0309 (non-negligible), v_mic −20% gives **+0.2186** (moving it down *raises* risk — consistent with the 108/108 real-arm failure), but hatch and pot_1 sit at reference value 0 so a relative percent change is still 0, and load_out at 0.01 gives only −0.0002. The table is therefore a limitation, not a Fix-tab headline. This is a measurement-design limitation of *relative* changes on zero/near-zero levers, not a claim that those levers have no causal effect — the fix engine's absolute-change result (`load_in` 1→0.406, P(fail) 0.1245→0.0498) remains the valid statement-format output. We did not change the change sizes or epsilon after seeing the result, as preregistered.

16. **Regime-aware twin does not improve arm prediction (negative result).** The prereg (`docs/prereg_regime.md`, committed before the run) tested whether weighting a lever's slope by configuration similarity improves out-of-sample prediction of the 56 real arms. Static MAE **0.1351**; regime-aware MAE **0.1354**; paired-bootstrap CI on MAE(static − regime) = **[−0.0012, 0.0003]**, straddling zero, so the ship rule failed and the static fix engine stays the headline. Hatch (the declared sign-flip risk) improves only 0.0930 → 0.0917 — configuration weighting cannot repair a one-slope model with 3 experiments. Full table: `results/regime_holdout.json`.

13. **Causal Chambers F1 0.9880 is an effect-detection number, not an orientation benchmark.** The wind-tunnel design randomises only manipulable variables and its ground-truth graph is source-sink shaped (every cause is manipulable, every effect is measured), so the randomised contrast identifies direct edges by construction and orientation accuracy is trivially 1.0. It is the right test for our effect engine on real interventional data, but it is not comparable to PC-on-observational-data F1s and is never presented as one. The 0.9880 comes from swapping a Welch t test for the authors' own two-sample KS statistic and controlling the family-wise error rate over all 308 tests (threshold 0.05/308); both choices are fixed before scoring.
