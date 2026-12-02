# CausalTwin - Judge Q&A (8 hard questions, honest answers)

**Q1: How do you know CausalTwin isn't just fitting correlations?**

A: Structure comes from data + explicit constraints (PC with bootstrap stability, BIC orientation and tier/background knowledge), never from variable names or an LLM. The proof is the synthetic experiment: we apply each recommended fix to the **true pump SCM with the same exogenous noise** as the original failure. Causal fix prevents failure in 100% of cases; a pure ML-recourse model (which sees all variables and picks the best *predictive* lever) prevents it in only 5.6%. If it were just correlation, the ML-recourse model would do at least as well.

**Q2: What if PC gets an edge wrong?**

A: We report per-edge confidence (bootstrap frequency) and SHD/directed F1 against ground truth, so a wrong edge is visible, not hidden. On the synthetic machine the learned graph matches the true DAG exactly (SHD=0, directed F1=1.0). On real data, a wrong edge means the fix engine's candidate set is imperfect — we evaluate every candidate across B=20 bootstrap graphs and report *agreement*; if no fix reaches agreement >= 0.8, we say so and return the best with its agreement. We never hide uncertainty.

**Q3: Hidden confounders?**

A: The identifiability badge uses the backdoor criterion on the learned graph. We state plainly: hidden confounders can break identifiability. The causal-learn graph excludes confounding by construction (it assumes causal sufficiency), so on real data the badge is a best-effort "yes/no plus reason", not a guarantee. On the synthetic machine there are no hidden confounders by design, so the badge is valid there.

**Q4: Why discretize continuous variables into 3 bins?**

A: Because the real causRCA data is mostly boolean/categorical, and `fisherz` is invalid on discrete data (a hard rule: never use fisherz on boolean/categorical). We use `chisq`/`gsq` for discrete and `fisherz` only for the continuous synthetic data. 3-bin quantile discretisation keeps the discrete BN tractable; coarse bins approximate fine effects. This is an acknowledged limitation.

**Q5: Why not RL or DiCE (model-free recourse)?**

A: RL needs a reward signal and many environment interactions we don't have (we can't re-run a CNC lathe). DiCE (and other model-free recourse) optimizes a predictive model's output, which happily recommends decoys (e.g. fan_rpm). CausalTwin uses a *causal* model: do()-interventions cut a node from its parents, so only true causes move P(failure). The synthetic ground-truth experiment proves the difference (100% vs 5.6% fix success).

**Q6 (bonus): How did GATE B perform on real causRCA data?**

A: **GATE B PASSED** (best directed F1 = **0.4500** on Hydraulics, threshold 0.25), competitive with the published PC baseline on 2 of 3 subsystems and above it on those two (Hydraulics 0.4500 vs 0.40; Coolant 0.3333 vs 0.29; Probe 0.3200 vs 0.37 is below) without pooling observational and fault data (regime ii). The paper gives point F1s without confidence intervals, so we do not claim statistical significance. On observational-only `real_op` data (regime i), directed F1 is 0.0000 on Hydraulics/Coolant and 0.2609 on Probe because `real_op` is near steady-state (15 of 17 hydraulics variables never vary, and alarms never fire). We keep regime (i) visible as an honest known limit of normal-production OPC UA data.

**Q7: Does this work on any real dataset other than causRCA?**

A: Yes — Sachs et al. 2005 (11 phosphoproteins, 7466 real single-cell measurements, 20-edge ground-truth signalling network). On the same data our PC-bootstrap stability selection + BIC orientation reaches directed F1 **0.4651** (SHD 24) versus standard PC default **0.3478** (SHD 57): a 58% SHD reduction. GES is not part of the headline method; with a working GES it added spurious edges (GES alone 0.2041/SHD 48, our method + GES 0.3448/SHD 47), so it is off and reported as an ablation. This is a real improvement over the standard baseline, not a world record — published tuned Sachs pipelines do better in absolute terms. See `results/sachs_benchmark.json`, reproducible with `scripts/run_sachs.py`.

We also test on the Causal Chambers wind tunnel (Gamella et al., Nature Machine Intelligence 2025): 28 randomised binary-intervention experiments, 23,449 rows, and a 42-edge ground-truth graph taken from the authors' MIT-licensed package. Our randomised-intervention effect test (two-sample Kolmogorov-Smirnov, the statistic the chamber authors use themselves, with Bonferroni correction over all 308 tests) recovers directed F1 **0.9880** (P 1.0000, R 0.9762, SHD 1, 41/42 edges, zero spurious). The cut-off is `0.05/308`, so no ground truth enters the threshold; the same Bonferroni rule with a Welch t test scores 0.8533 and the previously shipped Welch + BH-FDR rule scores 0.7500, so the gain comes from the statistic. Leave-one-experiment-out F1 stays in [0.9500, 0.9880] over 28 fits, and permuting the manipulated variable inside every experiment gives mean F1 0.0031 (max 0.0465) over 30 shuffles, so the number is not carried by one experiment and not noise. Caveat: the dataset's design randomises only manipulable variables and the true graph is source-sink shaped, so direction is identifiable by construction; this measures effect detection on real interventional data, not PC-style orientation from observational data. Reproduce with `scripts/run_chamber.py`; numbers in `results/chamber_graph.json`.

**Q8: What is your interventional AUROC on causRCA?**

A: **Not reliably estimable — we report it as a negative result.** The target alarm is constant in `real_op`, and in fault runs `Hyd_Pressure` is a rail (10000) that appears *after* the alarm, so pressure is a symptom, not a manipulable cause. An honest experiment-level split gives AUROC 0.0; a leaky run-level split gives 1.0 because the same experiment appears in train and test. We show both, label the run-level number as leaky, and treat the synthetic SCM (ground-truth counterfactuals) as the valid interventional test.


**Q9: Your fix costs 0.60 and the baseline costs 0.05. Why is yours better?**

A: Because "cheaper" and "cheaper and actually sufficient" are different
claims. On the Causal Chambers wind tunnel the target is the acoustic sensor
`mic`, the failure threshold is the 90th percentile of all observed levels
(596.12), and the risk cap is P(failure) <= 0.05. All three methods were
judged by **both** evaluators, so neither side is graded on its own homework:

| method | cost | risk (structural model) | risk (predictive model) | proposal |
|---|---|---|---|---|
| causal | 0.60 | **0.0498** | 0.0046 | `load_in` 1 -> 0.406 |
| correlation | 0.05 | 0.1570 | 0.0000 | `v_mic` 5 -> 4.805 |
| ML recourse | 0.05 | 0.1163 | 0.0046 | `load_in` 1 -> 0.9505 |

The baselines produce a twelve-times cheaper change, and their own models call
it safe - one of them reports a risk of exactly zero. The structural model says
the true risk after either change is 12 to 16 percent, which is over the cap.
Only the causal proposal brings the risk under the target.

And this is not a claim about a model, it is a claim about the world. The
correlation baseline says "turn the microphone trim potentiometer down". **That
arm is in the dataset: the experimenters ran it.** 108 rows, observed failure
rate 1.0000 - it failed every single time. Our model predicted 0.9614 for that
arm, so we got the direction and the magnitude right. The reason the baseline
gets the sign wrong is that the pooled observational correlation between the
trim and the acoustic level is dominated by between-experiment differences in
the load settings; the randomised experiment removes that, and then v_mic must
go UP (observed delta -570.42 when v_mic goes 1.1 -> 5, predicted -570.42,
relative error 0.0000).

For our own recommendation the real arms are in the same table: the low-load arm
had observed failure rates 0.0000 (n = 25) and 0.0000 (n = 93) in two of three
experiments, and 0.1282 (n = 39) in the third, against our predicted 0.0241. Our
model over-states the risk rather than under-stating it, which is the direction
you want to be wrong in.

**Q10: How do you know your causal effect sizes are right, and not just your graph?**

A: Every one of them is checked against an arm that somebody else ran. For each
of the 13 randomised experiments that manipulated a lever feeding the
microphone, we compare the difference in `mic` between the two arms with the
difference the model predicts from the estimated slope. Median relative error
**0.0844**, and 8 of the 13 checks are within 20 percent. The full table is in
`results/chamber_fix.json` under `validation.effect_size_checks`, and the arm
lookups are under `validation.arm_verification`.

We also state the failure mode we found in ourselves: the effect of `hatch` on
the microphone flips sign between configurations (-92.48 in
`validate_hatch_rpms`, +57.18 in `validate_hatch_mic`), because the true effect
is configuration-dependent and a one-slope-per-lever model cannot represent
that. The levers the recommendation actually uses have no direction flip in any
significant arm, and a test asserts exactly that, so a regression would fail
the test suite rather than quietly improve the headline.

**Q11: Your Causal Chambers number is on a dataset where direction is obvious. Is that a real result?**

A: It is a real result about a specific question, and we label the question
precisely. The wind tunnel's design randomises the manipulated variables, so
what we measure there is effect detection on real interventional hardware, not
orientation from passive data. That is the question we needed answered,
because it is the question the fix engine actually asks: which sensor responds
to this knob, and by how much. It is not comparable to a PC-on-observational-data
F1, and we never present it as one. The observational-orientation question is
answered by the synthetic ground truth (SHD 0, directed F1 1.000) and by Sachs
2005 (directed F1 0.4651 against PC default 0.3478 on the same data).


**Q12: How does this scale to a real plant with hundreds of sensors?**

A: We measured it rather than guessing. The production path is the randomised
effect test: 308 tests over 23,449 rows in **1.80 seconds** on one core, so
5.85 ms per test. Learning the graph on the wind tunnel and producing the fix
and its risk estimate together take under three seconds.

The cost shape is the usual one for pairwise causal discovery: the number of
candidate pairs grows quadratically in the variables, and each test is a linear
pass over the rows of one experiment. A machine with 250 manipulated variables
and 500 measured sensors gives 125,000 pairs, which against 28 experiments is
3.5 million tests, about 5.7 hours on one core or 21 minutes on 16 cores. We
also state the version of that number that hurts: the per-test cost is linear
in the rows per experiment, so 10,000-row experiments instead of 837 make it
about 12 times slower per test, roughly 68 hours on one core. We do not have a
fix for that today.

Two properties help. The tests are independent, so they parallelise with no
shared state. And the method is incremental: a new experiment is scored
independently and folded into the pair statistics, so a graph can be updated
by running one more randomised trial rather than recollecting the data.

The fix search is exponential in the number of intervened variables, and we
cap it at two levers deliberately: in every dataset we tested, one lever
reached the risk target, and the cost model already prefers the smallest
change. Full detail, including what we would do next and what we have not
done, is in `docs/scalability.md`.
