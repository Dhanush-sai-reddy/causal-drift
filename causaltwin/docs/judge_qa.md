# CausalTwin - Judge Q&A (5 hard questions, honest answers)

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
