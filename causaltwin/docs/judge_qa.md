# CausalTwin - Judge Q&A (5 hard questions, honest answers)

**Q1: How do you know CausalTwin isn't just fitting correlations?**

A: Structure comes from data + explicit constraints (PC/GES with tier/background knowledge), never from variable names or an LLM. The proof is the synthetic experiment: we apply each recommended fix to the **true pump SCM with the same exogenous noise** as the original failure. Causal fix prevents failure in 100% of cases; a pure ML-recourse model (which sees all variables and picks the best *predictive* lever) prevents it in only 5.6%. If it were just correlation, the ML-recourse model would do at least as well.

**Q2: What if PC gets an edge wrong?**

A: We report per-edge confidence (bootstrap frequency) and SHD/directed F1 against ground truth, so a wrong edge is visible, not hidden. On the synthetic machine the learned graph matches the true DAG exactly (SHD=0, directed F1=1.0). On real data, a wrong edge means the fix engine's candidate set is imperfect — we evaluate every candidate across B=20 bootstrap graphs and report *agreement*; if no fix reaches agreement >= 0.8, we say so and return the best with its agreement. We never hide uncertainty.

**Q3: Hidden confounders?**

A: The identifiability badge uses the backdoor criterion on the learned graph. We state plainly: hidden confounders can break identifiability. The causal-learn graph excludes confounding by construction (it assumes causal sufficiency), so on real data the badge is a best-effort "yes/no plus reason", not a guarantee. On the synthetic machine there are no hidden confounders by design, so the badge is valid there.

**Q4: Why discretize continuous variables into 3 bins?**

A: Because the real causRCA data is mostly boolean/categorical, and `fisherz` is invalid on discrete data (a hard rule: never use fisherz on boolean/categorical). We use `chisq`/`gsq` for discrete and `fisherz` only for the continuous synthetic data. 3-bin quantile discretisation keeps the discrete BN tractable; coarse bins approximate fine effects. This is an acknowledged limitation.

**Q5: Why not RL or DiCE (model-free recourse)?**

A: RL needs a reward signal and many environment interactions we don't have (we can't re-run a CNC lathe). DiCE (and other model-free recourse) optimizes a predictive model's output, which happily recommends decoys (e.g. fan_rpm). CausalTwin uses a *causal* model: do()-interventions cut a node from its parents, so only true causes move P(failure). The synthetic ground-truth experiment proves the difference (100% vs 5.6% fix success).

**Q6 (bonus): GATE B failed on real data — isn't that a problem?**

A: Yes, reported honestly. real_op is near steady-state so graph recovery scored directed F1 = 0.0 (Hydraulics) / 0.154 (Coolant), below the 0.25 gate. We did not invent numbers or switch to the fault data for learning (that would violate the no-pooling rule). The oracle validation (expert graph as ground truth, semi-synthetic) is labelled as such. The fix engine and what-if simulator are proven on the synthetic ground truth regardless.
