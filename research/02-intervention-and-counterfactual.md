# CausalTwin — Interventions, Counterfactuals, and Finding the *Smallest* Effective Fix

Research file. Compiled 30 Nov 2026 from primary sources (Pearl/DoWhy docs, arXiv, library docs).

The hackathon problem statement (SNH-AI-01) demands:
- separate correlation from intervention-based causality
- simulate "what-if" interventions
- predict the downstream effect of an intervention
- **recommend the smallest intervention capable of preventing or mitigating the detected failure**

Its own example: *"Reducing parameter X by 7% is predicted to reduce failure probability by Y%, while
changing parameter Z produces negligible improvement."*

That last bullet is the differentiator. Everyone else will show a graph. You show a **decision**.

---

## 1. Classical foundation (established — cite it, don't reinvent it)

### 1.1 The do-operator

Pearl's intervention `do(X = x)` severs all incoming edges into X and forces X to x, propagating
through the remaining graph. Semantics: the causal effect of setting X to x versus leaving it natural.

- Pearl, *Causality* (2nd ed., 2009) — the canonical reference.
- DoWhy gcm docs: "Simulating the Impact of Interventions — What will happen to the variable Z if I
  intervene on Y?" https://www.pywhy.org/dowhy/main/user_guide/gcm_based_inference/answering_causal_questions/simulate_impact_of_interventions.html

Two forms, both supported by `dowhy.gcm`:
- **atomic**: `{'X': lambda x: 1}` → X is set to 1.
- **shift**: `{'X': lambda x: x + 0.5}` → X's distribution is shifted.

### 1.2 Backdoor / front-door adjustment

- **Backdoor criterion** (Pearl 1995): a set Z blocks every path from X to Y that enters X through
  an arrowhead. Then `E[Y|do(X=x)] = Σ_z E[Y|X=x,Z=z] P(Z=z)`.
- **Front-door criterion** (Pearl 1995): when there is no valid backdoor set but X→M→Y with M
  intercepting all directed paths and no unblocked backdoor from X to M.
- **Generalized Adjustment Criterion** (Perković et al., JMLR 2018) — necessary-and-sufficient for
  covariate adjustment. Ananke implements it.

### 1.3 Identifiability — the part competitors will skip

Not every causal effect is identifiable from observational data. Ananke implements the **One-Line ID**
algorithm (Shpitser & Pearl 2006; nested Markov properties for ADMGs), which returns True/False for
whether `p(Y | do(T))` is identified from the graph:

```python
from ananke.graphs import ADMG
from ananke.identification import OneLineID
from ananke.estimation import CausalEffect

G = ADMG(vertices, di_edges, bi_edges)
OneLineID(graph=G, treatments=['T'], outcomes=['Y']).id()   # True / False
```

**Hackathon use:** when your system says "you should do X", it can also say "this recommendation is
identified from the graph (confounders controlled)" vs. "this is only an association under a stated
assumption". That is an honesty layer competitors won't have, and it maps directly onto the
"confidence/explanation layer" the rules explicitly ask for.

Source: https://ananke.readthedocs.io/en/latest/notebooks/quickstart.html

### 1.4 Effect estimators

| Estimator | Needs | Notes |
|---|---|---|
| IPW (`ipw`) | treatment, outcome, adjustment set | simple, high variance |
| Outcome regression / g-formula (`gformula`) | same | low variance, biased if misspecified |
| AIPW (`aipw`) | same | doubly robust |
| Efficient Generalized AIPW (`eff-aipw`) | same | lowest asymptotic variance; **Ananke recommends this** |

Ananke outputs point estimate + bootstrap CI (`n_bootstraps`, `alpha`), via percentile intervals
(Schröder et al. 2011).

---

## 2. Counterfactuals — and the trap everyone falls into

### 2.1 What a counterfactual answers

> "I observed Z = z with X = x. What would Z have been had I intervened X := x'?"

Requires an **invertible SCM** (additive-noise form) — stronger assumptions than plain
interventional sampling. `dowhy.gcm`:

```python
cm = gcm.InvertibleStructuralCausalModel(nx.DiGraph([('X','Y'),('Y','Z')]))
cm.set_causal_mechanism('X', gcm.EmpiricalDistribution())
cm.set_causal_mechanism('Y', gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
cm.set_causal_mechanism('Z', gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
gcm.fit(cm, training_data)
gcm.counterfactual_samples(cm, {'X': lambda x: 5},
                           observed_data=pd.DataFrame({'X':[0],'Y':[5],'Z':[110]}))
```

Source: https://pywhy.org/dowhy/main/user_guide/gcm_based_inference/answering_causal_questions/computing_counterfactuals.html

### 2.2 THE key critique — cite this, it makes you look rigorous

**Karimi, Scholkopf & Valera, "Algorithmic Recourse: from Counterfactual Explanations to
Interventions", FAccT '21, arXiv:2002.06278.**
https://arxiv.org/abs/2002.06278

The companion survey by Karagiannis, Kafentzis, Kar & Liang is a different paper:
"Counterfactual Explanations and Algorithmic Recourses for Machine Learning: A Review",
ACM Computing Surveys, https://arxiv.org/abs/2010.10596

Abstract (verbatim, key part):
> "counterfactual explanations inform an individual where they need to get to, but **not how to get
> there**. In this work, we rely on causal reasoning to caution against the use of counterfactual
> explanations as a recommendable set of actions for recourse. Instead, we propose a shift of paradigm
> from recourse via nearest counterfactual explanations to recourse through minimal interventions
> in the causal model."

This is *exactly* the gap the hackathon problem statement is describing. Most teams will produce a
nearest-neighbour counterfactual and call it a recommendation. The literature says that is not
causally valid. Building the recommendation **through the causal model** is the defensible thing to do
— and you can say so in the writeup with a citation.

Follow-ups worth knowing:
- **Balke & Pearl (1994)** — original bounds for counterfactual effects under hidden confounding.
- **von Kuegelgen et al., "Algorithmic Recourse in Partially and Fully Confounded Settings Through Bounding
  Counterfactual Effects", arXiv:2106.11849** — bounds when you have latent confounders.
- **Raimondi, Lawrence & Chockler, "Equality of Effort via Algorithmic Recourse", arXiv:2211.11892** — the
  "minimal intervention" framing with **relative costs of interventions** and feasibility/plausibility
  constraints. Read this for the cost model.
- **Small et al., "Counterfactual Explanations via Locally-guided Sequential Algorithmic Recourse",
  arXiv:2309.04211** — sequential/greedy action ordering.

### 2.3 Do NOT build on DiCE / FACE / Growing Spheres for the recommendation

They are for feature-space recourse on a black-box predictor. They are not causal. Using them and
calling the output "an intervention" is exactly the mistake the causal-recourse literature criticises. You may still use
DiCE as a *contrast* in your README ("here is what a correlation-only system would have told you, and
here is why it is wrong").

---

## 3. "Smallest intervention" — the actual algorithmic content

There is no single named algorithm for this. It is a **constrained optimisation over the causal
model**. Three layers, each established methodology:

### Layer A — candidate action space
For each node X in the learned graph that is an ancestor of the failure/alarm outcome, enumerate
actionable interventions. Actionability comes from domain metadata — and causRCA ships it:
- `io` field: `input` vs `output` (do you control it?)
- `path`: `Lathe/Coolant/Filter` etc. — subsystem membership
- `comment`: plain-English mechanism description, e.g.
  *"When HP_Pump_Ok=False, then HP_Pump_isOff=True, i.e. the pump is turned off to prevent damage."*

These comments are effectively a free human-interpretable action catalogue. Use them.

### Layer B — effect estimation per action
For each candidate (X, x'): propagate `do(X=x')` through the fitted SCM / learned SEM and compute
`P(failure | do(X=x'))`. Two ways:

1. **Monte-Carlo over the fitted SCM** (what `dowhy.gcm.interventional_samples` does) — sample the
   exogenous noise once, re-simulate forward under the intervention, count failures.
   *This is the honest way to get a probability, not a point estimate.*
2. **Linear-SEM analytic path effect** — if the graph is linear, the effect of setting X is the sum of
   products of edge coefficients along all directed paths X→…→Y. Fast, closed form, and easy to
   explain to a judge: "the arrow from X to Y carries coefficient 0.42."

For causRCA specifically: the data is **78/92 boolean**. A linear-Gaussian SEM is wrong for it. Use
**discretised probabilistic mechanisms** (like the causRCA benchmark does: `discretize_dataset` at
500 ms, then chi-square/G-square conditional independence tests) and Monte-Carlo over a
**discrete Bayesian network** fitted to the learned DAG. `pgmpy` is the natural tool here; it is not
currently installed but installs cleanly.

### Layer C — the minimal-action search
Formalise as: find action set A and magnitudes minimising

```
  minimise   cost(A) = Σ_{x ∈ A} c(x) · |Δx| / range(x)
  subject to P(failure | do(A)) ≤ τ
```

with `c(x)` = intervention cost (downtime minutes, money, safety risk). This is a small
combinatorial problem; solve it by:

1. **Greedy / sequential**: evaluate all single-variable actions, take the best, re-evaluate with it
   fixed, repeat until the constraint is met or no action helps. (Greedy is not guaranteed optimal but
   is defensible, fast, and explainable — and the locally-guided sequential recourse framework is sequential.)
2. **Exhaustive for small candidate sets**: with ≤10 actionable ancestors, 2^k is trivial; do exact
   search and prove minimality. *This is a great claim for the writeup: "we prove this is the
   minimum-size intervention, not a heuristic."*
3. **Shapley-style attribution** of the causal effect across candidate actions — gives each action a
   contribution number, which is exactly the "X matters, Z does nothing" framing the rules ask for.
4. **Set-cover framing**: if you know which actions independently suppress which propagation paths,
   choosing a minimal action set is a set-cover problem (NP-hard in general, greedy gives 1-1/ln n
   approximation). Good to mention; greedy sequential search is the practical realisation.

**Minimum-cost machinery precedent:** "Causal Discovery by Interventions via Integer Programming"
(AAAI, https://ojs.aaai.org/index.php/AAAI/article/view/33810/35965) frames intervention design as an
optimisation problem solved by IP. "Identification of the smallest set of interventions required to
learn the causal relationships between a subset of edges" (arXiv:2301.03180) studies minimal
intervention sets from an information standpoint. Cite these to show the optimisation framing is
standard.

### Layer D — time-series propagation
For an industrial time series, an intervention at time t propagates *forward through time*. A clean
implementation: fit a **linear VAR** (or a temporal SEM) on the learned DAG's contemporaneous edges,
then for a candidate `do(X=x)` at t₀, roll the system forward:
`X[t₀] := x`, `Z[t] = Σ_{parents p} β_{p→z} · p[t-1] + noise`, and watch the failure/alarm
variable. This gives you a **failure-probability-over-time curve** — a beautiful demo artefact and
exactly the "digital twin" the problem statement names.

Note the causRCA limitation again: OPC-UA timestamps only reflect *published* time of value change,
so strict temporal ordering across variables is not guaranteed. State this; it justifies preferring
contemporaneous (PC/NOTEARS-style) structure over lag-based (PCMCI/Granger) structure.

---

## 4. What is established vs. what is YOUR contribution

| Component | Status | Source |
|---|---|---|
| do-operator semantics, backdoor/front-door adjustment | **Classical, textbook** | Pearl 2009 |
| Identifiability checking (One-Line ID) | **Established** (Shpitser & Pearl) | Ananke |
| IPW / g-formula / AIPW estimators | **Established** | Ananke, DoWhy |
| Counterfactual computation via invertible SCM | **Established** | DoWhy gcm |
| "Counterfactuals are not valid recourse" critique | **Established critique** | Karimi et al., FAccT '21 |
| Minimum-cost / minimal-intervention recourse | **Established framing** (equality of effort) | Raimondi et al. 2022 |
| Learning the graph from industrial data | **Established** (hard, baselines F1 0.29–0.40) | causRCA paper §3 |
| **Combining a learned graph + minimal-action search + quantitative proof of minimality on a real CNC dataset with expert ground truth** | **YOUR CONTRIBUTION** | — |
| **Bootstrapped edge-confidence + streaming graph update + intervention recommendation with a cost model and a verified failure-probability delta** | **YOUR CONTRIBUTION** | — |

---

## 5. What the submission should claim (and be able to prove)

1. "We did not recommend a correlated variable. We recommended an intervention on an ancestor of the
   alarm, and we show the interventional effect."
2. "Our recommendation is *provably minimal* among actionable ancestors (exhaustive search over the
   action set), and we show what the second-best option would have cost."
3. "Our intervention reduces predicted failure probability from X% to Y% — and we verify this by
   simulating the intervention in the fitted causal model, not by correlating."
4. "We compare against a correlation-only baseline (feature importance / random walk on the
   correlation graph) and show it recommends Z, which does nothing." ← this is the single most
   persuasive panel in the whole demo, because it is the literal framing of the problem statement.
5. "Our graph is X% F1 / Y SHD against the Fraunhofer expert graph." ← verifiable, published,
   beatable (see 04-sota-and-differentiation.md).

---

## 6. Libraries to use (all installable on Python 3.12)

| Need | Package | Status |
|---|---|---|
| Causal graph learning (PC/FCI/GES/LiNGAM) | `causal-learn` 0.1.4.8 | **installed** |
| GCM / do-operator / counterfactuals | `dowhy` 0.12 | **installed** |
| Identifiability + effect estimators | `ananke-causal` | install (py>=3.9) |
| Discrete BN fitting & simulation | `pgmpy` | install |
| Temporal propagation (VAR / PCMCI) | `tigramite` | install (causRCA benchmark uses it) |
| Graph viz / UI | `networkx`, `plotly`, `streamlit` | **installed** |

---

## Sources

- Pearl, *Causality: Models, Reasoning, and Inference* (2009)
- Karimi, Scholkopf, Valera. *Algorithmic Recourse: from Counterfactual Explanations to
  Interventions.* FAccT '21. https://arxiv.org/abs/2002.06278
- Karagiannis, Kafentzis, Kar, Liang. *Counterfactual Explanations and Algorithmic Recourses
  for Machine Learning: A Review.* ACM Computing Surveys. https://arxiv.org/abs/2010.10596
- von Kuegelgen, Agarwal, Zeitler, Mastouri, Scholkopf. *Algorithmic Recourse in Partially and
  Fully Confounded Settings Through Bounding Counterfactual Effects.*
  https://arxiv.org/abs/2106.11849
- Raimondi, Lawrence, Chockler. *Equality of Effort via Algorithmic Recourse.*
  https://arxiv.org/abs/2211.11892
- Small, Clark, McWilliams, Ambler, Sokol, Chan, Salim, Santos-Rodriguez. *Counterfactual
  Explanations via Locally-guided Sequential Algorithmic Recourse.*
  https://arxiv.org/abs/2309.04211
- Perković, Peters, Meinshausen, et al. *Complete graphical characterization and construction of
  adjustment sets in Markov equivalence classes of DAGs.* JMLR 2018.
- Shpitser, Pearl. *Identification of Joint Interventional Distributions in Recursive Semi-Markovian
  Causal Models.* AAAI 2006.
- Bhattacharya, Nabi, Shpitser. *Semiparametric Inference For Causal Effects In Graphical Models With
  Hidden Variables.* arXiv:2003.12659. https://arxiv.org/abs/2003.12659
- Ananke docs. https://ananke.readthedocs.io/en/latest/
- DoWhy gcm docs. https://pywhy.org/dowhy/main/user_guide/gcm_based_inference/
- *Causal Discovery by Interventions via Integer Programming.* AAAI.
  https://ojs.aaai.org/index.php/AAAI/article/view/33810/35965
- *Causal Discovery via Interventions: identifying the smallest set of interventions.*
  https://arxiv.org/abs/2301.03180
- Mehling, Pieper, Lüke, Döbelt, Ihlenfeldt. *Enabling Joint Benchmarking of Automated Root Cause
  Analysis and Causal Discovery in Manufacturing Using the causRCA Dataset.* Procedia CIRP 139
  (2026) 114–120. https://doi.org/10.1016/j.procir.2025.09.010
