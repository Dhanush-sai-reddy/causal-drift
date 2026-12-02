# CausalTwin — State of the Art, Competitive Landscape, and Differentiation

Research file. Compiled 30 Dec 2026 (research pass 30 Nov 2026). Every paper here was read via its
arXiv abstract or full PDF from this machine.

**This file answers one question: 250 people are entering SNH'26. What will the other CausalTwin teams
build, and what do we build instead?**

---

## 1. The competitive landscape — someone has already built "CausalTwin"

This is the single most important section of the research. **"Causal Digital Twin" is an existing,
named line of research from 2021–2026.** You must know it, and you must not be confused with it.

### 1.1 The prior art you will be compared against

| Paper | arXiv | What it does | Where it falls short for you |
|---|---|---|---|
| **Causal Digital Twin from Multi-channel IoT** | 2106.02135 | State-space SVAR + time-varying Kalman Filter; "ladder graph" as the Causal Digital Twin; multi-channel IoT time series | Linear/SVAR only; **no ground truth**, no verification, no intervention recommendation, no operator workflow |
| **Evidence-based Prescriptive Analytics, CAUSAL Digital Twin and a Learning Estimation Algorithm** | 2104.05828 | **Explicitly does what-if analysis and counterfactual experimentation on CDTs** to find optimal set-points; learns online in real time; proof-of-principle on **real vibration data from bearings** | **No ground truth** — "results are very encouraging" is the claim; no verifiable metrics; a paper, not a tool |
| **Stochastic Formulation of Causal Digital Twin: Kalman Filter Algorithm** | 2105.05236 | Recasts SVAR as a state-space model; Kalman smoother better on noisy industrial IoT data | Same limits: no ground truth, no verification |
| **Structural & Granger CAUSALITY for IoT Digital Twin** | 2203.04876 | SVAR + Kalman + ICA; "fence graph" as CDT; applied to **NASA Prognostic Data Repository Bearing data**; notes counterfactual experiments | Same limits: no ground truth, no verification, no recommendation engine |
| **Causal Digital Twins for Cyber-Physical Security** | 2510.09616 | CDT framework for **water distribution/treatment** ICS; explicitly contrasts correlation-based detection with causal intervention + digital twin | Different domain (water, not manufacturing); no ground-truth graph |

**Read 2104.05828 carefully.** It is the closest thing to your project in the literature: what-if
analysis + counterfactual experimentation on a causal digital twin to find optimal set-points, learned
online in real time. Your differentiation must be explicit and structural, not "we also do what-if".

**Your structural advantages over all five:**
1. **They have no ground truth. You do.** All five end with qualitative claims ("encouraging results",
   "fence graph looks right"). You can print **F1 / SHD against an expert-validated graph**. This is
   not a feature you add — it is a category difference.
2. **They are linear/SVAR.** Your data is boolean and your learner is a proper CI-based structure
   learner with a categorical test.
3. **They don't recommend, they describe.** They estimate causal factors and simulate; they do not
   search over actions and return the *smallest* one that prevents the failure.
4. **They don't compare against a correlation baseline.** You will.

### 1.2 The modern neurosymbolic industrial-Copilot wave (2025–2026)

These are the papers most likely to have been produced by teams who also entered this hackathon.

| Paper | arXiv | Contribution | Metrics claimed |
|---|---|---|---|
| **CausalTrace: A Neurosymbolic Causal Analysis Agent for Smart Manufacturing** | 2510.12033 | Causal analysis module inside the "SmartPilot" industrial CoPilot; CD + counterfactual reasoning + RCA enriched by **industrial ontologies and knowledge graphs**; real-time operator interaction; C3AN evaluation framework; academic **rocket assembly testbed** | ROUGE-1 0.91 (ontology QA), **RCA MAP@3 94%**, PR@2 … |
| **CausalPulse: An Industrial-Grade Neurosymbolic Multi-Agent Copilot for Causal Diagnostics** | 2603.29755 | Multi-agent copilot unifying anomaly detection + CD + reasoning; neurosymbolic architecture on standardised agentic protocols; **being deployed in a Robert Bosch manufacturing plant**; end-to-end latency 50–60 s | success **98.0%** public / **98.73%** proprietary; per-criterion 98.75% planning, 97.3% self-reflection, 99.2% collaboration |
| **GALA+: Graph-Augmented LLM Agents for Root Cause Analysis and Incident Response in Microservices** | 2608.08968 | Graph-guided investigation in microservice telemetry | — |
| **Knowledge-Graph-Guided Retrieval-Augmented LLMs for Explainable RCA in Automotive HiL Validation** | 2608.11277 | KG-RAG for **automotive hardware-in-the-loop** time-series RCA | — |
| **NeSy-Edge** | 2603.21145 | Prior-constrained sparse symbolic causal graph + historical troubleshooting knowledge, edge-first deployment | up to 75% RCA accuracy |
| **RUN: Neural Granger CD for RCA in microservices** | 2402.01140 | Neural Granger + personalised PageRank for top-k root causes | — |
| **LLM-Augmented Knowledge Base Construction For RCA** | 2604.06171 | LLM-built KB for network RCA | — |
| **Causal Agent Replay (CAR)** | 2606.08275 | Models an **agent run as an SCM**, applies a do-operation to a step, re-executes the trajectory, measures the outcome shift; budget-bounded Monte-Carlo **Shapley** estimator; every effect with confidence intervals | recovers the pivotal step; Shapley recovers a 2-step interaction (0.44, 0.45) vs analytic 0.91 |

**Implication.** The "LLM agent + knowledge graph + causal graph + dashboard" playbook is now
**published, deployed at Bosch, and thoroughly crowded**. If you build that, you are entry #80 in a
crowded genre. CAR (2606.08275) is especially relevant: it does do-operations + Shapley attribution
+ confidence intervals — but on **LLM agent trajectories**, not on industrial sensor systems, and with
no ground-truth causal graph.

### 1.3 What a 6-day solo hackathon team will realistically build

Predicting the ~250 entrants (3 tracks × ~5 problems ≈ 80 per AI track, and CausalTwin is the
"hardest-looking" so probably fewer than half pick it — call it 25–40 CausalTwin teams):

| Likely build | Frequency | Our weakness if we match it |
|---|---|---|
| Synthetic data with a hand-written DAG → run PC/NOTEARS → draw a graph with networkx | very high | We'd look identical |
| Streamlit app with a slider that changes a value and shows a "predicted" outcome from a fitted linear model | high | We'd look identical |
| LLM asked to guess the causal graph from variable names, then visualised | high | We'd look identical — and we have a citation showing that's a trap (see §2) |
| Download TEP, run an anomaly detector, show "this sensor is anomalous" | medium | Weak: no causal content at all |
| Real dataset + real structure learner + honest evaluation | **rare** | ← this is us |
| Real dataset + verified metrics + intervention search with a cost model + proof of minimality | **almost nobody** | ← this is us, and it's ours alone |

### 1.4 The trap: LLMs must not guess your graph

**Heuresis / "Benchmarking and Enhancing Agentic Causal Discovery"** (arXiv:2610.22846, Oct 2026):
> "Most of them give the variables meaningful names, and an LLM shown only the names of the Tübingen
> cause-effect pairs already gets 99% of the directions right. With the names removed, the data are
> usually clean enough that picking a better algorithm than PC closes most of the gap."

That is a devastating and *useful* finding:
- **Do not** let an LLM infer edges from variable names. It looks impressive and is scientifically
  worthless — and the causRCA variable names (`HP_Pump_Ok`, `LT_Level_Ok`) are exactly the kind of
  self-describing names where a judge might suspect this.
- **Do** use a real structure learner, and say *why*: "we use PC with a categorical CI test, not an
  LLM, because LLM name-based inference is a shortcut that does not generalise (arXiv:2610.22846)."
  That is a *better* answer than approaches that use an LLM.
- **Do** use an LLM in the **explanation layer** only — turning a verified graph + expert edge comments
  into an operator-readable recommendation. That is defensible, cheap, and hits UX + Presentation.

Related negative results worth citing:
- **Corr2Cause** (arXiv:2306.05836, ICLR 2024): "we identify a key shortcoming of LLMs in terms of
  their causal inference skills" over 200K samples, 17 LLMs.
- **Structured Thinking Matters** (arXiv:2505.18034): "state-of-the-art LLMs — such as GPT-4 (F1 score:
  29.08) — only marginally" beat a simple baseline on causal inference.
- **CausalBN-Bench** (arXiv:2404.06349): evaluations of 19 LLMs across correlation / skeleton /
  direction tasks.
- **Causal Reasoning and LLMs** (arXiv:2305.00050, Microsoft Research) — the *positive* result: GPT-3.5/4
  reach 97% on pairwise causal discovery **from text**. Cite it only to explain why you deliberately
  don't use it for your graph.

---

## 2. Differentiation strategy — the five layers

### Layer 1 — Verifiable ground truth (the moat)

Nobody else will have this. causRCA ships an **expert-validated causal graph** (92 nodes / 104 edges)
plus **ground-truth fault causes and a timeline** for 100 hardware-in-the-loop fault runs.

You can print:
- F1 / SHD / precision / recall / orientation accuracy **against the expert graph**
- **MAP@3** for root-cause variable ranking, using the *same protocol* as the causRCA benchmark
- **time-to-diagnosis** against the recorded `cause_start_at` → `diagnosis_at` interval

And you can **beat published baselines**: PC/FCI get F1 0.29–0.40, FGES 0.13–0.27, PCMCI 0.16–0.29,
and the best RCA method (CausTR) gets MAP@3 0.77. The authors admit they used **default
hyperparameters without tuning** and **never evaluated runtime or real-time capability**. Both gaps
are yours.

### Layer 2 — Intervention, not correlation (the intellectual core)

The problem statement's own example is the test: *"Reducing parameter X by 7% is predicted to reduce
failure probability by Y%, while changing parameter Z produces negligible improvement."*

The literature gives you the correct framing:
- **Karimi, Scholkopf & Valera, FAccT '21** (arXiv:2002.06278): counterfactual explanations tell a person
  *where* to get to, **not how to get there**; recourse must go through interventions in the causal
  model.
- **Raimondi, Lawrence & Chockler (2022)** (arXiv:2211.11892): "equality of effort" via **minimal interventions**, with
  **relative costs** of interventions and feasibility/plausibility constraints.
- **Small et al.** (arXiv:2309.04211): sequential, locally-guided recourse.
- **Balke & Pearl (1994)** and **von Kuegelgen et al.** (arXiv:2106.11849): bounds when confounders are hidden.

Your move: **prove the recommendation is minimal** (exhaustive search over a small actionable
ancestor set) and **prove the effect** (Monte-Carlo simulation through the fitted causal model, not a
correlation). Then run the same recommendation through a **correlation-only baseline** and show it
picks the useless variable. That A/B is the single most persuasive 30 seconds in the demo.

### Layer 3 — Effect-level validation (the modern-evaluation edge)

The evaluation literature has moved past SHD:
- **"Evaluating Causal Models by Comparing Interventional Distributions"** (arXiv:1608.04698):
  structural measures "correspond poorly to the accuracy of estimated interventional distributions".
- **"Effect-Level Validation for Causal Discovery in Interactive Telemetry"** (arXiv:2602.08340):
  treat the graph as a **structural hypothesis**, require the target effect to be **identifiable**,
  then validate with cross-algorithm stability, placebo, subsampling and E-value diagnostics.
- **"Separation-based distance measures"** (arXiv:2402.04952) and **"Challenges and Considerations in
  the Evaluation of Bayesian Causal Discovery"** (arXiv:2406.03209): the community knows SHD is weak.

**Your claim:** *"We don't just report SHD. We report the probability of failure under our
recommended intervention, verified by simulation, with a confidence interval — and we check the effect
is identifiable given the graph."* Ananke gives you the identifiability check
(`OneLineID(...).id()` → True/False).

### Layer 4 — The named open problem: real-time / streaming causal discovery

The causRCA authors state in their own future-work:
> "Our benchmarks also did not consider computational efficiency, runtime aspects, or real-time
> capabilities, which are critical for deployment."

**A streaming/online causal graph that updates as the machine runs, with edge confidence, is an
explicitly open problem named by the dataset's own authors.** Combine it with:
- **Bootstrap aggregation for confidence** (arXiv:2306.08946) — uncertainty estimation for CI-based
  time-series CD, preserving temporal dependence; bagging + per-link confidence.
- **TCD-Arena** (arXiv:2605.03045) — ensembles improve general robustness across 33 assumption
  violations, ~30M CD attempts.
- **UnCLe** (arXiv:2511.03168) and **ECR-Net** (arXiv:2605.25211) — dynamic/evolving causal graphs
  when the structure changes.
- **"Reconstructing regime-dependent causal relationships"** (arXiv:2007.00267) — different causal
  structure per regime, which is exactly a machine switching between operating states.

**Your claim:** *"The published benchmarks are offline and untuned. Ours updates continuously, reports
per-edge confidence, and runs in <N seconds per update."*

### Layer 5 — Target-centric, not graph-centric (the framing edge)

**"A Synthetic Benchmark for Target-Centric Causal Discovery in Industrial Processes"**
(arXiv:2611.17556, Nov 2026):
> "Causal discovery promises to find which recorded variables drive a process target ... The graph is
> built around the target: without sensor error, every non-cause can be distinguished from the direct
> causes by conditioning on them or by time order."

**Your claim:** *"We don't rebuild the machine's whole causal map. We find what caused THIS failure."*
That is both the correct engineering framing (arXiv:2611.17556) and the hackathon's framing. Other approaches
who try to learn all 92 edges will collapse to F1 ~0.15 and lose; you scope to the alarm's ancestors and
win.

Corroborating: **"Causal Discovery in Action"** (arXiv:2603.22620) — cascade/chain-reaction systems
are uniquely identifiable from **blocking interventions**; industrial faults *are* cascades. And
**TSCD** (arXiv:2606.18074) — causal order identifiable from observational **+ interventional**
covariance, no Gaussianity assumption (causRCA has interventions).

---

## 3. Ranked feature list — score impact ÷ build hours

Judging: Technical Implementation 25%, Innovation & Originality 20%, Problem Solving & Impact 20%,
UX 15%, Scalability & Feasibility 10%, Presentation & Demonstration 10%.

| # | Feature | Score impact | Build hours | Why it wins |
|---|---|---|---|---|
| 1 | **Verified metrics vs the expert graph** (F1/SHD/PR/orientation, per subsystem) | ★★★★★ | 3–4 | Nobody else can. Owns Technical Implementation + Innovation (45%). Directly beatable published baselines. |
| 2 | **Alpha sweep + ensemble (PC/FCI/FGES majority vote) beating the published baselines** | ★★★★★ | 3–4 | The paper's own baselines are untuned. A better F1 with a published comparison is unarguable. |
| 3 | **Smallest-intervention search with a cost model + proof of minimality** | ★★★★★ | 6–8 | The problem statement's literal ask. Few approaches will do it. Karimi et al. give the framing. |
| 4 | **Correlation-only baseline vs causal recommendation, side by side** | ★★★★★ | 2–3 | Cheapest possible proof that you did the hard thing. The single best demo slide. |
| 5 | **Effect-level metric: P(failure \| do(X=x)) with CI, simulated** | ★★★★☆ | 4–5 | Modern evaluation standard; bridges graph → decision; satisfies "confidence/explanation layer". |
| 6 | **Expert edge comments + node metadata as the explanation layer** | ★★★★☆ | 1–2 | Free (the data ships it). Turns a graph into an operator narrative. Huge UX/presentation return for ~1 hour. |
| 7 | **Ground-truth time-to-diagnosis** (cause_start_at → diagnosis_at) | ★★★★☆ | 1–2 | A number every judge understands instantly. Nearly free once the loader works. |
| 8 | **Per-edge bootstrap confidence / stability** | ★★★★☆ | 3–4 | Cites arXiv:2306.08946; turns "a graph" into "a graph with quantified uncertainty" = the rules' "confidence/explanation layer". |
| 9 | **Streaming/online graph update + runtime table** | ★★★★☆ | 4–6 | Explicitly named as an open gap by the dataset's own authors. Also serves Scalability 10%. |
| 10 | **Target-centric scoping (alarm ancestors only)** | ★★★☆☆ | 1–2 | Saves you from the F1 0.15 collapse; cites arXiv:2611.17556. Mostly a framing decision. |
| 11 | **Identifiability badge on each recommendation** | ★★★☆☆ | 2–3 | "This recommendation is identified from the graph" vs "this rests on an assumption". Sophisticated, cheap-ish, very few other approaches. |
| 12 | **Replay of a historical incident under the recommended intervention** | ★★★☆☆ | 3–4 | Counterfactual replay of the real fault. Great demo, medium cost. |
| 13 | **LLM-generated operator-facing explanation** | ★★★☆☆ | 2–3 | Hits UX + Presentation. Use for explanation only, never for the graph. Cite arXiv:2610.22846 for why. |
| 14 | **Second dataset (ACCP/ESS or Causal Chambers)** for generality | ★★☆☆☆ | 4–8 | Nice-to-have. Low score return per hour; only do if ahead of schedule. |

### Cheap differentiators (high score, low hours) — do these first
**#4 (2–3h), #7 (1–2h), #6 (1–2h), #10 (1–2h).** Together ~6 hours for the sharpest marginal score
improvement available. They are also the four things a judge remembers.

### Do NOT spend hours on
- A foundation model / transformer for structure learning (Arrow, TabCausal, CDFM) — training or
  fine-tuning is out of budget and adds nothing a CI test can't do here.
- An LLM guessing edges (arXiv:2610.22846 says it's a shortcut).
- A fancy multi-agent LLM architecture — CausalPulse/CausalTrace already did that at Bosch scale.
- TEP as the primary dataset — no ground-truth graph, so nothing to verify.
- Perfect full-graph F1. It collapses (0.15) and is an NP-hard problem (Chickering 1996).

---

## 4. The submission's argument, in five sentences

1. Most AI systems predict *what will happen*. We determine *why*, and we *prove* it: our causal
   graph is recovered from real CNC lathe data and scored against an expert-validated ground-truth
   graph (**F1 X, SHD Y**), beating published baselines that used default settings.
2. Correlation is not enough. Using the causal model we simulate interventions and report
   **P(failure | do(X=x))** with confidence intervals — not a feature-importance score.
3. We recommend the **smallest** effective intervention: a costed search over actionable ancestors,
   with a **proof of minimality** and the runner-up option priced.
4. It runs on a live machine: the graph updates as data arrives, with per-edge confidence — the
   open gap the dataset's own authors named.
5. The operator sees why: every edge carries its mechanism, every recommendation carries its
   evidence and its identifiability status.

---

## 5. What would sink us (and the guard)

| Risk | Guard |
|---|---|
| Graph F1 comes out ~0.30 and we can't beat the baseline | The paper's baselines are untuned; if a sweep doesn't beat them, fall back to **target-centric** (alarm ancestors only), where the numbers are far better, and report that scope honestly |
| Boolean data breaks the CI tests | Use `chisq`/`gsq`, never `fisherz`; discretise at 500 ms like the reference implementation |
| The intervention engine is under-precise | Use Monte-Carlo over a discrete BN fitted to the learned DAG + CPTs; report CIs; if the effect is too noisy, report the *ranking* of actions (still causal) rather than a false precision |
| The demo breaks on submission night | Deploy publicly by Day 5; record a 2–3 min demo video as a fallback; cache the learned graph to disk so the app starts even if recompute fails |
| A judge says "an LLM could have done this" | Pre-empt with arXiv:2610.22846: LLM name-based direction inference is a shortcut that doesn't generalise; we use a CI test with a categorical test and verify against ground truth |
| A judge says "SHD isn't a good metric" | Agree, then show the effect-level metric too (arXiv:1608.04698, 2602.08340) |
| We run out of time | Ship features 1, 2, 4, 6, 7, 10 (≈12 hours). That is already a winning submission. |

---

## 6. Complete source list for this file

- Vinnik, S., et al. *Causal Digital Twin from Multi-channel IoT.* arXiv:2106.02135
- Liao, Y., et al. *Evidence-based Prescriptive Analytics, CAUSAL Digital Twin and a Learning
  Estimation Algorithm.* arXiv:2104.05828
- *Stochastic Formulation of Causal Digital Twin: Kalman Filter Algorithm.* arXiv:2105.05236
- *Structural & Granger CAUSALITY for IoT Digital Twin.* arXiv:2203.04876
- *Causal Digital Twins for Cyber-Physical Security.* arXiv:2510.09616
- *CausalTrace: A Neurosymbolic Causal Analysis Agent for Smart Manufacturing.* arXiv:2510.12033
- *CausalPulse: An Industrial-Grade Neurosymbolic Multi-Agent Copilot for Causal Diagnostics.*
  arXiv:2603.29755
- *GALA+: Graph-Augmented LLM Agents for RCA and Incident Response in Microservices.* arXiv:2608.08968
- *Knowledge-Graph-Guided RAG LLMs for Explainable RCA in Automotive HiL Validation.* arXiv:2608.11277
- *NeSy-Edge: Neuro-Symbolic Trustworthy Self-Healing in the Computing Continuum.* arXiv:2603.21145
- *Causal Agent Replay: Counterfactual Attribution for LLM-Agent Failures.* arXiv:2606.08275
- *RUN: RCA in Microservices Using Neural Granger Causal Discovery.* arXiv:2402.01140
- *LLM-Augmented Knowledge Base Construction For Root Cause Analysis.* arXiv:2604.06171
- *Benchmarking and Enhancing Agentic Causal Discovery (Heuresis).* arXiv:2610.22846
- *Can Large Language Models Infer Causation from Correlation?* arXiv:2306.05836 (ICLR 2024)
- *Structured Thinking Matters: Improving LLMs Generalization in Causal Inference Tasks.*
  arXiv:2505.18034
- *CausalBN-Bench.* arXiv:2404.06349
- *Causal Reasoning and Large Language Models.* arXiv:2305.00050
- *Integrating Large Language Model for Improved Causal Discovery.* arXiv:2306.16902
- *GUIDE: Generalized-Prior and Data Encoders for DAG Estimation.* arXiv:2509.23992
- *Causal Modeling of Adverse Pregnancy Outcomes via Adaptive LLM Proposals.* arXiv:2608.21079
- *Expert-Aided Causal Discovery of Ancestral Graphs.* arXiv:2309.12032
- *Paths to Causality: Informative Subgraphs Within Knowledge Graphs for Knowledge-Based CD.*
  arXiv:2506.08771
- *A Knowledge-Informed Pretrained Model for Causal Discovery.* arXiv:2603.20842
- *Arrow: A Foundation Model for Causal Discovery.* arXiv:2605.07204
- *TabCausal: Pretraining Across Causal Environments for Tabular Causal Discovery.* arXiv:2605.31156
- *CDFM: Towards a General-Purpose Causal Discovery Foundation Model.* arXiv:2607.11508
- *Algorithmic Recourse: from Counterfactual Explanations to Interventions.* arXiv:2002.06278 (FAccT 2020)
- *Equality of Effort via Algorithmic Recourse.* arXiv:2211.11892
- *Algorithmic Recourse in Partially and Fully Confounded Settings.* arXiv:2106.11849
- *Counterfactual Explanations via Locally-guided Sequential Algorithmic Recourse.* arXiv:2309.04211
- *Cost and Actual Causation.* arXiv:1707.09704
- *Efficient Intervention Design for Causal Discovery with Latents.* arXiv:2005.11736
- *Intervention Efficient Algorithms for Approximate Learning of Causal Graphs.* arXiv:2012.13976
- *Evaluating Causal Models by Comparing Interventional Distributions.* arXiv:1608.04698
- *Effect-Level Validation for Causal Discovery in Interactive Telemetry.* arXiv:2602.08340
- *Separation-based distance measures for causal graphs.* arXiv:2402.04952
- *Challenges and Considerations in the Evaluation of Bayesian Causal Discovery.* arXiv:2406.03209
- *OCDB: Revisiting Causal Discovery with a Comprehensive Benchmark and Evaluation Framework.*
  arXiv:2406.04598
- *Bootstrap aggregation and confidence measures to improve time series causal discovery.*
  arXiv:2306.08946
- *TCD-Arena: Assessing Robustness of TSCD Methods Against Assumption Violations.* arXiv:2605.03045
- *CausalCompass: Evaluating the Robustness of Time-Series Causal Discovery in Misspecified Scenarios.*
  arXiv:2602.07915
- *The Robustness of Differentiable Causal Discovery in Misspecified Scenarios.* arXiv:2510.12503
- *Assumption violations in causal discovery and the robustness of score matching.* arXiv:2310.13387
- *Evidence from a Multi-Regime Causal Discovery Benchmark.* arXiv:2611.26383
- *A Synthetic Benchmark for Target-Centric Causal Discovery in Industrial Processes.* arXiv:2611.17556
- *A Benchmark of Causal vs. Correlation AI for Predictive Maintenance.* arXiv:2512.01149
- *Causal Discovery in Action: Learning Chain-Reaction Mechanisms from Interventions.* arXiv:2603.22620
- *Tensor-based second-order causal discovery.* arXiv:2606.18074
- *UnCLe: Towards Scalable Dynamic Causal Discovery in Non-linear Temporal Systems.* arXiv:2511.03168
- *Evolving Causal Regulatory Networks (ECR-Net).* arXiv:2605.25211
- *Reconstructing regime-dependent causal relationships from observational time series.* arXiv:2007.00267
- *SCOPE: Relaxed Sparsest-Permutation Formulation for Causal Discovery at Scale.* arXiv:2605.05568
- *Smoothing the Landscape: Causal Structure Learning via Diffusion Denoising Objectives.*
  arXiv:2604.02250
- *Mapping and Advancing the Scalability-Accuracy Frontier of Nonlinear Causal Discovery.*
  arXiv:2610.03258
- *CausalArena: Benchmarking Causal Discovery in the Foundation Model Era.* arXiv:2609.11897
- *Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments?* arXiv:2611.09934
- *Forecasting Associations, Not Interventions: A Preregistered Causal Audit of Covariate-Aware Time
  Series Foundation Models.* arXiv:2610.31869
- *CausalRivers.* arXiv:2503.17452 (ICLR 2025)
- *Mehling et al., causRCA.* Procedia CIRP 139 (2026) 114–120. https://doi.org/10.1016/j.procir.2025.09.010
- *Causal Chambers.* Nature Machine Intelligence 2025. https://www.nature.com/articles/s42256-024-00964-x
- causaliq (Amazon/Pfaff). https://github.com/causaliq/discovery
