# CausalTwin — Causal Discovery Algorithms: What to Use and What to Avoid

Research file. Compiled 30 Nov 2026 from primary sources (arXiv abstracts + official library docs read
on the machine). The target dataset is causRCA, whose variables are **78/92 boolean** — that single
fact drives most of the recommendations here.

**Bottom line:** for causRCA, run **PC (stable-PC) with a categorical CI test** as the primary learner,
sweep alpha, and aggregate by **majority voting across the 170 normal-operation recordings** (this is
exactly the causRCA authors' protocol). Add **FGES** as a second opinion. Everything else in this
survey is context for the writeup, not code to ship.

---

## 1. Why the data type decides the algorithm

causRCA `all_nodes.csv` datatypes: **bool 78, float 8, int 3, str 3** (of 92).

| Data type | Valid CI test | Notes |
|---|---|---|
| Boolean / categorical | **chi-square (`chisq`)**, **G-square (`gsq`)**, or likelihood-ratio | `causal-learn` ships all three: `causallearn.utils.cit.chisq`, `.gsq`, `.fisherz`, `.kci`, `.mv_fisherz` |
| Continuous | **Fisher-Z (`fisherz`)** | assumes linear-Gaussian; invalid on booleans |
| Mixed | none is universally right | discretise to categorical, or split the graph by node type |

**Fisher-Z is the causal-learn default and it is WRONG for 85% of causRCA's variables.** The causRCA
benchmark code confirms the correct choice — `src/causrca/cd_models/cd_models.py`:

```python
from causallearn.utils.cit import fisherz, chisq, gsq, mv_fisherz, kci
...
class PCModel(CausalDiscoveryModel):
    def __init__(self, alpha=0.05, indep_test='chisq', stable=True, **kwargs):
```

and it **discretises the time series to a 500 ms fixed grid** first
(`src/causrca/utils/discretize.py`, `time_step_ms=500`), because the OPC-UA historian only emits rows
when a value changes.

Also note their preprocessing detail: `np.absolute(data_clean.to_numpy().astype(float))` and
`fillna(method='ffill').fillna(value=0)` — the data is treated as non-negative magnitudes.

**Practical consequence:** your pipeline must (1) resample the long format onto a fixed 500 ms grid
with forward-fill, (2) encode booleans as 0/1, (3) run PC with `indep_test='chisq'` or `'gsq'`.
Skip any of these and the numbers will look nothing like the published baselines.

---

## 2. The algorithm comparison table

Legend — ✅ realistic in a 6-day solo sprint · ⚠️ possible but risky · ❌ do not ship.

| Algorithm | Core idea | Key assumptions | Data type | 92 vars / ~180k rows | Python impl | Verdict |
|---|---|---|---|---|---|---|
| **PC / stable-PC** | Skeleton by conditional-independence tests, then orient by v-structures + Meek rules. `stable=True` avoids order dependence. | faithfulness, Markov, causal sufficiency (or FCI for latents); **no linearity** | categorical OK (`chisq`/`gsq`) | minutes | `causal-learn` `pc()` | ✅ **PRIMARY** |
| **FCI** | Like PC but allows latent confounders → outputs a PDAG with bidirected edges. | same minus causal sufficiency | categorical OK | minutes | `causal-learn` `fci()` | ✅ **PRIMARY (backup)** |
| **GES / FGES / DGES** | Score-based: search over equivalence classes maximising a BIC-like score with acyclicity constraints. | Markov, faithfulness (weaker), no required linearity | score function must match data type; BIC on binarised data works | minutes (FGES faster than GES) | `causal-learn` `ges()`; causRCA bundles its own FGES (`causrca/cd_models/pkgs/fges_base.py`) | ✅ **SECOND OPINION** |
| **LiNGAM (ICA / Direct / VAR)** | Non-Gaussianity of the residuals identifies direction. | **non-Gaussian noise** — false for boolean alarm data | continuous | fast | `causal-learn` `ica_lingam`, `direct_lingam`, `var_lingam` | ❌ skip (assumption broken) |
| **NOTEARS (linear)** | Turns structure learning into **continuous optimisation**: acyclicity becomes a smooth equality constraint `h(W)=0`. | linear SEM, Gaussian noise, acyclicity; no sparsity unless L1 | continuous | fast | `gCastle`, custom | ⚠️ continuous-only; also see the critique below |
| **NOTEARS-MLP / NTS-NOTEARS** | NOTEARS with an MLP / 1D-CNN mechanism model → nonlinear, and NTS-NOTEARS adds time-lags + prior knowledge. | nonlinear SEM; NTS-NOTEARS assumes stationarity | continuous | slower | `gCastle` `NotearsNonlinear`; NTS-NOTEARS arXiv:2109.04286 | ⚠️ cite, don't build |
| **DYNOTEARS** | NOTEARS extended to dynamic Bayesian nets: contemporaneous **and** lagged edges jointly, with acyclicity on the contemporaneous block. | stationarity; VAR-style | continuous | fast | `gCastle`, custom | ⚠️ cite (temporal story) |
| **PCMCI+ / LPCMCI** | CI-based search over lagged structures for time series; PCMCI+ (arXiv:2003.03685) extends PC to contemporaneous + lagged, fixing PC's low recall under autocorrelation. | stationarity, causal sufficiency (LPCMCI relaxes) | continuous (ParCorr) / categorical (CMIsymb, Gsquared) | minutes | `tigramite` (used by the causRCA benchmark) | ⚠️ cite — causRCA's OPC-UA timestamps make lag ordering unreliable |
| **Granger / VAR** | Does X at time t−1 improve prediction of Y at time t? | stationarity, linear | continuous | fast | `statsmodels`, `causal-learn` `linear_granger` | ⚠️ correlation-ish; not causal identification |
| **SCORE** | Uses the score of the data distribution `∇log p(X)`; the **Jacobian of the score** reveals which variables cause which. | nonlinear **additive Gaussian** noise | continuous | fast (their claim) | arXiv:2203.04413 | ⚠️ cite |
| **DAS (Discovery At Scale)** | Second-derivative of log-likelihood → whole graph from the score, avoiding an expensive pruning step. >10× faster than prior score matching. | nonlinear additive Gaussian | continuous | very fast | arXiv:2304.03382 | ⚠️ cite |
| **DAG-GNN** | GNN encoder + learned adjacency, trained with a DAG decoder and acyclicity regulariser. | differentiable, i.i.d. | continuous | needs GPU | arXiv:1904.10098 | ❌ 6 days is not enough |
| **Amortized CD (AVICI / CSIvA)** | Train one transformer to map a dataset → a graph, amortising per-dataset search. | i.i.d.; transfer depends on the training prior | mixed | training cost | arXiv:2006.10833; CSIvA critique arXiv:2405.16924 | ❌ skip |
| **Foundation models (Arrow, TabCausal, CDFM)** | Pretrained transformer that factorises a DAG into skeleton + topological order, zero/few-shot on new tabular data. | pretraining distribution overlaps test SCMs | tabular | inference fast | arXiv:2605.07204 (Arrow), 2605.31156 (TabCausal), 2607.11508 (CDFM) | ❌ skip; **but cite** |
| **Causal Chambers / CausalRivers (temporal)** | Causal Chambers: physical lab systems with recorded interventions, for testing causal methods on real hardware. CausalRivers: 666-node river-discharge ground truth spanning 5 years of high-resolution time series. | — | time series | — | arXiv:2404.11341; arXiv:2503.17452 | ❌ dataset only |
| **LLM-assisted CD** | LLM proposes a prior adjacency; data verifies it. | — | mixed | — | error-tolerant LLM CD arXiv:2306.16902; GUIDE arXiv:2509.23992 | ❌ for the graph; ✅ for the *explanation layer* |

---

## 3. The three citations that make your writeup bulletproof

### 3.1 NOTEARS has a published robustness critique

**"Unsuitability of NOTEARS for Causal Graph Discovery"** (arXiv:2104.05441):
> "we analyze the NOTEARS method, for which we demonstrate a lack of scale-invariance. We show that
> NOTEARS is a method that aims to identify a parsimonious DAG from the data that explains the residual
> variance. We conclude that NOTEARS is not suitable for identifying truly causal relationships from
> the data."

Related: "On the Role of Entropy-based Loss for Learning Causal Structures with Continuous
Optimization" (arXiv:2106.02835) — the least-squares loss is only justified under Gaussian noise.
And "Tearing Apart NOTEARS: Controlling the Graph Prediction via Variance Manipulation"
(arXiv:2206.07195).

**How to use it:** if a judge asks "why not NOTEARS?", you answer with a published argument instead of
an opinion — least-squares loss on boolean alarm data with non-Gaussian noise is the wrong objective.
This is a free credibility point.

### 3.2 Robustness under assumption violations is the live research frontier

- **"The Robustness of Differentiable Causal Discovery in Misspecified Scenarios"**
  (arXiv:2510.12503, Oct 2025) — benchmarks mainstream methods under **eight** assumption violations;
  finds differentiable methods robust on SHD and SID **except under scale variation**.
- **"Assumption violations in causal discovery and the robustness of score matching"**
  (arXiv:2310.13387) — score matching is surprisingly robust in false-positive/false-negative rate.
- **"CausalCompass: Evaluating the Robustness of Time-Series Causal Discovery in Misspecified
  Scenarios"** (arXiv:2602.07915, Feb 2026) — no single method wins across settings; deep-learning
  methods lead on average; includes hyperparameter sensitivity analysis.
- **"TCD-Arena"** (arXiv:2605.03045, May 2026) — ~30 million CD attempts across 33 assumption
  violations, and finds **ensembles improve general robustness**.
- **"Evidence from a Multi-Regime Causal Discovery Benchmark"** (arXiv:2611.26383, Nov 2026) — on real
  data, several methods have **higher mean SHD than the empty graph** while their directed F1 is
  ~0.31–0.34. A blunt instrument can still look good on F1 while being worse than useless.

**How to use it:** an **ensemble** (PC + FCI + FGES, majority vote) is not a cop-out — it is what
TCD-Arena says improves robustness. And a **calibrated alpha sweep** is exactly the "hyperparameter
sensitivity analysis" the 2026 benchmarks call for.

### 3.3 The metric you report matters more than the algorithm

- **"Evaluating Causal Models by Comparing Interventional Distributions"** (arXiv:1608.04698):
  > "structural measures often correspond poorly to the accuracy of estimated interventional
  > distributions."
- **"Effect-Level Validation for Causal Discovery in Interactive Telemetry"** (arXiv:2602.08340, 2026):
  treats discovered graphs as **structural hypotheses**, keeps only graphs whose target effect is
  *identifiable* with adequate treatment-control overlap, then validates with cross-algorithm
  stability, placebo, subsampling and E-value diagnostics. It finds identifiability rates **do not
  transfer** between datasets.
- **"Separation-based distance measures for causal graphs"** (arXiv:2402.04952): SHD is a poor
  summary of whole-graph quality when the learner outputs equivalence classes rather than one graph.
- **"Challenges and Considerations in the Evaluation of Bayesian Causal Discovery"**
  (arXiv:2406.03209): the community openly struggles to evaluate causal discovery.
- **OCDB** (arXiv:2406.04598) provides metrics for **both** structure differences and causal effects.

**How to use it:** report F1/SHD *and* an **effect-level** metric (does your intervention actually
reduce failure probability, verified by simulation). This is the bridge from "graph" to "decision" —
and it is exactly what the hackathon problem statement rewards.

---

## 4. Evaluation metrics — exactly how to compute them

### 4.1 The four you must report

| Metric | Definition | Code |
|---|---|---|
| **SHD** | 1 per missing edge, 1 per extra edge, 1 per reversed edge | `len(t - l) + len(l - t)` on edge sets |
| **Adjacency P / R / F1** | Undirected skeleton agreement | see below |
| **Orientation accuracy** | Of adjacencies both graphs agree on, how often is the arrow correct? | see below |
| **MAP@3** | Ranking quality for root-cause variables (the causRCA protocol) | `causrca/eval/rca/helpers_rca_eval.py::calculate_mapk` |

```python
def shd(truth, learned):
    t = {(u, v) for u, v in truth.edges()}
    l = {(u, v) for u, v in learned.edges()}
    return len(t - l) + len(l - t)

def adjacency_prf(truth, learned):
    t = {frozenset((u, v)) for u, v in truth.edges()}
    l = {frozenset((u, v)) for u, v in learned.edges()}
    tp = len(t & l)
    p = tp / len(l) if l else 0.0
    r = tp / len(t) if t else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp}

def orientation_accuracy(truth, learned):
    t = {frozenset((u, v)): (u, v) for u, v in truth.edges()}
    l = {frozenset((u, v)): (u, v) for u, v in learned.edges()}
    shared = set(t) & set(l)
    if not shared:
        return 0.0
    return sum(t[e] == l[e] for e in shared) / len(shared)
```

**Important convention:** the causRCA benchmark uses **directed** F1 (direction matters). Their Table 3
reports one F1 and one SHD per algorithm. Reproduce their convention so your numbers are comparable
to the published baselines — a judge who reads the paper should see your numbers next to theirs.

### 4.2 gCastle's utilities (if you use gCastle)

`gcastle.evaluation` provides `SHD`, `Precision`, `Recall`, `F1`, `AUROC`, `AUPRC` computed against a
reference graph for linear-Gaussian DAGs. Reference: https://github.com/huawei-noah/trustworthyAI
(README table maps every method to its arXiv paper).

`causal-learn` exposes `GeneralGraph` objects; `cg.G.graph` is the adjacency matrix where
`G[j, i] == 1 and G[i, j] == -1` means **i → j**. Convert to `networkx.DiGraph` for plotting and for
your own metric code.

### 4.3 The causRCA baseline you must beat (Table 3 of the paper)

| Algo | Coolant F1 / SHD | Hydraulics F1 / SHD | Probe F1 / SHD | Full F1 / SHD |
|---|---|---|---|---|
| PC | 0.29 / 14 | **0.40** / 13 | 0.37 / 10 | 0.15 / 99 |
| FCI | 0.29 / 14 | **0.40** / 13 | 0.37 / 10 | 0.15 / 99 |
| FGES | 0.13 / 30 | 0.27 / 33 | 0.25 / 17 | 0.20 / 157 |
| PCMCI | 0.26 / 14 | 0.16 / 37 | 0.29 / 26 | 0.20 / 264 |

And the authors say why these are beatable:
> "Our evaluation used default hyperparameters without extensive tuning, which likely contributed to
> the modest performance. Better parameter selection can improve causal discovery accuracy and partly
> mitigate the observed effects."

Also, their aggregation method:
> "We implemented dataset ensemble learning with majority voting – executing algorithms on multiple
> sub-datasets and determining edge presence by majority votes. Concatenation approaches showed
> significantly worse performance and runtime."

→ **Ensemble by majority voting over the 170 recordings, not concatenation.** Their implementation is
in `eval/cd/calc_graph.py::CausalGraphLearner.__learn_by_majority_voting` (threshold 0.5).

---

## 5. What the 2024–2026 frontier adds (all citable, none shippable)

| Paper | arXiv | Contribution | Use in your writeup |
|---|---|---|---|
| CausalRivers | 2503.17452 | Largest in-the-wild CD benchmark for time series; river discharge, 666 + 494 stations | "the field's own largest real-world benchmark is river hydrology — industrial CD is under-benchmarked" |
| OCDB | 2406.04598 | Structure **and** effect metrics, real data | cite for effect-level evaluation |
| CausalArena | 2609.11897 | Unified benchmark for the foundation-model era; warns pretraining overlap inflates results | cite to justify classical methods |
| SCOPE | 2605.05568 | Relaxed sparsest-permutation; matches MEC recovery of slower baselines, scales to 10k vars | cite for the scalability story |
| DDCD | 2604.02250 | Diffusion denoising objective smooths gradients; adaptive k-hop acyclicity | cite as frontier |
| TSCD | 2606.18074 | Identifies causal order from **observational + interventional** covariance, no Gaussianity assumption | **highly relevant** — causRCA has interventions |
| Causal Discovery in Action | 2603.22620 | Chain-reaction (cascade) systems are identifiable from **blocking interventions**; finite-sample guarantees | **highly relevant** — industrial faults propagate as cascades |
| UnCLe | 2511.03168 | Dynamic causal graphs in non-linear temporal systems | cite for "the graph changes over time" |
| Target-centric industrial benchmark | 2611.17556 | Synthetic 2-level SCM; **without sensor error every non-cause is distinguishable from the direct causes** by conditioning or time order | **frames your whole pitch** — you only need the causes of the failure |
| Causal vs Correlation AI for Predictive Maintenance | 2512.01149 | 10,000 CNC machines, 3.3% failure prevalence, cost asymmetry ~50:1 | **the single best citation for the whole project** |
| Expert-aided CD of ancestral graphs | 2309.12032 | Ancestral GFlowNet; ex-post expert-knowledge aggregation | cite if you use the expert graph as a prior |
| Error-tolerant LLM-driven CD | 2306.16902 | LLM proposes, data verifies | cite for the LLM-in-the-loop discussion |
| Knowledge-informed pretrained CD | 2603.20842 | Weak priors as a middle ground | cite as frontier |
| Arrow / TabCausal / CDFM | 2605.07204 / 2605.31156 / 2607.11508 | Zero-shot CD foundation models | cite to show you know the frontier and chose not to use it |
| GUIDE | 2509.23992 | LLM adjacency + dual encoder; ~42% faster than RL-BIC/KCRL, ~117% better accuracy than NOTEARS/GraN-DAG | cite as the LLM-prior state of the art |
| CausRCA (the paper) | — | the dataset + benchmark you are building on | cite throughout |
| causaliq (Amazon/Pfaff) | — | Graph/Bayesian-network classes + knowledge integration | optional tool |

### The two most useful "you are right to do this" citations

**Target-centric CD** (arXiv:2611.17556) says the right problem is *not* "recover the whole graph":
> "Causal discovery promises to find which recorded variables drive a process target ... The graph is
> built around the target: without sensor error, every non-cause can be distinguished from the direct
> causes by conditioning on them or by time order."

That is literally the hackathon's framing: don't rebuild the machine's whole causal map, **find what
caused this failure**.

**Causal vs Correlation AI** (arXiv:2512.01149), on CNC data, with a 50:1 cost asymmetry, is your
motivation slide in one citation.

---

## 6. Pitfalls checklist

1. **Fisher-Z on booleans** → garbage. Use `chisq` / `gsq`. (causRCA: 78/92 bool.)
2. **Not resampling to a fixed grid** → the CI tests see an irregular index and the time-series
   structure is lost. Use 500 ms + ffill, matching the reference implementation.
3. **Concatenating recordings instead of majority voting** → the reference implementation reports
   concatenation performs significantly worse.
4. **Not tuning alpha** → the reference baselines are explicitly untuned. Sweep alpha and report the
   sensitivity curve (this is also what the 2026 robustness benchmarks ask for).
5. **Trusting one learner** → PC and FCI gave *identical* results in the reference benchmark, and
   multi-regime 2026 work found some methods have **higher SHD than the empty graph** on real data.
   Ensemble.
6. **Fitting a linear SEM to boolean data** → wrong model class. Use discrete CPTs / a discrete BN.
7. **Ignoring the OPC-UA timestamp caveat** → lag-based methods (PCMCI, Granger) are disadvantaged
   because "the chronological order of changes across different variables is not strictly guaranteed".
   Say so; it justifies your method choice.
8. **Reporting only SHD** → the 2016/2024/2026 evaluation literature says SHD is a poor proxy for
   effect quality. Report F1 **and** an effect-level number.
9. **Ignoring constant columns** → a variable that never changes has zero variance and breaks CI tests.
   Drop constant columns per recording (the reference implementation has `remove_constant_columns`).
10. **NaNs** → the reference implementation ffill-then-zero-fills. Match it.

---

## 7. Sources

- Spirtes, Glymour, Scheines, Heckerman. *Causation, Prediction, and Search* (2000) — PC.
- Zheng, Aragam, Ravikumar, Xing. *DAGs with NO TEARS: Continuous Optimization for Structure Learning.*
  arXiv:1803.01422
- Rolland, Perrett, Jumper, Kalousis, Kausler, Ieva, et al. *Score matching enables causal discovery of
  nonlinear additive noise models.* ICML 2022. arXiv:2203.04413
- Rolland et al. *Scalable Causal Discovery with Score Matching.* arXiv:2304.03382
- Lippephail, Sejdinovic, Janzing. *Causal Discovery with Score Matching on Additive Models with
  Arbitrary Noise.* arXiv:2304.03265
- Zheng, Zhang, Aragam, Ravikumar, Xing. *Learning Sparse Nonparametric DAGs.* arXiv:1909.13189
- Zheng et al. *On the Role of Entropy-based Loss for Learning Causal Structures with Continuous
  Optimization.* arXiv:2106.02835
- Lippephail et al. *Unsuitability of NOTEARS for Causal Graph Discovery.* arXiv:2104.05441
- Pamfil et al. *DYNOTEARS: Structure Learning from Time-Series Data.* arXiv:2002.00498
- Runge et al. *Discovering contemporaneous and lagged causal relations in autocorrelated nonlinear time
  series datasets (PCMCI+).* UAI 2020. arXiv:2003.03685
- Runge et al. *Causal discovery for time series with latent confounders (LPCMCI).* arXiv:2209.03427
* Zeng et al. *NTS-NOTEARS.* arXiv:2109.04286
- Chen et al. *DAG-GNN.* arXiv:1904.10098
- Lippephail et al. *Amortized Causal Discovery.* arXiv:2006.10833
- Lippephail et al. *Demystifying amortized causal discovery with transformers.* arXiv:2405.16924
- Rollet, Bühlmann, et al. *Learning directed acyclic graphs based on sparsest permutations.*
  arXiv:1307.0366
- Ghassami et al. *Greedy Relaxations of the Sparsest Permutation Algorithm (GRaSP).* arXiv:2206.05421
- Yue et al. *SCOPE: Relaxed Sparsest-Permutation Formulation for Causal Discovery at Scale.*
  arXiv:2605.05568
- Zheng et al. *Causal-learn: Causal Discovery in Python.* arXiv:2307.16405 ·
  https://causal-learn.readthedocs.io/en/latest/
- gCastle (Huawei Noah's Ark). https://github.com/huawei-noah/trustworthyAI/blob/master/gcastle/README.md
- tigramite. https://github.com/jakobrunge/tigramite
- Xiao et al. *DAGs with NO TEARS*; Zhu et al. *Sparsest permutation*; Teyssier & Kohler *Ordering Search*
- Mehling et al. *Enabling Joint Benchmarking of Automated Root Cause Analysis and Causal Discovery in
  Manufacturing Using the causRCA Dataset.* Procedia CIRP 139 (2026) 114–120.
  https://doi.org/10.1016/j.procir.2025.09.010 · code https://github.com/causalgraph/causRCA
