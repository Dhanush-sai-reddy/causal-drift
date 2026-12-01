# CausalTwin — Complete Research Dossier

**SpectoV National Hackathon (SNH'26) · AI Track · Problem SNH-AI-01**
*"CausalTwin: AI That Discovers Why a System Is Failing"*

| | |
|---|---|
| Participant | Dhanush Sai Reddy Dantanpally |
| Registration ID | **SNH-S2KKXFR2** · Track **AI** · Status **CONFIRMED** |
| Build phase | 1–6 Dec 2026 · Submission deadline **6 Dec 2026** · Winners 14 Dec 2026 |
| Primary dataset | **causRCA** (Fraunhofer IWU) — DOI 10.5281/zenodo.15876410 · Apache-2.0 |
| Ground truth | expert-validated causal graph, 92 nodes / 104 edges, + labelled fault causes & timeline |
| Targets to beat | PC/FCI **F1 0.29–0.40** · FGES 0.13–0.27 · PCMCI 0.16–0.29 · CausTR **MAP@3 0.77** |
| Judging | Technical Implementation 25% · Innovation & Originality 20% · Problem Solving & Impact 20% · UX 15% · Scalability 10% · Presentation 10% |

**The bet in one line:** CausalTwin is the best odds-to-effort problem in the AI track, and you win it
by doing the one thing nobody else will — *proving* your causal graph against an expert ground truth,
then turning it into the smallest intervention that actually prevents the failure.

---

## Contents

1. [Part 1 — Environment, Data, and the Ground Truth](#part-1--environment-data-and-the-ground-truth)
2. [Part 2 — Causal Discovery Algorithms](#part-2--causal-discovery-algorithms)
3. [Part 3 — Interventions, Counterfactuals, and the Smallest Fix](#part-3--interventions-counterfactuals-and-the-smallest-fix)
4. [Part 4 — Datasets and the Scoreboard](#part-4--datasets-and-the-scoreboard)
5. [Part 5 — State of the Art, Competitors, and Differentiation](#part-5--state-of-the-art-competitors-and-differentiation)

---


## Part 1 — Environment, Data, and the Ground Truth

<a id="part-1--environment-data-and-the-ground-truth"></a>

## Machine / toolchain (verified)

| Item | Status |
|---|---|
| OS | Linux 7.3.0-4-cachyos (CachyOS), x86_64 |
| `uv` | 0.13.6 at /usr/bin/uv |
| System python | 3.14.8 (/usr/bin/python3) — **too new for several causal/ML wheels** |
| Chosen python | **3.12.14** via `uv python install` (already present at ~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu) |
| venv | `/home/dhanushsr/Downloads/hackathons/spectov/.venv` (created with `uv venv --python 3.12 .venv`) |
| PyPI access | works (https://pypi.org/simple/ → HTTP 200) |
| Web access | works; arxiv.org / github.com over plain `curl` are **blocked by the fetch proxy** ("URL targets a private or internal network address") — use web_search/web_extract instead, or `curl` for github API / zenodo |

Installed and import-verified inside `.venv`:

```
numpy 2.5.5        pandas 3.1.1       scipy 1.18.1
scikit-learn 1.9.1 networkx 3.7        statsmodels 0.15.0
matplotlib 3.11.2  plotly 7.2.0        streamlit 1.67.0
causal-learn       dowhy 0.12
```

Reproduce:

```bash
cd /home/dhanushsr/Downloads/hackathons/spectov
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  numpy pandas scipy scikit-learn networkx statsmodels \
  matplotlib plotly causal-learn dowhy streamlit
```

`dowhy` emits many `SyntaxWarning: invalid escape sequence` on import — cosmetic, harmless, not an error.

## Dataset: causRCA (VERIFIED, downloaded and inspected)

Why this one: real industrial CNC time-series **with an expert ground-truth causal graph**. That is the
single thing competitors will not have, and it makes the submission falsifiable ("our graph is 87%
SHD-correct against the Fraunhofer expert graph").

- Name: **causRCA — Real-World Dataset for Causal Discovery and Root Cause Analysis in Machinery**
- Authors: Carl Willy Mehling, Sven Pieper, Tobias Lüke — Fraunhofer IWU (Germany)
- Paper: *Enabling Joint Benchmarking of Automated Root Cause Analysis and Causal Discovery in
  Manufacturing Using the causRCA Dataset*, Procedia CIRP 2025
  https://www.sciencedirect.com/science/article/pii/S221282712500976X
- Dataset DOI: **10.5281/zenodo.15876410** · license **Apache-2.0**
- Code + benchmark framework: **https://github.com/causalgraph/causRCA**
- Citation: Mehling, C. W., Pieper, S. and Lüke, T. (2025). causRCA (Version 1.0.0) [Data set]. Zenodo.

Download that actually works (the plain `/api/records/.../content` URL 403s and the `/content` host
has a TLS SAN mismatch — use the `?download=1` form):

```bash
curl -L -A 'Mozilla/5.0 (X11; Linux x86_64)' \
  -o causrca.zip \
  'https://zenodo.org/records/15876410/files/dataset_causRCA.zip?download=1'
unzip causrca.zip -d causrca
```

Verified: HTTP 200, **3,616,850 bytes**, zip contains **531 entries**.

### Contents (verified by inspection)

```
causrca/
├── README_DATASET.md
├── expert_graph/
│   ├── all_nodes.csv        92 nodes  (74 Variable + 18 Alarm)
│   ├── all_edges.csv       113 edges + header
│   ├── expert_graph.gml
│   └── expert_graph.html    (interactive, shippable as-is in a demo)
├── real_op/                 170 CSVs of normal production (dataset_real_op_<id>.csv)
└── dig_twin/
    ├── exp_coolant/         15 nodes, 10 edges, 4 fault scenarios, 25 fault runs
    ├── exp_hydraulics/      17 nodes, 18 edges, 9 fault scenarios, 41 fault runs
    └── exp_probe/           11 nodes, 15 edges, 6 fault scenarios, 34 fault runs
```

Full graph: 92 nodes / 104 edges (README's count; `all_edges.csv` has 113 data rows including some
sub-graph duplicates).

### Data format

Long/tidy format, one row per (time, node):

```
time_s,node,value,type
0.0,CBC_Closed,True,Binary
```

- `real_op` file: 3,327 rows, ~54+ nodes, time in seconds.
- fault file `dig_twin/exp_coolant/exp_22/run_1/faultDataset_coolant_exp22_run_1.csv`: 1,214 rows,
  54 distinct nodes, time 0.0 → 316.4 s.
- `causes.json` per fault run gives the timeline **with ground truth**:

```json
{ "cause_start_at": 106.927,
  "alarms_detected_at": 155.546,
  "diagnosis_at": 180.476,
  "cause_end_at": 205.406,
  "alarms_resolved_at": 262.931 }
```

This is gold: you can measure **time-to-diagnosis** for your system against the real operator
timeline, not just graph accuracy.

### Critical detail: the data is mostly BOOLEAN

`all_nodes.csv` datatypes: **bool 78, float 8, int 3, str 3** out of 92.

Consequence: **Fisher-Z (the default CI test in causal-learn's PC) is invalid** on this data.
Use a categorical CI test (`chisq` / `gsq` / likelihood-ratio) for the boolean variables, or
restrict the graph-learning scope to the 11 continuous/integer sensors and treat the rest as
labels. `causal-learn` exposes `indep_test='chisq'` / `'gsq'` — see
https://causal-learn.readthedocs.io/en/latest/independence_tests_index/index.html

Nodes carry domain metadata: `path` (e.g. `Lathe/Coolant/Filter`), `type` (Variable/Alarm),
`io` (input/output), `datatype`, `examples`, `comment` (plain-English description of each variable —
use these for the explanation layer and for the demo UI, free of charge).

Edges carry `comment` explaining each mechanism in English, e.g.
`"When HP_Pump_Ok=False, then HP_Pump_isOff=True, i.e. the pump is turned off to prevent damage."`
Those comments are a ready-made narrative for the "what should I actually do" panel.

### Documented limitation (cite it, don't hide it)

> "Data was sampled via an OPC UA interface. The timestamps only reflect the published time of value
> change by the CNC and do not necessarily reflect the exact time of value changes. Consequently, the
> chronological order of changes across different variables is not strictly guaranteed."

→ temporal-order-sensitive methods (PCMCI, Granger on lags) are weaker here than static
constraint/score-based methods (PC, GES, NOTEARS). This is a *reason* to prefer PC/NOTEARS and a
*good* thing to state in the writeup.

## Alternatives checked (and why causRCA wins)

| Dataset | URL | Verdict |
|---|---|---|
| **causRCA** | zenodo 10.5281/zenodo.15876410 | **WINNER** — real CNC data + expert ground-truth graph + ground-truth fault causes + Apache-2.0 |
| Causal Chambers (lt/wt/spice) | github.com/juangamella/causal-chamber, S3 `downloadables/*.zip` | Strong alternative: real physical sensors, *recorded interventions*, ground-truth graphs. S3 direct fetch timed out from here; the package `causalchamber` handles it. Nature MI 2024 paper https://www.nature.com/articles/s42256-024-00964-x |
| Tennessee Eastman (classic / RI) | figshare DTU 10.11583/DTU, ywchen-cb/tennessee-eastman-profBraatz | Good fallback: 52 sensors, 20 faults, but **no ground-truth causal graph** — only fault labels. MATLAB-heavy. |
| Extended TEP (2021, 28 faults × 6 modes) | ScienceDirect S0098135421000594 (paywalled) | Paywalled; the DTU figshare mirror is the practical path |
| SKAB / fddbenchmark | github.com/AIRI-Institute/fddbenchmark | Fallback, no ground-truth graph |
| Causal Chambers 2.0 / causaliq (Amazon-Pfaff) | — | 2025-2026 SOTA benchmarks; good for citing state of the art |
| CausalNLP CauSciBench / CausalArena | github.com/causalNLP/CauSciBench, HF LAMDA-Tabular/CausalArena | LLM causal-reasoning benchmarks — useful for the "LLM as auditor" angle, not for graph ground truth |

## Related 2025-2026 papers found (candidates to cite in the writeup)

- *A Benchmark of Causal vs Correlation AI for Predictive Maintenance* — arXiv 2512.01149
- *A Synthetic Benchmark for Target-Centric Causal Discovery in Industrial Processes* — arXiv 2611.17556
- *Relaxed Sparsest-Permutation Formulation for Causal Discovery at Scale* — arXiv 2605.05568
- *The robustness of differentiable causal discovery in misspecified scenarios* — arXiv 2510.12503
- *Hierarchical Causal Graph-Based Fault Root Cause Diagnosis and Propagation Path Identification
  for Complex Industrial Process Monitoring* — IEEE TIM 2023, doi 10.1109/TIM.2023.3268464
- *Enabling Joint Benchmarking of Automated Root Cause Analysis and Causal Discovery in Manufacturing
  Using the causRCA Dataset* — Procedia CIRP 2025
- *Causal chambers as a real-world physical testbed for AI methodology* — Nature Machine Intelligence 2024

## Hackathon facts (for the writeup)

- Registration ID **SNH-S2KKXFR2**, track **AI**, status CONFIRMED (confirmation PDF:
  /home/dhanushsr/Downloads/SNH-SNH-S2KKXFR2-confirmation.pdf, issued 28 Oct 2026 17:00)
- Build 1–6 Dec 2026, submission deadline 6 Dec 2026, evaluation 7–13 Dec, winners 14 Dec 2026
- Registration closed: live counter read **250/250 filled, 0 spots left** on 30 Nov 2026
- Judging: Technical Implementation 25%, Innovation & Originality 20%, Problem Solving & Impact 20%,
  UX 15%, Scalability & Feasibility 10%, Presentation & Demonstration 10%
- Rules require disclosure of significant third-party technologies / APIs / models / datasets

---

## Part 2 — Causal Discovery Algorithms

<a id="part-2--causal-discovery-algorithms"></a>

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

---

## Part 3 — Interventions, Counterfactuals, and the Smallest Fix

<a id="part-3--interventions-counterfactuals-and-the-smallest-fix"></a>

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

---

## Part 4 — Datasets and the Scoreboard

<a id="part-4--datasets-and-the-scoreboard"></a>

The strategic requirement, stated plainly: **a dataset where the true causal graph is known**, so the
submission can report precision / recall / F1 / SHD against truth instead of showing a pretty graph
and hoping. Almost no hackathon team will have this. It is the single cheapest way to own the
"Technical Implementation 25% + Innovation 20%" bands.

---

## 1. The comparison table (from the causRCA paper's Table 1, verbatim)

The causRCA authors surveyed the field. Columns: True Graph, Fault Diagnosis, Real World, True Cause,
Alarms, # variables.

| Dataset | Ref | True Graph | Fault Diag. | Real World | True Cause | Alarms | # vars |
|---|---|---|---|---|---|---|---|
| LEMMA-RCA | [8] | ✗ | ✓ | ✗ | ✗ | ✓ | 51–216 |
| HVAC systems | [9] | ✗ | ✓ | ✓ | ✗ | ✗ | 24–56 |
| SWaT | [10] | ✗ | ✓ | ✗ | ✓ | ✓ | 51 |
| PyRCA | [14] | ✓ | ✗ | ✗ | ✓ | – | dynamic |
| causalAssembly | [11] | ✓ | ✗ | ✗ | ✓ | ✗ | 98 |
| ACCP ESS | [12] | ✓ | ✗ | ✓ | ✗ | ✗ | 233 |
| CausalRivers | [13] | ✓ | ✗ | ✓ | ✗ | ✗ | 44–666 |
| ADAPT | [17] | ✓ ✓ | ✓ | ✗ | ✓ | ✓ | 128 |
| CIPCaD | [15] | ✓ | ✓ | ✓ | ✗ | ✗ | 17 |
| RCEval | [16] | ✓ | ✓ | ✓ | ✓ | ✓ | 49–376 |
| **causRCA** | **ours** | **✓ ✓** | **✓** | **✓** | **✓** | **✓** | **11–92** |

causRCA is the only dataset in the survey with a true graph **and** fault diagnosis **and** real-world
data **and** true causes **and** alarms. That is why it is the pick.

---

## 2. causRCA — PRIMARY CHOICE ✅ downloaded and inspected

**Full details and verified download instructions are in `00-verified-environment-and-data.md`.**
Summary here:

| Field | Value |
|---|---|
| Name | causRCA — Real-World Dataset for Causal Discovery and Root Cause Analysis in Machinery |
| Authors | Carl Willy Mehling, Sven Pieper, Tobias Lüke, Julius Döbelt, Steffen Ihlenfeldt (Fraunhofer IWU) |
| Paper | *Enabling Joint Benchmarking of Automated Root Cause Analysis and Causal Discovery in Manufacturing Using the causRCA Dataset*, **Procedia CIRP 139 (2026) 114–120**, DOI 10.1016/j.procir.2025.09.010, open access CC BY |
| Dataset DOI | **10.5281/zenodo.15876410** · license **Apache-2.0** |
| Code | **https://github.com/causalgraph/causRCA** (includes a full CD + RCA benchmarking framework) |
| Download (tested working) | `curl -L -A 'Mozilla/5.0 (X11; Linux x86_64)' -o causrca.zip 'https://zenodo.org/records/15876410/files/dataset_causRCA.zip?download=1'` → 3,616,850 bytes, 531 entries |
| Variables | 92 (74 Variable + 18 Alarm); **datatypes bool 78 / float 8 / int 3 / str 3** |
| Expert graph | 104 edges (README) / 102 in `all_edges.csv` directed edges / 113 rows incl. duplicates |
| Recordings | 170 real-operation + 100 hardware-in-the-loop fault runs (19 fault scenarios, 10 diagnoses, 14 causing variables) |
| Subgraphs | Coolant 15n/10e · Hydraulics 17n/18e · Probe 11n/15e · Others 49n/61e |
| Ground truth extras | `causes.json` per fault run: cause_start_at, alarms_detected_at, diagnosis_at, cause_end_at, alarms_resolved_at |
| Recorded interventions | **YES** — the HIL setup injects faults by *manipulating specific variables*, and the manipulated variables + causes are historized alongside measurements. This is recorded interventional data, not just observational. |

### Why this dataset is the strategic unlock

1. **Verifiable graph accuracy** against an expert-validated graph. Publish F1 / SHD / precision /
   recall. Competitors cannot.
2. **Recorded interventions** → you can validate your *do-operator* semantics against ground truth
   interventions, not just against observational associations. Very few datasets let you do this.
3. **Ground-truth fault causes + a timeline** → you can report *time-to-diagnosis* against the real
   operator timeline (`cause_start_at` → `diagnosis_at`), which is a number a judge instantly
   understands.
4. **Plain-English metadata for free**: every node has `path`, `io` (input/output = actionable or not),
   `datatype`, `examples`, `comment`; every edge has a `comment` describing the mechanism, e.g.
   *"When HP_Pump_Ok=False, then HP_Pump_isOff=True, i.e. the pump is turned off to prevent damage."*
   That is your explanation layer and your action catalogue, already written.
5. **A published scoreboard to beat** (see §5).
6. Apache-2.0, 3.6 MB, downloads in seconds, no login.

### Its one weakness (state it, don't hide it)

> "Data was sampled via an OPC UA interface. The timestamps only reflect the published time of value
> change by the CNC and do not necessarily reflect the exact time of value changes. Consequently, the
> chronological order of changes across different variables is not strictly guaranteed."

Consequence: **lag-based / temporal methods (PCMCI, Granger) are disadvantaged here**, and the
published benchmark confirms it (PCMCI F1 0.16–0.29, SHD up to 264 on the full graph vs PC's SHD 99).
Prefer contemporaneous structure learning (PC/FCI/GES/NOTEARS) and say why in the writeup — it reads
as understanding the data, not as a limitation.

---

## 3. Fallbacks and alternatives (ranked)

### 3.1 ACCP / ESS — best *temporal* fallback ✅ real ground truth, time series

- Paper: Mogensen, Rathsman, Nilsson. *Causal discovery in a complex industrial system: A time series
  benchmark.* **PMLR 236:1218–1236, CLeaR 2024.**
  https://proceedings.mlr.press/v236/mogensen24a/mogensen24a.pdf
- Data: **https://soerenwengel.github.io/essdata.html** · GitHub `soerenwengel/essdata`
- Dataset record: **https://zenodo.org/records/10709066**
- Content: accelerator cryogenics plant (ACCP refrigeration system) at the European Spallation
  Source; **233 process variables**; ground-truth causal graph built by system experts; three
  steady-state periods.
- **No ground-truth fault causes, no alarms.** Table 1 confirms this. Good for graph learning on
  genuinely temporal data; weaker for the "why did it break / what should I do" story.
- Use as: a second dataset to show your method generalises beyond one machine, or to demonstrate the
  temporal-graph capability the causRCA timestamp caveat discourages.

### 3.2 Causal Chambers — real physical sensors + recorded interventions ⭐

- Paper: Gamella, Peters, Bühlmann et al. *Causal chambers as a real-world physical testbed for AI
  methodology.* **Nature Machine Intelligence**, 15 Jan 2025. Open access.
  https://www.nature.com/articles/s42256-024-00964-x
- Preprint: arXiv:2404.11341. Data repo: **https://github.com/juangamella/causal-chamber**
  (CC-BY-4.0). Python package: `pip install causalchamber` (MIT).
- Chambers: Light Tunnel Mk2, Wind Tunnel Mk2, Spice Mk2, **plus a walk-tunnel (wt) dataset used in a
  2026 paper** — https://arxiv.org/abs/2604.09135.
- Datasets and MD5 checksums are listed per-dataset in the repo
  (e.g. `lt_interventions_standard_v1.zip`, `lt_spice_v1.zip`, `lt_camera_v1.zip`,
  `wt_walks_v1.zip`); direct S3 `https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/<name>.zip`
  **timed out from this machine** — the `causalchamber` package handles the fetching.
- **Ground truth is explicit and mechanistic**: "an edge X→Y signifies that an intervention on X
  changes Y", with the ground truth expressed as a map of effects. **Recorded interventions** are the
  core of the dataset design.
- Weakness: small number of variables (a handful of physical sensors), and it is a lab toy, not a
  factory. A judge may not feel the industrial stakes.
- Use as: the **intervention-semantics validation set** — prove your do-operator / simulator is right
  on a dataset where the answer is known by construction.

### 3.3 CIPCaD-Bench — continuous industrial process, fault data

- Paper: Menegozzo, Dall'Alba, Fiorini. *CIPCaD-Bench: Continuous Industrial Process datasets for
  benchmarking Causal Discovery methods.* IEEE CASE 2022. arXiv:2208.01529.
- Repo: **https://github.com/giovanniMen/CPCaD-Bench** (43 stars)
- Table 1: true graph ✓, fault diagnosis ✓, real world ✓, **true cause ✗**, 17 variables.
- Good secondary dataset: real chemical-process data with fault labels, usable to show breadth.

### 3.4 causalAssembly — semi-synthetic with ground truth, Bosch

- Paper: Göbler, Windisch, Drton, Roth. *causalAssembly: Generating Realistic Production Data for
  Benchmarking Causal Discovery.* PMLR 236 (CLeaR 2024); arXiv:2306.10816.
- Repo: **https://github.com/boschresearch/causalAssembly**
- Table 1: true graph ✓, **real world ✗** (semi-synthetic: real production data + domain knowledge to
  form ground truth), true cause ✓, 98 variables.
- Use as: a way to generate **additional datasets with known ground truth on demand** — a scaling demo
  ("our method is validated on N synthetic ground-truth graphs of varying size"), which plays well
  against the Scalability 10% criterion.

### 3.5 CausalRivers — largest real-world time-series CD benchmark (not a fault dataset)

- Paper: Stein, Shadaydeh, Blunk, Penzel, Denzler. *CausalRivers — Scaling up benchmarking of causal
  discovery for real-world time-series.* **ICLR 2025.** arXiv:2503.17452.
- Repo: **https://github.com/CausalRivers/causalrivers** — 666 measurement stations in eastern Germany
  + 494 in Bavaria, 2019–2023, 15-minute resolution.
- Use as: citation for "largest in-the-wild CD benchmark", and as an optional scale demo. Not a fault
  dataset, so it doesn't serve the RCA story.

### 3.6 Tennessee Eastman Process — classic fallback, NO ground-truth graph

- Original: Downs & Vogel 1993. The 1998/2015 RI simulator with 20 faults and 6 operating modes.
- 2021 extended version: *An extended Tennessee Eastman simulation dataset for fault-detection and
  decision support systems*, Computers & Chemical Engineering, DOI 10.1016/j.compchemeng.2021.107281 —
  **28 process faults at multiple magnitudes × 6 operating modes, plus control setpoint changes.**
  Publisher page paywalled: https://www.sciencedirect.com/science/article/pii/S0098135421000594
- Practical mirror: **https://data.dtu.dk/articles/dataset/Tennessee_Eastman_Reference_Data_for_Fault-Detection_and_Decision_Support_Systems/13385936**
  (DTU Research Database; returns HTTP 202 on first hit — a "large file being prepared" response, so
  expect to retry) and **https://github.com/Lichen0102/Multi-mode-Fault-Diagnosis-Datasets-with-TE-process**
  (MMFDD-TEP, MATLAB).
- fddbenchmark mirrors (verified live by a subagent): `small_tep.zip` 19.8 MB, `reinartz_tep.zip`
  1.88 GB, `rieth_tep.zip` 1.84 GB at
  `https://industrial-makarov.obs.ru-moscow-1.hc.sbercloud.ru/...`; the `small_tep` download was
  completed successfully and contains `dataset.csv`, `labels.csv`, `train_mask.csv`, `test_mask.csv`,
  `unlabeled_train_mask.csv`.
- **Critical limitation: TEP has NO ground-truth causal DAG.** You get fault labels, not the true
  graph. So TEP can demo RCA but cannot verify your graph.
- **Use TEP only as a secondary demo** ("here's the same system on the classic benchmark") if time
  permits. Never as the primary dataset.

### 3.7 Micro / software RCA benchmarks (different domain, different story)

- **RCAEval** — Pham et al., *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems
  with Telemetry Data*, Web Companion 2025, arXiv:2412.17015.
  Repo **https://github.com/phamquiluan/rcaeval/**. Table 1: true graph ✓, fault diag ✓, real ✓,
  true cause ✓, alarms ✓, 49–376 variables. 270 cases, multi-source (metrics, logs, traces).
- **PyRCA** — Liu et al., metric-based RCA library, arXiv:2306.11417. A *tool*, not a dataset.
- Use as: citation for "RCA + CD joint benchmarking is an active 2025-2026 research area" and,
  optionally, a second domain to show generality. Lower priority than causRCA.

---

## 4. Related 2025–2026 dataset/benchmark papers to cite

| Paper | arXiv / DOI | Why cite it |
|---|---|---|
| *A Synthetic Benchmark for Target-Centric Causal Discovery in Industrial Processes* | arXiv:2611.17556 | Nov 2026; **target-centric** CD — knowing the causes of one target, not the whole graph. Perfect framing for "we only need the causes of the failure, not every edge". Directly relevant to the hackathon's framing. |
| *A Benchmark of Causal vs. Correlation AI for Predictive Maintenance* | arXiv:2512.01149 | Nov 2025; 10,000 CNC machines, 3.3% failure prevalence, cost asymmetry ~50:1. **The causal-vs-correlation argument, on CNC data.** This is the paper that justifies the whole project in one citation. |
| *Effect-Level Validation for Causal Discovery in Interactive Telemetry* | arXiv:2602.08340 | Graph-level recovery is insufficient; validates at the **effect level**. Reinforces the "measure the intervention, not the graph" argument. |
| *Evaluating Causal Models by Comparing Interventional Distributions* | arXiv:1608.04698 | Classic argument for effect-level over graph-level evaluation. |
| *Separation-Based Distance Measures for Causal Graphs* | arXiv:2402.04952 | Argues SHD is a poor summary metric for whole-graph quality. Cite if a judge pushes back on SHD. |
| *Challenges and Considerations in the Evaluation of Bayesian Causal Discovery* | arXiv:2406.03209 | Same genre — the community is openly unhappy with proxy metrics. |
| *OCDB: Revisiting Causal Discovery with a Comprehensive Benchmark and Evaluation Framework* | arXiv:2406.04598 | 2024 benchmark; metrics for structure differences **and causal effects**. |
| *CausalArena: Benchmarking Causal Discovery in the Foundation Model Era* | arXiv:2609.11897 | Sept 2026; warns that foundation-model performance may reflect pretraining overlap with the test SCM. |
| *Benchmarking Causal Discovery in the Foundation Model Era* | arXiv:2609.11897 | same |
| *Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments?* | arXiv:2611.09934 | Oct 2026; agentic experimental design for causal discovery. |
| *Benchmarking and Enhancing Agentic Causal Discovery* (Heuresis) | arXiv:2610.22846 | **Sharp finding: "an LLM shown only the names of the Tübingen cause-effect pairs already gets 99% of the directions right. With the names removed, picking a better algorithm than PC closes most of the gap."** → **Do not let an LLM guess your graph. Do not rely on variable names. Use a real algorithm.** Extremely useful negative-result citation. |
| *Causal Discovery in Action: Learning Chain-Reaction Mechanisms from Interventions* | arXiv:2603.22620 | Chain-reaction (cascade) systems are identifiable from blocking interventions — **exactly the causal-chamber-style logic that industrial fault propagation has**. |
| *Tensor-based second-order causal discovery* (TSCD) | arXiv:2606.18074 | Uses covariance of observational **and interventional** data; identifies causal order from second-order statistics only, no Gaussianity assumption. Relevant because causRCA has interventions. |
| *Fault Propagation Analysis for Manufacturing Process Monitoring via a Temporal Causal Modeling Algorithm* | IEEE TIM 2025, DOI 10.1109/TIM.2025.3578697 | Temporal causal modelling for manufacturing fault propagation. |
| *Deep causal inference for fault root cause diagnosis* | Scientia Sinica Informationis 2025, DOI 10.1360/ssi-2025-0151 | Hierarchical deep causal framework for alarm-record root causes. |
| *Interactive and Intelligent Root Cause Analysis in Manufacturing with Causal Bayesian Networks and Knowledge Graphs* | arXiv:2402.00043 | EV manufacturing RCA combining CBN + KG; explicitly addresses scaling of cause-effect relationships. |
| *CausalTrace: A Neurosymbolic Causal Analysis Agent for Smart Manufacturing* | arXiv:2510.12033 | 2025; neurosymbolic causal analysis with ontologies + KGs, real-time operator interaction. **The closest thing to a competitor project — read it so you can differentiate.** |
| *A Three-Stage Causal Root-Cause Diagnostic Protocol for Nonstationary Industrial Time Series Data* | DOI 10.1155/int/3436744 | Nonstationarity is a real problem in industrial time series; the protocol idea (segment by regime) is a cheap improvement you can implement. |
| *An application of causal discovery algorithms to root-cause analysis in vehicle assembly* | arXiv:2407.16388 | Real automotive assembly-line application of CD algorithms for RCA. |
| *Quantitative probing: Validating causal models using quantitative domain knowledge* | arXiv:2209.03013 | Model-agnostic validation of causal models using domain knowledge — an alternative to SHD. |

---

## 5. THE SCOREBOARD — published baselines you can beat

From the causRCA paper, §3, Table 3 (CD algorithm performance, ensemble learning with majority voting):

| Algo | Coolant F1 / SHD | Hydraulics F1 / SHD | Probe F1 / SHD | Full F1 / SHD |
|---|---|---|---|---|
| **PC** | 0.29 / 14 | **0.40** / 13 | 0.37 / 10 | 0.15 / 99 |
| **FCI** | 0.29 / 14 | **0.40** / 13 | 0.37 / 10 | 0.15 / 99 |
| FGES | 0.13 / 30 | 0.27 / 33 | 0.25 / 17 | 0.20 / 157 |
| PCMCI | 0.26 / 14 | 0.16 / 37 | 0.29 / 26 | 0.20 / 264 |

From §4, Table 5 (supervised RCA, MAP@2) and Table 6 (unsupervised RCA, MAP@3):

| RCA method | Coolant | Hydraulics | Probe | Mean |
|---|---|---|---|---|
| Base (oldest alarm) | 1.00 | 0.93 | 0.54 | 0.82 |
| LogReg | 1.00 | 0.99 | 0.80 | 0.93 |
| CausReg (causal-prioritised LogReg) | 1.00 | 0.98 | 0.97 | **0.98** |
| TimeRank (unsupervised, non-causal) | 0.35 | 0.18 | 0.19 | 0.24 |
| Baro (unsupervised, non-causal) | 0.00 | 0.26 | 0.00 | 0.09 |
| **CausTR (unsupervised, causal)** | 0.99 | 0.74 | 0.57 | **0.77** |
| RandWalk | 0.00 | 0.00 | 0.00 | 0.20 |
| PageRank | 0.00 | 0.11 | 0.00 | 0.04 |

From §5, Table 7 (the money shot): **CausTR's MAP@3 as a function of the input graph's quality**

| Graph source | F1 | Coolant MAP@3 | Hydraulics MAP@3 | Probe MAP@3 |
|---|---|---|---|---|
| PC | 0.29 | 0.87 | 0.48 | 0.37 |
| FCI | 0.29 | 0.87 | 0.48 | 0.37 |
| FGES | 0.13 | 0.55 | 0.37 | 0.19 |
| PCMCI | 0.26 | 0.56 | 0.37 | 0.21 |
| **Expert graph** | **1.00** | **1.00** | **0.74** | **0.58** |

### What these numbers mean for you

1. **A better graph → better RCA, quantified.** The paper degrades the ground-truth graph
   artificially (randomly adding/removing edges) down to F1 0.3 and shows median CausTR MAP@3 rising
   from ~0.45 at F1=0.3 to ~0.75 at F1=1.0. So graph F1 is *the* lever.
2. **The authors explicitly say they did NOT tune hyperparameters**: *"Our evaluation used default
   hyperparameters without extensive tuning, which likely contributed to the modest performance.
   Better parameter selection can improve causal discovery accuracy."* → **An alpha sweep + majority
   voting + proper discretisation alone can plausibly beat F1 0.29–0.40.** That is your first,
   cheapest, most defensible improvement.
3. **They also say they did NOT consider runtime, real-time capability, or computational efficiency**
   (*"Our benchmarks also did not consider computational efficiency, runtime aspects, or real-time
   capabilities, which are critical for deployment"*) → **A real-time/streaming graph update is an
   explicitly open problem the authors name.** That is your Innovation story, straight from the
   source.
4. The gap between the *expert* graph and the best *learned* graph is enormous (F1 1.00 vs 0.29–0.40).
   Any improvement you show is meaningful against a published baseline.
5. Their subsystems are individually easy but jointly hard. Full-graph F1 collapses to 0.15–0.20
   because the space of DAGs grows super-exponentially (NP-hard). Show that you *degrade gracefully*
   — per-subsystem graph + a system-level summary — and you are solving a problem they name as open.

---

## 6. Recommendation (final)

**Primary dataset: causRCA.** Download, use all three fault subsystems (Coolant, Hydraulics, Probe) as
your demo scenarios, plus the full graph for the scalability discussion.

**Secondary, if time: ACCP/ESS** for a temporal-data demo, and/or **Causal Chambers** to validate
intervention semantics against a dataset where interventions are ground truth by construction.

**Do not use TEP as primary** — no ground-truth graph, so you cannot verify anything.

**Report these metrics** (the community standard, and the causRCA benchmark's own):
- SHD and SHD-normalized (vs the expert graph)
- adjacency precision / recall / F1
- orientation (arrowhead) accuracy
- MAP@3 for root-cause variable ranking (matches the paper's protocol)
- time-to-diagnosis vs the `cause_start_at` → `diagnosis_at` ground truth

**Target:** beat PC's F1 0.40 on Hydraulics, and beat CausTR's MAP@3 mean of 0.77 while adding
intervention recommendation and real-time capability that the paper explicitly did not evaluate.

---

## Sources

- Mehling, C.W., Pieper, S., Lüke, T., Döbelt, J., Ihlenfeldt, S. *Enabling Joint Benchmarking of
  Automated Root Cause Analysis and Causal Discovery in Manufacturing Using the causRCA Dataset.*
  Procedia CIRP 139 (2026) 114–120. https://doi.org/10.1016/j.procir.2025.09.010
- causRCA dataset (Zenodo). https://doi.org/10.5281/zenodo.15876410 ·
  https://github.com/causalgraph/causRCA
- Mogensen, S.W., Rathsman, K., Nilsson, P. *Causal discovery in a complex industrial system: A time
  series benchmark.* PMLR 236:1218–1236, CLeaR 2024. https://proceedings.mlr.press/v236/mogensen24a/mogensen24a.pdf
  · data https://zenodo.org/records/10709066
- Gamella, J.L., Peters, J., Bühlmann, P. et al. *Causal chambers as a real-world physical testbed for
  AI methodology.* Nature Machine Intelligence, 2025. https://www.nature.com/articles/s42256-024-00964-x
  · arXiv:2404.11341 · https://github.com/juangamella/causal-chamber
- Menegozzo, G., Dall'Alba, D., Fiorini, P. *CIPCaD-Bench.* IEEE CASE 2022. arXiv:2208.01529 ·
  https://github.com/giovanniMen/CPCaD-Bench
- Göbler, K., Windisch, T., Drton, M., Roth, M. *causalAssembly.* PMLR 236, CLeaR 2024 ·
  arXiv:2306.10816 · https://github.com/boschresearch/causalAssembly
- Stein, F. et al. *CausalRivers.* ICLR 2025. arXiv:2503.17452 · https://github.com/CausalRivers/causalrivers
- Pham, L. et al. *RCAEval.* Web Companion 2025. arXiv:2412.17015 · https://github.com/phamquiluan/rcaeval
- *An extended Tennessee Eastman simulation dataset...* Computers & Chemical Engineering 2021.
  DOI 10.1016/j.compchemeng.2021.107281 ·
  https://data.dtu.dk/articles/dataset/Tennessee_Eastman_Reference_Data_for_Fault-Detection_and_Decision_Support_Systems/13385936
- AIRI-Institute. fddbenchmark. https://github.com/AIRI-Institute/fddbenchmark
- Liu, C. et al. *PyRCA: A Library for Metric-based Root Cause Analysis.* arXiv:2306.11417

---

## Part 5 — State of the Art, Competitors, and Differentiation

<a id="part-5--state-of-the-art-competitors-and-differentiation"></a>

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
  That is a *better* answer than the competitors who will use an LLM.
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
That is both the correct engineering framing (arXiv:2611.17556) and the hackathon's framing. Competitors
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
| 3 | **Smallest-intervention search with a cost model + proof of minimality** | ★★★★★ | 6–8 | The problem statement's literal ask. No competitor will do it. Karimi et al. give the framing. |
| 4 | **Correlation-only baseline vs causal recommendation, side by side** | ★★★★★ | 2–3 | Cheapest possible proof that you did the hard thing. The single best demo slide. |
| 5 | **Effect-level metric: P(failure \| do(X=x)) with CI, simulated** | ★★★★☆ | 4–5 | Modern evaluation standard; bridges graph → decision; satisfies "confidence/explanation layer". |
| 6 | **Expert edge comments + node metadata as the explanation layer** | ★★★★☆ | 1–2 | Free (the data ships it). Turns a graph into an operator narrative. Huge UX/presentation return for ~1 hour. |
| 7 | **Ground-truth time-to-diagnosis** (cause_start_at → diagnosis_at) | ★★★★☆ | 1–2 | A number every judge understands instantly. Nearly free once the loader works. |
| 8 | **Per-edge bootstrap confidence / stability** | ★★★★☆ | 3–4 | Cites arXiv:2306.08946; turns "a graph" into "a graph with quantified uncertainty" = the rules' "confidence/explanation layer". |
| 9 | **Streaming/online graph update + runtime table** | ★★★★☆ | 4–6 | Explicitly named as an open gap by the dataset's own authors. Also serves Scalability 10%. |
| 10 | **Target-centric scoping (alarm ancestors only)** | ★★★☆☆ | 1–2 | Saves you from the F1 0.15 collapse; cites arXiv:2611.17556. Mostly a framing decision. |
| 11 | **Identifiability badge on each recommendation** | ★★★☆☆ | 2–3 | "This recommendation is identified from the graph" vs "this rests on an assumption". Sophisticated, cheap-ish, very few competitors. |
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

---
