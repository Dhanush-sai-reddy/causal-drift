# CausalTwin — Datasets with Verifiable Ground Truth

Research file. Compiled 30 Nov 2026. Every download URL was tested from this machine unless marked
(unverified = plausible but not downloaded here).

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
