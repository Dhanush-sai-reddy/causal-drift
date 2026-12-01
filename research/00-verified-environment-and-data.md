# CausalTwin (SNH-AI-01) — Verified Environment & Data Notes

Parent-agent notes. Everything here was checked on the actual machine on 30 Nov 2026, not inferred.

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
