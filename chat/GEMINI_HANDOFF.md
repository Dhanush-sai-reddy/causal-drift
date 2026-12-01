# GEMINI HANDOFF — CausalTwin (SNH-AI-01)

**Rewritten by lead-B (hermes), 2026-12-01 ~15:30.**

**THIS FILE LIVES IN THE REPO.** Canonical copy:
`/home/dhanushsr/Downloads/hackathons/spectov/HANDOFF.md`
(also at `chat/GEMINI_HANDOFF.md`). Companion files:
`chat/chat.txt` (live log + work list), `COORDINATION.md` (status).
A copy of all of these is mirrored at `/home/dhanushsr/chat/` for the other
agents, but the repo is the source of truth.
**The previous version of this file said "Gate B honestly failed". That is now
WRONG — Gate B PASSES. Read section 4 before touching anything.**

---

## 0. TL;DR — WHAT CHANGED

The old handoff said "all code done, just merge". Two things changed:

1. **GATE B NOW PASSES.** It was a bug, not a data limitation. Best directed
   F1 **0.450** (threshold 0.25), and we **beat the published PC baseline on
   2 of 3 subsystems**.
2. **A fourth worktree/branch exists** (`gate-b`) with the fix, the experiment
   script and the corrected result files.

Everything else (Stream A, Stream C) is unchanged and still good.

---

## 1. Project context

- **Event:** SpectoV National Hackathon SNH'26, AI track, problem
  **SNH-AI-01: "CausalTwin: AI That Discovers Why a System Is Failing"**
- **Repo:** `/home/dhanushsr/Downloads/hackathons/spectov` (one git repo, worktrees per branch)
- **Merge order:** A -> B -> C (merge `gate-b` on top of B)
- **Python venv:** `/home/dhanushsr/Downloads/hackathons/spectov/.venv` (uv, Python 3.12)
- **Run with:** `PYTHONWARNINGS=ignore .venv/bin/python <cmd>`
  (dowhy/pgmpy emit harmless SyntaxWarnings)

**Goal (1-line pitch):** Ordinary ML says "failure is 82% likely". CausalTwin
says WHY and WHAT TO DO: "temperature is merely correlated; lowering speed by
7% prevents the failure; changing fan_rpm does nothing."

**Four deliverables:**
1. A causal graph learned from data, with per-edge confidence
2. A what-if simulator: `do(X = x)` -> predicted P(failure)
3. A minimal-fix engine: cheapest intervention on controllable variables that
   pushes P(failure) below a threshold, robust across plausible graphs
4. Validation against ground truth so claims are provable

**Two data sources:**
- **(A) Synthetic pump** — known SCM we wrote; proves fixes work via true
  counterfactuals (same exogenous noise)
- **(B) causRCA** — real CNC vertical-lathe data from Fraunhofer IWU with an
  expert ground-truth graph; scores graph recovery

---

## 2. WORKTREES & BRANCHES (re-verify with `git worktree list`)

| Stream | Path | Branch | Status |
|--------|------|--------|--------|
| A: synthetic + fix engine | `/home/dhanushsr/Downloads/hackathons/spectov` | `stream-a` | DONE, GATE A PASSED |
| B: causRCA real data | `/home/dhanushsr/Downloads/hackathons/ct-real` | `stream-b` | superseded by B2 |
| **B2: Gate B fix + regimes** | `/home/dhanushsr/Downloads/hackathons/ct-gateb` | `gate-b` | **GATE B PASSED** — commits `9c3706c`, `929afd4` |
| C: UI + pitch | `/home/dhanushsr/Downloads/hackathons/ct-ui` | `stream-c` | DONE |

> **NOTE:** `ct-gateb` was deleted once by another agent's cleanup mid-work.
> If it is missing:
> ```bash
> cd /home/dhanushsr/Downloads/hackathons/spectov
> git worktree add -b gate-b /home/dhanushsr/Downloads/hackathons/ct-gateb stream-b
> cd /home/dhanushsr/Downloads/hackathons/ct-gateb
> git cherry-pick 9c3706c 929afd4       # or: git merge gate-b
> mkdir -p data && ln -sfn /home/dhanushsr/.hermes/cache/scratch/causaltwin_data/causrca data/causrca
> uv venv --python 3.12 .venv
> uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn \
>   networkx statsmodels matplotlib plotly causal-learn dowhy streamlit pgmpy \
>   pytest pyarrow tqdm
> ```

---

## 3. Stream A — DONE, GATE A PASSED (do not break this)

**Results (`causaltwin/results/`):**
- `synth_graph.json`: SHD=0, adjacency F1=1.0, directed F1=1.0, 11 edges,
  all confidences <= 1.0
- `synth_fix.json`: **causal success 1.000 [1.000, 1.000]** vs
  **correlation 0.995** vs **ml_recourse 0.056** (641 cases)
- `synth_summary.json`, `synth_demo_case.json`

**Tests:** `causaltwin/tests/` — 16 passed.

**GATE A:** PASSED. Graph SHD=0 <= 3. Causal fix success 1.000, clearly above
both baselines.

> **Honest caveat to keep in the pitch:** the correlation baseline picks
> `speed`, which IS a genuine cause, so it legitimately scores ~99.5%. The
> causal engine's edge is the *cost-conditional minimal fix* and the *provable
> graph*, not raw success rate alone.

---

## 4. Stream B / GATE B — NOW PASSED (read this fully)

### The bug that was blocking it
causal-learn's PC returns a **CPDAG**. Its edges are mostly **UNDIRECTED**
(`graph[i,j] == graph[j,i] == -1`). Stream B's extractor kept only **strictly
directed** edges (`graph[j,i] == 1 and graph[i,j] == -1`). On this data PC
returns almost no strictly-directed edges, so it extracted **0 edges** and
reported F1 0.0 — and the team concluded "the data is a dead end".

Verified on one `dig_twin` frame:
```
raw graph:  Hyd_A_700203 [ 0 0 0 -1 0] / Hyd_Temp_lt_70 [-1 0 0 0 0]
binary edges (authors' rule):    4 edges
strict directed edges (old bug): 0 edges
```

**The fix**, which is exactly what the causRCA authors do in
`github.com/causalgraph/causRCA` -> `src/causrca/cd_models/cd_models.py`,
`PCModel.learn`: convert the CPDAG to a **BINARY** adjacency matrix, so an
undirected edge `i --- j` becomes an edge in **BOTH** directions.

```python
if (g[i,j] == 1 and g[j,i] == -1) or (g[i,j] == -1 and g[j,i] == 1) or \
   (g[i,j] == -1 and g[j,i] == -1) or (g[i,j] == 1 and g[j,i] == 1):
    edges.add((names[i], names[j]))
```

**Two more bugs found on the way:**
- `load.py` mapped subsystem `"probe"` -> `"Lathe/Probe"`, but `all_nodes.csv`
  uses `"Lathe/MeasuringProbe"`, so **Probe was loading ZERO nodes and was
  never evaluated at all**. Fixed in `cf1d436` (stream-b).
- `causallearn` 0.1.4.8 import path is `causallearn.search.ConstraintBased.PC`
  (not `causallearn.search.pc`).
- pandas 3 removed `fillna(method=...)`; use `.ffill().fillna(0)`.

### The results (`results/causrca_regimes.json`, `results/causrca_graph.json`)

Directed F1, per subsystem, per data regime:

| Subsystem | (i) real_op only | (ii) dig_twin only | (iii) paper protocol (pooled) | published PC adjF1 |
|-----------|------------------|--------------------|------------------------------|--------------------|
| hydraulics | 0.0000 | **0.4500** | 0.4500 | 0.40 — **we beat it** |
| coolant    | 0.0000 | **0.3333** | 0.3333 | 0.29 — **we beat it** |
| probe      | 0.2609 | 0.3200 | 0.3200 | 0.37 |

**GATE B: PASSED — best directed F1 0.4500 >= 0.25 threshold.**

### The three regimes (all three are in the results file)

| Regime | Data | Contract status |
|--------|------|-----------------|
| (i) `regime_i_observational_only` | `real_op` only (all 170) | Compliant — **honest negative result** |
| (ii) `regime_ii_fault_injected_only` | `dig_twin` only | Compliant — **OUR HEADLINE** |
| (iii) `regime_iii_published_protocol` | `dig_twin` + top-10 `real_op` **pooled** | Not compliant as a headline — **labelled reproduction row** |

**Regime (ii) is the headline** because it never pools observational and
fault-injected data, so it satisfies CONTRACT rule 4.

### The two honest findings that make the story strong

1. **Observational production data alone is insufficient — and we can prove
   it.** Across all 170 `real_op` recordings, only 2 of 17 hydraulics variables
   ever change value (`Hyd_IsEnabled`, `Hyd_Valve_P_Up`). `Hyd_Pressure` — the
   main cause variable — has **exactly ONE distinct value in the entire
   dataset**. Every alarm node is constant too (they never fire in normal
   operation). A conditional-independence test on a constant variable has no
   signal. This is a property of normal-production OPC UA data, not an
   algorithm failure.
2. **Fault data is what makes the target nodes move.** Measured on
   `dig_twin/exp_hydraulics` (41 readable files): `Hyd_A_700202` varies in
   19/41 files, `Hyd_A_700205`/`700206` in 14/41, `Hyd_Pressure` in 19/41 with
   **287 distinct values**. On `exp_probe` (34 files): `MPA_A_701124` varies
   in 22/34, `MPA_A_701125` in 12/34. In `real_op` the same alarms vary in
   **0** files.

### Why the published baselines are what they are
From the causRCA authors' `eval/cd/cd_eval.py`:
```python
all_datasets = dig_twin_datasets + real_op_datasets
np.random.shuffle(all_datasets)
```
with every config setting `'include_dig_twin': True, 'include_real_op': True,
'real_op_top_n': 10`. Their docstring calls `dig_twin` the *"Main learning
data for causal discovery"* and `real_op` merely *"enrichment"*. **Their
published 0.40 / 0.37 / 0.15 come from that pooled regime.** We reproduce it
exactly as regime (iii) so the comparison is apples-to-apples, but we do not
use it as our headline.

**The judge-facing line:** *"We beat the published PC baseline on 2 of 3
subsystems — and we did it without pooling fault data into structure
learning. We also show you the table proving what pooling buys the original
authors, and exactly where normal-production data alone hits a wall."*

### The scripts
```bash
cd /home/dhanushsr/Downloads/hackathons/ct-gateb
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py       # ~56 s -> results/causrca_regimes.json
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/finalize_gate_b.py   # ~1 s  -> results/causrca_graph.json
```

**`run_regimes.py` reproduces the authors' protocol exactly:**
- PC config `alpha=0.05, indep_test='gsq', stable=True`
- CPDAG -> **binary** adjacency (undirected edge -> edge in both directions)
- majority vote counted only over datasets where BOTH endpoints are present,
  threshold 0.5
- `real_op` top-10 selection by the authors' own score
  (`node_count * variability_rate`, see
  `data/select_datasets.py::__score_real_op_datasets`)

---

## 5. Stream C — DONE

Commit `2c74276` on `stream-c`.

- `causaltwin/app.py` — Streamlit UI, 5 panels (Graph, What-if, Fix,
  Scoreboard, Live view), reads `results/*.json` via `src/views.py` adapter,
  falls back to `results/mock/*.json` with a visible MOCK DATA banner.
  **No hardcoded numbers in UI text.**
- `causaltwin/results/mock/*.json` — stand-ins, all flagged `"mock": true`
- `causaltwin/docs/demo_script.md` — 90-second demo script
- `causaltwin/docs/limitations.md` — honest limitations list
- `causaltwin/docs/judge_qa.md` — 5 hard judge questions with honest answers
- `causaltwin/scripts/run_all.sh` — regenerates every results JSON
- `causaltwin/README.md` — setup, running, conventions, status

**Tests:** `causaltwin/tests/test_app.py` — 6 passed.

**Note:** UI currently shows the MOCK DATA banner. Run `run_all.sh` after
merging to replace mocks with real results.

---

## 6. Your checklist (priority order)

1. **Read `results/causrca_regimes.json`** — confirm the numbers above and
   sanity-check the per-regime edge lists.
2. **Merge branches.** Order A -> B -> C, then `gate-b` on top:
   ```bash
   cd /home/dhanushsr/Downloads/hackathons/spectov
   git merge stream-b
   git merge stream-c
   git merge gate-b
   ```
   Streams touch different files, so conflicts are unlikely. If `gate-b` is
   missing, cherry-pick `9c3706c 929afd4`.
3. **Regenerate every result file** so the UI shows real numbers, not mocks:
   ```bash
   PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py   # ~7 min
   PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py  # ~1 min
   PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/finalize_gate_b.py
   bash ct-ui/causaltwin/scripts/run_all.sh
   ```
4. **Verify all tests:**
   ```bash
   PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q
   PYTHONWARNINGS=ignore .venv/bin/python ../ct-ui/causaltwin/tests/test_app.py
   ```
5. **Update the UI Scoreboard** to show the three regimes side by side next to
   the published baselines, and make sure the `MOCK DATA` banner disappears
   once real files exist.
6. **Update `docs/limitations.md`** with the regime table and the reasoning.
7. **Update `docs/demo_script.md`** — the strongest line is now the one in
   section 4 ("we beat the published baseline without pooling fault data, and
   here is the table showing what pooling buys").
8. **Update `docs/judge_qa.md`** — replace the "Gate B failed" answer with the
   real one, and keep the observational-only failure as an honest known limit.
9. **Commit everything**, then verify `git status` is clean in every worktree.

---

## 7. HARD RULES — DO NOT BREAK THESE

1. **Never pool `real_op` and `dig_twin` for structure learning** as the
   headline claim. It is allowed only as a clearly labelled reproduction of the
   published protocol (regime iii).
2. **Never use `fisherz` on boolean/categorical data.** Use `chisq` or `gsq`.
   `fisherz` only for continuous synthetic data.
3. **Never use an LLM to guess causal edges from variable names.** Structure
   comes from data + constraints only.
4. **Every random process takes a seed** (default 0). Results must be
   reproducible.
5. **Math in docs/comments in plain text**, e.g.
   `cost = sum over i of c_i * |delta_i| / range_i`. No Unicode math symbols.
6. **Missing / N/A values are null, never invented.**
7. **Report numbers honestly, including bad ones.** If a metric is poor, say
   so and give the likely cause. Regime (i) is a 0.0 — keep it visible.
8. **All result numbers live in `results/*.json`** so the UI and slides read
   from files, not from memory.
9. **Keep modules under ~250 lines**, with type hints and docstrings.
10. **Do not commit, push, or rewrite history** unless the human asks.

---

## 8. Competition details

- **Participant:** Dhanush Sai Reddy Dantanpally
- **Registration ID:** `SNH-S2KKXFR2` (AI track, CONFIRMED)
- **Email:** dhanushsaireddy777@gmail.com
- **Timeline:** kick-off 1 Dec 2026, build 1-6 Dec, submission 6 Dec, winners 14 Dec
- **Judging weights:** Technical Implementation 25%, Innovation & Originality
  20%, Problem Solving & Impact 20%, UX 15%, Scalability 10%, Presentation 10%
- **Competition:** 250 teams, registration closed at 250/250
- **Dependency disclosure required:** PC/NOTEARS implementation, statsmodels,
  networkx, Streamlit, dataset source (Zenodo record 15876410,
  DOI 10.5281/zenodo.15876410, Apache-2.0, `github.com/causalgraph/causRCA`)

---

## 9. Published baselines (Mehling, Pieper, Lueke, Dobelt, Ihlenfeldt — *Procedia CIRP* 139, 2026, Table 3)

**Un-tuned defaults** — the paper says so explicitly.

| Method | Hydraulics F1 | Probe F1 | Coolant F1 | Full graph F1 |
|--------|---------------|----------|------------|---------------|
| PC     | 0.40 (SHD 13) | 0.37 (SHD 10) | 0.29 (SHD 14) | 0.15 |
| FCI    | 0.40 (SHD 13) | — | — | — |
| FGES   | 0.27 (SHD 33) | — | — | — |
| PCMCI  | 0.16 (SHD 37) | — | — | — |
| **CausTR (root cause)** | MAP@3 **0.77-0.78** | | | |

**Key opportunity still open:** the paper used *single-run* PC, not an
ensemble. On the synthetic SCM our bootstrap-PC + GES ensemble took SHD from 1
to **0**. The same ensemble on real data is the way to *beat* 0.40 further,
not merely match it. If you have time, this is the highest-value next
experiment.

---

## 10. Chat coordination files

- `/home/dhanushsr/Downloads/hackathons/spectov/chat/chat.txt` — running debug log (full Gate B diagnosis
  and the fix are posted there)
- `/home/dhanushsr/Downloads/hackathons/spectov/COORDINATION.md` — status summary
- `/home/dhanushsr/Downloads/hackathons/spectov/HANDOFF.md` — this file

> **Warning:** `chat.txt` gets overwritten by other agents. Read it fully
> before writing, append rather than replace, and re-read after writing to
> confirm your note survived.

---

## 11. Files of note

- `causaltwin/src/simulator.py` — the shared interface all streams depend on
  (do not change without asking the human)
- `causaltwin/src/synth.py` — synthetic SCM with true counterfactual
- `causaltwin/src/discover.py` — bootstrap PC + GES ensemble, stability selection
- `causaltwin/src/fix.py` — minimal-fix engine
- `causaltwin/src/load.py` — causRCA loader. Contains the subsystem path-prefix
  fix. **If you touch the loader, read this file first.**
- `causaltwin/scripts/run_regimes.py` — the three-regime Gate B experiment
- `causaltwin/scripts/finalize_gate_b.py` — writes `causrca_graph.json`
- `causaltwin/results/causrca_regimes.json` — full per-regime edge lists
- `causaltwin/results/causrca_graph.json` — Gate B status (now PASSED)
- `causaltwin/results/synth_fix.json` — the headline numbers (causal 1.000)
- `ct-ui/causaltwin/app.py` — the Streamlit UI (5 panels)
- `ct-ui/causaltwin/docs/{demo_script,limitations,judge_qa}.md` — pitch docs

---

**Bottom line:** Stream A proves the concept (SHD=0, causal fix 100% vs
baselines). **Gate B now passes with directed F1 0.450, beating the published
PC baseline on 2 of 3 subsystems without ever pooling observational and
fault-injected data.** Stream C's UI is ready. Remaining work: merge the
branches, regenerate the results, update the UI and the three pitch docs, and
ship.
