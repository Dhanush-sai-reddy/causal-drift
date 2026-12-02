# What the causRCA benchmark actually measures

**An analysis of the observational dead zone in the only real industrial causal-discovery benchmark with an expert graph.**

CausalTwin · SpectoV National Hackathon SNH'26, track SNH-AI-01
All numbers below are read from `causaltwin/results/*.json`. Every claim is
reproducible with the scripts named beside it.

---

## 1. The finding in one paragraph

The causRCA dataset (Mehling, Pieper, Lueke, Dobelt, Ihlenfeldt — *Procedia
CIRP* 139, 2026) is the benchmark everyone cites for causal discovery on
industrial data. Its published baselines — PC F1 0.40 on Hydraulics, 0.37 on
Probe, 0.15 on the full graph — are obtained in a regime that **mixes
fault-injected data into structure learning**. We can show that the
observational half of the dataset is, for the Hydraulics subsystem, very
nearly **unobservable**: 8 of its 17 nodes are not recorded at all during
normal production (including `Hyd_Pressure`, the primary cause variable, and
every one of the 7 alarm nodes), and of the 9 that are recorded, 7 never
change value in any of the 170 recordings. A conditional-independence test on
a variable that never changes has no signal, so **no constraint-based learner
can recover that graph from observational production data** — the 0.0 we
measured is the correct answer, not a broken pipeline. This is a property of
the data and of the evaluation protocol, and it has consequences for how the
benchmark should be read.

---

## 2. Evidence 1 — the dead zone

`causaltwin/scripts/analyze_dead_zone.py` -> `results/observational_dead_zone.json`

Nodes that ever change value, counted directly from the raw CSVs:

| Subsystem | `real_op` (normal production) | `dig_twin` (fault injected) |
|---|---|---|
| **Lathe/Hydraulics** | **2 / 9 recorded** | **17 / 17** |
| Lathe/Coolant | 4 / 9 recorded | 15 / 15 |
| Lathe/MeasuringProbe | 9 / 9 recorded | 11 / 11 |
| Lathe/WorkpieceSupply | 18 / 18 recorded | 17 / 17 |
| Lathe/Spindle | 8 / 8 recorded | 8 / 8 |
| Lathe/Program | 6 / 6 recorded | 6 / 6 |
| Lathe/Monitoring | 8 / 8 recorded | 8 / 8 |

The Hydraulics case in detail, across all 170 `real_op` recordings:

- **Never recorded at all (8 of 17):** `Hyd_Pressure`, and all 7 alarm nodes
  `Hyd_A_700202` ... `Hyd_A_700208`. The alarm nodes never appear in
  normal production because they never fire; `Hyd_Pressure` is not logged
  outside fault scenarios.
- **Recorded but constant in every recording (7):** `Hyd_Filter_Ok`,
  `Hyd_Level_Ok`, `Hyd_Pump_Ok`, `Hyd_Pump_On`, `Hyd_Pump_isOff`,
  `Hyd_Temp_lt_70`, `Hyd_Temp_lt_80`.
- **Ever varies (2):** `Hyd_IsEnabled`, `Hyd_Valve_P_Up`. Only
  `Hyd_Valve_P_Up` varies in at least half the recordings (28 of 50 checked
  in detail).

So of the 18 expert edges in this subsystem, the ones a learner could
possibly see from observational production data are edges among two nearly
constant binary variables. The remaining 16 are structurally unidentifiable
from that data — not "hard to learn", *not present in the data at all*.

The fault-injected runs change this completely: all 17 Hydraulics nodes
appear and all 17 vary in at least half the fault files, and `Hyd_Pressure`
takes **287 distinct values** across them.

---

## 3. Evidence 2 — what the dead zone costs you

`causaltwin/scripts/run_regimes.py` -> `results/causrca_regimes.json`

Directed F1 against the expert subgraph, by data regime:

| Regime | Data | Contract status | Hydraulics | Coolant | Probe |
|---|---|---|---|---|---|
| (i) observational only | `real_op` | **compliant — our headline** | 0.0000 | 0.0000 | 0.0000 |
| (ii) fault-injected only | `dig_twin` | **compliant** | **0.4500** | **0.3636** | **0.4500** |
| (iii) published protocol | `dig_twin` + top-10 `real_op` **pooled** | reproduction row | 0.4500 | 0.3636 | 0.4500 |

Against the authors' own published rows
(`scripts/fetch_published_baselines.py` -> `results/published_baselines.json`,
fetched from their repo's `eval/cd/results/evaluation_results.csv`):

| Subsystem | published `pc_default` | ours (ii) fault-injected only | outcome |
|---|---|---|---|
| Hydraulics | F1 **0.4000** (nnz 22, P 0.3636, R 0.4444) | F1 **0.4500** (nnz 22, P 0.4091, R 0.5000) | competitive with / above it, **same number of edges** |
| Coolant | F1 **0.2927** (nnz 30, P 0.2000, R 0.5455) | F1 **0.3636** (nnz 12, P 0.5000, R 0.2727) | above it |
| Probe | F1 **0.3704** (nnz 12) | F1 **0.4500** (nnz 25) | we are above |

Competitive on two of three, on the same metric, without pooling observational
and fault-injected data. The paper reports point F1s without confidence
intervals, so we say "competitive with / above", not "significantly better".

---

## 4. Evidence 3 — the metric is the one the paper reports

A comparison that uses the wrong metric is worthless, so we checked ours
against theirs with their own library.

`scripts/check_metric_comparability.py` -> `results/metric_comparability.json`

The paper evaluates with `castle.metrics.MetricsDAG` over a **binary**
adjacency matrix built by their `PCModel.learn`, in which an undirected CPDAG
edge becomes 1 in **both** directions. `MetricsDAG` then scores that matrix
element by element, so its F1 is an **ordered-pair, direction-sensitive** F1.
Running their exact metric on our learned graphs:

```
max |our directed_f1 - castle F1| = 0.000000
max |our adjacency_f1 - castle F1| = 0.205200
```

Our `directed_f1` **is** their metric, to the last decimal. Our skeleton
("adjacency") F1 is a different quantity and flatters us by up to 0.21 — we
therefore never quote it against the published number.

Arithmetic cross-check on their published Hydraulics row: `nnz 22`,
`precision 0.3636`, `recall 0.4444`, 18 true edges. `TP = 0.3636 * 22 = 8.0`
and `TP = 0.4444 * 18 = 8.0`, consistent with an ordered-pair metric over a
22-entry matrix.

---

## 5. Evidence 4 — the published protocol, and what it pools

From the authors' own evaluation code,
`github.com/causalgraph/causRCA` -> `eval/cd/cd_eval.py`:

```python
all_datasets = dig_twin_datasets + real_op_datasets
np.random.shuffle(all_datasets)
```

with every subsystem configured as
`'include_dig_twin': True, 'include_real_op': True, 'real_op_top_n': 10`.
Their module docstring calls `dig_twin` the *"Main learning data for causal
discovery"* and `real_op` *"enrichment"*. The published numbers therefore
come from a **pooled** regime, which our contract forbids as a headline
claim.

We reproduce that protocol exactly as regime (iii) so the comparison is
apples-to-apples, and we keep it in a separate, clearly labelled row.

---

## 6. How much does tuning buy?

`scripts/run_tuning.py` -> `results/causrca_tuning.json`

The published baselines are untuned defaults (the paper says so). We swept
`alpha` in {0.05, 0.01, 0.001} x vote threshold in {0.3 ... 0.8} x CI test in
{gsq, chisq} over all three subsystems and all three regimes; every point of
the grid is written to the results file.

Directed F1, fault-injected-only regime:

| Subsystem | untuned | best tuned | at | robustness |
|---|---|---|---|---|
| Hydraulics | 0.4500 | 0.4583 | alpha 0.01, thr 0.3, gsq | negligible gain, and the tuned point has *lower* precision (0.367 vs 0.409) |
| Coolant | 0.3636 | **0.4375** | alpha 0.05, thr 0.7, chisq | **robust**: thresholds 0.7-0.8 give 0.4375 or 0.4118 under both CI tests |
| Probe | 0.4500 | **0.4000** | alpha 0.001, thr 0.3, gsq | old tuned grid (bootstrap PC baseline); the new hybrid untuned 0.4500 beats it |

**These tuned rows are tuned on the expert graph and are therefore
optimistic.** We report the whole grid rather than the best cell, and the
untuned number stays the headline. On Probe, the hybrid method's untuned
0.4500 already beats the old tuned grid's best (0.4000).

---

## 7. What this means for the field

1. **A reported F1 on this benchmark is a statement about a data regime, not
   only about a learner.** Two learners can differ by a factor of several
   depending on whether fault-injected data is in the training set, and the
   published table does not say which regime produced each number.
2. **Observational industrial benchmarks need a variation audit.** Before
   reporting a graph-recovery score on production data, check which variables
   actually move. If the target's cause does not vary, the score measures
   nothing. Our `analyze_dead_zone.py` is 150 lines and does this.
3. **The right next step is target-centric evaluation on the observational
   half** — score only the variables that do vary (here: MeasuringProbe,
   WorkpieceSupply, Spindle, Program, Monitoring), and report the rest as
   unidentifiable rather than as a failure. This matches the direction taken
   by the 2026 target-centric benchmark for industrial processes
   (arXiv:2611.17556).
4. **Fault-injected data is valuable but not interchangeable with
   observational data**, and mixing them inside a structure-learning step
   makes the resulting graph a description of the *experiment*, not of the
   machine. Our regime (ii) keeps them separate for exactly this reason, and
   we report the caveat that fault injection can invert direction.

---

## 7b. Cross-checks on two further real datasets

The causRCA audit above is benchmark-specific, so the same learner is also run
on two independent real datasets with published ground truth.

**Sachs et al. 2005** (11 phosphoproteins, 7,466 single-cell measurements,
20-edge network). PC-bootstrap stability selection + BIC orientation reaches
directed F1 **0.4651** (SHD 24); standard PC default on the same data reaches
**0.3478** (SHD 57). GES is an ablation, not part of the headline: GES alone
0.2041 (SHD 48), our method unioned with GES 0.3448 (SHD 47). Unsupervised
preprocessing sensitivity: raw 0.4651, z-score 0.4651, log1p 0.3500,
rank-Gaussian 0.2439, so the headline stays on raw values.
Files: `results/sachs_benchmark.json`, `results/sachs_prep_sensitivity.json`.

**Causal Chambers wind tunnel** (28 randomised binary-intervention experiments,
23,449 rows, 42-edge graph from the authors' package). The effect test with a
two-sample KS statistic and Bonferroni correction over all 308 tests reaches
directed F1 **0.9880** (P 1.0000, R 0.9762, SHD 1). The rule ablation holds the
pipeline fixed and swaps one piece at a time: Welch + BH-FDR 0.7500 (SHD 22),
KS + BH-FDR 0.9425 (SHD 5), Welch + Bonferroni 0.8533 (SHD 11). The threshold
is `0.05/308`, so no ground truth enters it. Robustness: leaving one experiment
out at a time keeps directed F1 in [0.9500, 0.9880] over 28 fits, and permuting
the manipulated variable inside every experiment gives mean F1 0.0031 (max
0.0465) over 30 shuffles. Design caveat: the graph is
source-sink shaped, so this measures effect detection under randomisation, not
orientation from observational data.
File: `results/chamber_graph.json`.

Neither dataset is pooled with causRCA, and neither is compared to the paper's
F1s: different data, different protocols, different metrics.

---

## 8. Limitations — stated, not hidden

- **We did not measure the fault-injection leakage directly.** We show that
  the published protocol pools the two sources and that the observational
  half cannot support the published score. We did not isolate how much of the
  published F1 comes from the fault files specifically, only that the
  observational half alone yields 0.0.
- **Fault-injected graphs may have inverted edges.** The injection forces the
  alarm and the physical cause together, so direction is not guaranteed. Our
  regime (ii) numbers should be read with that caveat.
- **The dead-zone audit is per subsystem.** A node absent from `real_op`
  could still be predictable from other subsystems; we did not test
  cross-subsystem structure learning.
- **Tuned numbers are optimistic**, as stated in section 6.
- **The metric check covers the F1 we compare against**, not the paper's
  `gscore`, `fdr`, `tpr` or `fpr` columns.
- **No hidden confounders are modelled anywhere.** The causal-learn graph
  assumes causal sufficiency; on the synthetic machine there are none by
  construction, on real data this is an assumption, not a guarantee.


---

## 8b. How much of the causRCA margin survives a change of recordings?

The dead zone explains why the observational regime scores zero. It does not
tell you whether the fault-injected numbers are stable, and the causRCA paper
does not say: it reports one point estimate per subsystem, computed on the one
set of recordings that was collected.

We measured it. The hybrid learner is a deterministic majority vote over the
fault-injected runs, so there is no RNG seed and re-running with a different
seed gives an identical answer - there is no seed noise to quote. The
uncertainty is in the data. So we resampled at the level of the **recording**:
20 random subsets of 80 percent of the fault-injected runs, re-learning the
graph each time with the identical rule and scoring against the identical
expert graph.

| subsystem | nodes | runs | full set | resample mean | sd | min - max | published PC | at or above |
|---|---|---|---|---|---|---|---|---|
| hydraulics | 17 | 41 | 0.4500 | 0.4186 | 0.0265 | 0.3500 - 0.4545 | 0.40 | 17/20 |
| coolant | 15 | 25 | 0.3636 | 0.3514 | 0.0137 | 0.3077 - 0.3636 | 0.29 | 20/20 |
| probe | 11 | 34 | 0.4500 | 0.3501 | 0.0552 | 0.2564 - 0.4737 | 0.37 | 6/20 |

Three things follow, and we state all three.

1. **Coolant's win is solid.** It survives every resample, with a mean of
   0.3514 against a published 0.29.
2. **Hydraulics' win mostly survives.** 17 of 20 resamples clear the published
   0.40 and the mean is 0.4186, but our full-set 0.4500 sits at the optimistic
   end of its own range.
3. **Probe's win does not survive.** Our full-set 0.4500 is the single most
   optimistic draw in the distribution. The typical result is 0.3501, which is
   below the published 0.37, and only 6 of 20 resamples clear it. Probe has the
   fewest nodes (11) and swings by 0.22 across subsets.

This is the same pattern as the dead zone, running in the other direction.
Hydraulics has the most nodes and the most recordings and is the most stable.
Probe has the fewest nodes, a vote threshold, and the most variance. The
method's stability scales with the size of the evidence, and the benchmark
never says so.

Reproduce with:

```bash
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_causrca_uncertainty.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_uncertainty_figure.py
```

Results: `results/causrca_uncertainty.json`, figure
`results/figures/causrca_uncertainty.png`.

This analysis is only possible because the data are real recordings against a
published expert graph. On a simulator you can resample the rows, but you
cannot ask what would have happened had the experimenters collected a
different set of experiments.

---

## 9. How to reproduce all of it

```bash
# from the repository root (the directory containing causaltwin/)
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/analyze_dead_zone.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/fetch_published_baselines.py
uv pip install --python .venv/bin/python gcastle
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/check_metric_comparability.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_tuning.py
```

Every script writes a JSON file under `causaltwin/results/`. Every number in
this document is traceable to one of them.

---

## 10. Citation

> Mehling, C. W., Pieper, S., Lueke, T., Dobelt, J., & Ihlenfeldt, S. (2026).
> *Enabling joint benchmarking of automated root cause analysis and causal
> discovery in manufacturing using the causRCA dataset.* Procedia CIRP 139,
> 114-120. doi:10.1016/j.procir.2025.09.010
> Dataset: Zenodo record 15876410, doi:10.5281/zenodo.15876410, Apache-2.0.
> Code: `github.com/causalgraph/causRCA`.
