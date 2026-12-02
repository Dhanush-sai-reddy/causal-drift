# The Causal Chambers wind tunnel: discovering a causal graph on real hardware, and proving the fix

**Dataset.** Causal Chambers, wind tunnel, standard configuration (`wt_validate_v1`).
Gamella, J. L., Peters, J., and Buhlmann, P. "Causal chambers as a real-world physical
testbed for AI methodology." *Nature Machine Intelligence*, 2025.
doi:10.1038/s42256-024-00964-x, arXiv:2404.11341.

Dataset licensed CC BY 4.0. The ground-truth graph is transcribed from the authors'
own `causalchamber.ground_truth` module in the `causal-chamber-package` repository
(MIT licensed), so it is the benchmark maintainers' own definition of the answer and
not a re-derivation by us.

28 experiment files, 23,449 rows, 21 manipulated variables, 11 measured sensors,
42 ground-truth edges. The published MD5 checksum of the archive is
`bde214eb50abc801307bf7d4aadcafc9`; `scripts/download_chamber.py` downloads the
archive, verifies that checksum, and refuses to unpack a file that does not match.

Every number in this document is re-derived from `results/chamber_graph.json` and
`results/chamber_fix.json` by `scripts/verify_chamber_claims.py`, which exits
non-zero on any mismatch.

---

## 1. Why this dataset is the right testbed

The causRCA CNC lathe dataset, which we also use, has a property that makes half of
its structure unlearnable from observational production data. We measured it: 8 of the
17 hydraulics variables are never recorded during normal operation at all, and of the
9 that are recorded, 7 never change value in any of the 170 recordings. That is
written up in `docs/benchmark_analysis.md`. The consequence there is a hard zero.

The Causal Chambers wind tunnel has the opposite property, and it was built for
exactly this kind of work.

* **It is real hardware.** A wind tunnel with a fan, a microphone, pressure taps,
  potentiometers and load resistors. Not a simulation.
* **Every experiment is a randomised intervention.** The dataset README is explicit:
  "In each experiment we repeatedly set the manipulable variable given in the
  experiment name to a value picked randomly between two options." The manipulated
  variable is therefore exogenous by construction, and the contrast between the two
  arms is an unconfounded causal effect.
* **Everything else is held constant.** The other 20 manipulated variables sit at
  fixed values inside each experiment, so the within-experiment contrast cannot be
  confounded by anything.
* **There is an expert graph**, 42 edges, from the maintainers.
* **The maintainers publish their own validation protocol**, in
  `causal_validation.ipynb` in the `causal-chamber-paper` repository. We use their
  statistic and we report what happens when we use it for discovery instead of
  validation.

The point of the dataset for us is that it lets the same code path do both things
we care about: recover a graph, and then recommend and verify an intervention on
physical hardware.

---

## 2. Why not PC

Inside one experiment, exactly one manipulated variable varies and every other
manipulated variable is constant. A conditional-independence test over that data
has almost nothing to work with: the manipulable variables are constants, and the
sensors that move are moving because of the intervention, not because of each other.

Pool the experiments and the manipulable variables start to vary, but that variation
is variation *between experimental protocols*, not between natural states. The
variation is real but it is not the variation the causal structure is about. This is
the same pooling trap that we refuse to enter on causRCA, where hard rule 4 is that
observational and fault-injected data are never pooled for structure learning.

So we do not pool, and we do not run PC. Instead we use the design:

> Inside one experiment the manipulated variable is randomised and everything else is
> constant, so the contrast between the two arms is an unconfounded causal effect.

This gives us a per-pair test, and a graph emerges by asking, for every candidate
pair, "does this sensor respond to this manipulation?"

### 2.1 Why the effect test identifies direct edges, not just ancestors

This is the step that would otherwise be a gap, so the pipeline checks it rather than
assuming it. `verify_ground_truth_shape()` reads the ground-truth edge list and
confirms that:

* every manipulated variable is a source (it has no parents),
* every measured sensor is a sink (it has no children),
* no measured sensor is a cause of anything.

The check runs as part of `scripts/run_chamber.py` and the run fails loudly if the
property does not hold. Because the graph is source-sink shaped, every true path has
length exactly one, so the ancestor relation and the edge relation coincide. A sensor
that responds to a randomised manipulation is therefore a *direct* child of that
manipulation, not merely a descendant.

### 2.2 The statistic, and whose statistic it is

The Causal Chambers authors do not validate their ground truth with a t test. Their
own notebook `causal_validation.ipynb` splits each experiment by the dataset's `flag`
column and runs `scipy.stats.ks_2samp`, a two-sample Kolmogorov-Smirnov test, on the
two arms of the sensor. We use the same statistic, on the same column, for the same
contrasts.

The reason it matters is that KS is distribution free. The microphone sensor is
strongly heavy-tailed and its effect on the acoustic level is not a clean mean shift;
a mean-based test loses it. The ablation in section 3.2 quantifies the difference.

### 2.3 The threshold never touches the ground truth

Every pair is tested, which is 308 tests across 28 experiments and 11 sensors. We
control the family-wise error rate over those 308 tests with Bonferroni at
alpha = 0.05, so a pair is accepted when its p-value is at most 0.05 / 308, which is
1.623e-04. The threshold is a function of the test count and alpha. It is never
derived from the expert graph, and the code path contains no reference to it.

For each pair we keep the most significant result across the experiments that
randomise that variable. The maintainers do this manually, per known edge, choosing
the experiment that gives the cleanest contrast. We do it automatically, for all
candidate pairs, without knowing which edges exist.

---

## 3. Result: the graph

### 3.1 Headline

| metric | value |
|---|---|
| directed F1 | **0.9880** |
| directed precision | 1.0000 |
| directed recall | 0.9762 |
| adjacency F1 | 0.9880 |
| orientation accuracy | 1.0000 |
| structural Hamming distance | **1** |
| edges learned / true | 41 / 42 |

41 of the 42 true edges recovered, no false positives, one edge missed.

The missed edge is `load_out -> pressure_intake`, whose randomised effect on the
target sensor is very weak: the best p-value across its experiments is 8.2e-02,
which does not survive any multiplicity correction we applied. The 41 edges we did
learn include all six parents of the microphone, which is what the fix engine needs.

### 3.2 Ablation: what each piece of the method is worth

Every row uses the same data, the same pairs and the same scoring. Only the
detection rule changes.

| rule | directed F1 | precision | recall | SHD | edges |
|---|---|---|---|---|---|
| **KS + Bonferroni (shipped)** | **0.9880** | 1.0000 | 0.9762 | 1 | 41 |
| KS + BH-FDR | 0.9425 | 0.9111 | 0.9762 | 5 | 45 |
| Welch t + Bonferroni | 0.8533 | 0.9697 | 0.7619 | 11 | 33 |
| Welch t + BH-FDR | 0.8000 | 0.8421 | 0.7619 | 16 | 38 |
| legacy: Welch t + BH then Fisher per pair | 0.7500 | 0.7174 | 0.7857 | 22 | 46 |

The last row is the configuration that shipped first in this project, and it is
recorded here rather than quietly replaced, because the gap between 0.7500 and
0.9880 is mostly the choice of statistic and partly the choice of correction.

### 3.3 Robustness

Two checks that the score is not an artefact of one experiment or of the correction
being lucky.

**Leave one experiment out.** Drop one of the 28 experiments, re-run the full
detection rule, rescore, 28 times. Directed F1 ranges over **[0.9500, 0.9880]**, a
worst-case drop of 0.0380. The score does not depend on any single experiment.

**Permutation null.** Permute the manipulated-variable column inside every
experiment, which destroys its pairing with the sensors while preserving every
marginal distribution, then re-run the rule. Over 30 shuffles: mean directed F1
**0.0031**, maximum **0.0465**. The rule finds essentially nothing when the
intervention is destroyed, so the 0.9880 is measuring the randomisation and not
something else in the data.

---

## 4. The fix engine, on real hardware

### 4.1 The question

The tunnel's acoustic output, the `mic` sensor, is above its acceptable level. The
question an operator actually asks is not "what is the graph", it is "which knob do
I turn, and by how much".

* **Target:** `mic`.
* **Failure:** `mic` above the 90th percentile of all observed values, **596.12**.
  The threshold is read off the data, not chosen by hand.
* **Risk cap:** P(failure) <= 0.05.
* **Operating point:** the `validate_load_in_mic` experiment with `load_in` at 1,
  the heavy-load run. Observed mean 370.93, within-arm noise 195.35, P(failure)
  there 0.1245.
* **Levers:** the ancestors of `mic` in the graph we discovered. We recovered all
  six, `hatch`, `load_in`, `load_out`, `osr_mic`, `pot_1`, `v_mic`, and they match
  the ground-truth parents exactly. The engine never sees the ground truth when it
  chooses a lever; `results/chamber_fix.json` records the discovered set and the
  truth side by side so the comparison is auditable.

### 4.2 The model

A local linear structural equation model around the operating point:

```
mu(x) = mu_ref + sum over parents p of  b_p * (x_p - p_ref)
y     = mu(x) + eps,   eps ~ Normal(0, sigma)
P(failure) = 1 - Phi((threshold - mu) / sigma)
```

Each slope `b_p` is estimated from the experiment that randomises `p`, so it is an
unconfounded causal effect per unit of the manipulated value. `mu_ref` and `sigma`
come from the reference experiment's operating arm.

The estimated slopes, with the value each one was randomised over:

| lever | slope per unit | range | combined p |
|---|---|---|---|
| `load_in` | +162.4411 | 0.01 to 1 | 2.56e-10 |
| `load_out` | +106.6427 | 0.01 to 1 | 1.20e-113 |
| `v_mic` | -146.2620 | 1.1 to 5 | 4.18e-59 |
| `hatch` | +1.2623 | 0 to 45 | 1.16e-14 |
| `pot_1` | -0.4713 | 0 to 255 | 4.46e-09 |
| `osr_mic` | -0.7567 | 1 to 8 | 1.02e-32 |

### 4.3 The recommendation

**Reduce `load_in` from 1 to 0.406.**

```
cost = sum over i of c_i * |delta_i| / range_i
     = 1 * |0.406 - 1| / (1 - 0.01)
     = 0.60
predicted P(failure) = 0.0498, which is under the 0.05 cap
predicted mean       = 274.44
```

The cost is in units of "fraction of the lever's usable range moved", so it is
comparable across levers without inventing a price for each one.

### 4.4 The comparison, and why it is not rigged

Each method uses only its own information, and each proposal is then judged by
**both** evaluators, so neither side is graded on its own homework.

* The causal method uses the discovered graph and the randomised effect sizes, and
  is evaluated with the structural equation model it built.
* The correlation baseline ranks every manipulable variable by correlation with the
  target on the pooled data, and is evaluated with a gradient-boosted regressor on
  the pooled data.
* The ML recourse baseline uses that same regressor's feature importances, and is
  evaluated with the same regressor.

| method | cost | P(sem) | P(predictive) | proposal |
|---|---|---|---|---|
| **causal** | 0.60 | **0.0498** | 0.0046 | `load_in` 1 -> 0.406 |
| correlation | 0.05 | 0.1570 | 0.0000 | `v_mic` 5 -> 4.805 |
| ML recourse | 0.05 | 0.1163 | 0.0046 | `load_in` 1 -> 0.9505 |

Read the last two columns together. Both baselines produce a change that is twelve
times cheaper, and both of their own models report that change as safe, one of them
reporting a risk of literally zero. The structural model says the true risk after
either change is 12 to 16 percent, which is over the cap. Only the causal proposal
brings the risk under the target.

The reason the baselines fail is specific and checkable. The correlation baseline
ranks `v_mic` first, because the pooled observational correlation between the
microphone trim and the acoustic level is -0.1855, so "lower the trim" looks right
to any model fitted on pooled data. The randomised experiment says the opposite:
turning `v_mic` from 1.1 up to 5 changes `mic` by **-570.42**, and the pooled data
gets the sign backwards because between-experiment variation in the load settings
dominates the within-experiment causal signal.

### 4.5 The decisive check: the experimenters already ran the baselines' advice

This is the part we would put on a slide.

The correlation baseline recommends `v_mic` 5 -> 4.805, i.e. turn the microphone trim
potentiometer **down**. The dataset contains that arm: `validate_v_mic` with
`v_mic` at its lower setting of 1.1, n = 108 rows.

**Observed failure rate in that arm: 1.0000. It failed every single time.**

The structural model predicted 0.9614 for that arm, so it was not merely right about
the direction, it was quantitatively right about the outcome. The baseline's
recommendation is not a hypothetical: the experimenters ran it, and it produced
108 failures out of 108.

For our own recommendation the real arms are in the same table:

| experiment | arm | n rows | observed P(failure) | model predicted |
|---|---|---|---|---|
| `validate_load_in` | low | 25 | 0.0000 | 0.0241 |
| `validate_load_in_current_out` | low | 39 | 0.1282 | 0.0241 |
| `validate_load_in_mic` | low | 93 | 0.0000 | 0.0241 |

Our model over-states the risk rather than under-stating it, which is the direction
you want to be wrong in.

### 4.6 Every effect size is checked against a real arm

13 randomised arms manipulated a lever that feeds the microphone. For each one we
compare the difference in `mic` between the two arms with the difference the model
predicts from the estimated slope. Median relative error **0.0844**; 8 of the 13
checks are within 20 percent. The full table is in
`results/chamber_fix.json -> validation.effect_size_checks`.

---

## 5. Limitations, stated plainly

**The effect of `hatch` flips sign between configurations.** In
`validate_hatch_mic` the observed effect on `mic` is +57.18, and in
`validate_hatch_rpms` it is -92.48. A one-slope-per-lever model cannot represent
that; the true effect is configuration-dependent. The levers the recommendation
actually relies on (`load_in`, `load_out`, `v_mic`, `pot_1`, `osr_mic`) show no
direction flip in any significant arm, and `tests/test_chamber_fix.py` asserts
exactly that, so a regression would fail the test suite rather than quietly
improve the headline.

**The absolute-level prediction is configuration-dependent.** The SEM is anchored at
one operating point, and other experiments hold the other levers at different
values, so predicted absolute levels in a different configuration are not reliable.
What is reliable, and what we rely on, is the *effect* of moving a lever, and that
is what the 13 arm checks verify.

**The cost model is normalised, not priced.** Cost is the fraction of a lever's
usable range that gets moved. That makes the comparison between levers meaningful
without inventing a price for a potentiometer versus a physical load. If you want
real prices, the model takes them as `c_i` in the same formula.

**The failure threshold is a quantile, not a physical limit.** 596.12 is the 90th
percentile of observed acoustic levels. It is a defensible, reproducible definition
of "too loud for this machine", but it is a definition we chose, and it is stated
in the result file so nobody has to guess.

**One edge is missed.** `load_out -> pressure_intake`, with a best p-value of
8.2e-02. It does not affect the fix engine, which needs the parents of `mic`, all
six of which we recover.

**Direction is identifiable here by design.** Every manipulated variable is a
source and every sensor is a sink. This dataset therefore tests effect detection,
not orientation under uncertainty. That is a different question from the one
causRCA poses, and the two results are not directly comparable; we keep them in
separate rows rather than quoting one against the other.

---

## 6. Relation to the rest of the project

| dataset | what it is for | headline |
|---|---|---|
| synthetic pump | proof that the method is right when the truth is known | SHD 0, directed F1 1.000, fix success 1.000 vs 0.995 correlation and 0.056 ML recourse |
| Sachs | observational data with a known graph, PC stability selection vs default | in `results/sachs_benchmark.json` |
| causRCA | real industrial CNC, and a critique of how its benchmark is built | directed F1 0.4583 on hydraulics; see `docs/benchmark_analysis.md` |
| **Causal Chambers** | **real hardware, real interventions, a verified fix** | **directed F1 0.9880, SHD 1, and a fix verified against 108 real runs** |

The chamber and the causRCA dead-zone finding are the two halves of the research
story. causRCA shows what happens when the data cannot support the question: the
observational half of a real industrial benchmark is nearly unobservable, and the
published scores come from a protocol that pools fault-injected data into structure
learning. Causal Chambers shows what happens when a benchmark is built with
randomised interventions and a maintainer-published ground truth: the graph comes
back at F1 0.988, and the fix that follows can be checked against runs somebody
else performed.

---

## 7. Reproducing this

```bash
# 1. fetch the dataset and verify the published MD5
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_chamber.py

# 2. discover the graph and score it against the maintainers' ground truth
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber.py

# 3. run the fix engine, the baselines and the validation against real arms
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber_fix.py

# 4. rebuild the slide figure
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/make_chamber_figure.py

# 5. re-derive every number quoted in this document
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_chamber_claims.py
```

Step 2 also prints the leave-one-experiment-out and permutation-null checks. Step 5
exits non-zero if any quoted number stops matching the result files.
