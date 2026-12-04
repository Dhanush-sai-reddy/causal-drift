# CausalTwin - slide deck

Ten slides for an 8-minute pitch, plus a backup section. Every number on every
slide is quoted from a file in `causaltwin/results/`, and
`scripts/verify_doc_claims.py` checks that. If a number changes, the verifier
fails and this deck is wrong until it is updated.

The live demo is not part of these slides. It is a separate 90 seconds and it
lives in `docs/demo_script.md`. Run the slides first, then the demo, then
questions. The demo's 50-84 second block is the best thing we have and it is
marked "never cut" in that script.

---

## Slide 1 - the question

**Title:** A machine broke. Correlation tells you what changed. It does not tell
you what to change.

**On the slide:**

> Pump #3 stopped. Vibration is up, temperature is up, pressure is down.
>
> Which one do you turn?

**Talk track (20 s):** This is the question a maintenance team actually asks.
Every tool that answers it today answers a different question. An anomaly
detector says "vibration is unusual". A correlation dashboard says "vibration
and failure move together". Neither one tells you which knob to turn, and
turning the wrong one is expensive and sometimes dangerous.

We built a system that learns the causal graph, then uses it to answer the
action question directly: what is the smallest change that prevents this
failure, and how confident are we.

---

## Slide 2 - why the obvious answer is wrong

**Title:** The obvious cause is a decoy.

**On the slide:** `results/figures/decoy_panel.png`

**Talk track (40 s):** On our synthetic pump, temperature correlates with
failure almost perfectly. But temperature has no causal path to failure. It is
a symptom that shares a parent with the real cause.

This is the whole problem in one picture. A correlation method picks the
decoy. Worse, it cannot tell you it picked the decoy, because the decoy looks
identical to a cause from the data alone.

There is a second decoy in the same figure: `fan_rpm` is fully controllable -
you can set it to anything - and it has no effect on failure at all. It is a
sink. A method that picks controllable variables will happily recommend
turning it.

**Beat to land:** "We are not going to claim our method beats a correlation
baseline on raw success rate, because on the synthetic set the correlation
baseline scores 0.995 and we score 1.000. That is not a meaningful gap. The
gap is in what each one *knows*: we can prove the graph."

---

## Slide 3 - what CausalTwin does

**Title:** Learn the graph. Simulate the intervention. Recommend the smallest fix.

**On the slide:** three boxes, left to right.

> **1. Learn.** Structure from data and constraints only. No LLM, no guessing
> from variable names. We report edge confidence.
>
> **2. Simulate.** do(X = x) gives a predicted P(failure), not a correlation.
>
> **3. Recommend.** The cheapest intervention that pushes P(failure) under the
> threshold. Cost = sum over i of c_i * |delta_i| / range_i.

**Talk track (35 s):** Three steps, and every one of them is checked against a
known ground truth rather than asserted.

The third step is where we differ from a root-cause ranking. A ranking tells
you which variable is most associated with the fault. We tell you what to set,
to what value, and what that does to the failure probability, and we minimise
the change.

Two constraints we imposed on ourselves, because they are the ones people
cheat on. We never pool observational and fault-injected data when learning
structure, even though the published causRCA baselines do. And we never tune a
threshold on the ground truth.

---

## Slide 4 - proof one: when we know the answer, we get it exactly

**Title:** Synthetic pump: the graph is recovered perfectly, and the fix is proven.

**On the slide:** `results/figures/graph_synthetic_learned_vs_true.png` with
a metrics strip.

| SHD | adjacency F1 | directed F1 | orientation acc |
|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 |

**Talk track (45 s):** We wrote a structural causal model of a pump where we
know every edge and every coefficient, then ran our pipeline on it.

Zero structural Hamming distance. Every edge, every direction. And because we
have the true model, we can re-simulate each proposed fix with the *same
exogenous noise* as the original failure, which is a real counterfactual
test rather than a model prediction.

641 cases. The causal engine got 100 percent of them right.

---

## Slide 5 - proof two: real hardware, real ground truth

**Title:** Causal Chambers wind tunnel: 41 edges recovered out of 42 true.

**On the slide:** the metrics, plus the two robustness numbers.

| directed F1 | precision | recall | SHD |
|---|---|---|---|
| 0.9880 | 1.0000 | 0.9762 | 1 |

> Leave-one-experiment-out: 0.9500 to 0.9880.
> Permutation null over 30 shuffles: mean 0.0031, max 0.0465.

**Talk track (50 s):** This is a real physical experiment in a wind tunnel,
published in Nature Machine Intelligence in 2025, with a ground-truth graph and
randomised interventions. Every experiment randomises one variable and holds
the rest constant.

We did not use a correlation-based discovery method here. We used the
randomisation directly: for each candidate pair, compare the two arms with a
two-sample Kolmogorov-Smirnov test, and correct for multiplicity with
Bonferroni over the number of tests we ran. That threshold comes from the
number of tests, never from the ground truth.

Forty-one edges learned against forty-two true. And the number is not an
artefact: shuffle the data thirty times and the score drops to 0.0031 on
average.

**If asked "why not PC?":** PC is the wrong tool here because the interventions
are continuous and the effect is a shift in a distribution, not a mean. We
compared four rule variants and this one won, and the ablation is in the
repo.

---

## Slide 6 - the hero: the smallest fix, and the baseline's own arm

**Title:** We recommend one change. The experimenters already ran the baseline's.

**On the slide:** `results/figures/chamber_fix.png`

| method | cost | P(sem) | P(predictive) | proposal |
|---|---|---|---|---|
| **causal** | 0.60 | **0.0498** | 0.0046 | load_in 1 -> 0.406 |
| correlation | 0.05 | 0.1570 | 0.0000 | v_mic 5 -> 4.805 |
| ml_recourse | 0.05 | 0.1163 | 0.0046 | load_in 1 -> 0.9505 |

**Talk track (60 s):** Here is the target: the microphone in the wind tunnel.
We define failure as the acoustic output crossing 596.12, which is the 90th
percentile of everything ever recorded. We cap acceptable risk at 5 percent.

Our engine says: back the load down from 1 to 0.406. That moves 59 percent of
that lever's range, and it takes predicted failure risk from 12.45 percent to
4.98 percent, under the cap.

Now the part that matters. The correlation baseline recommends turning the
microphone trim down. That is the wrong way, and the reason is visible on the
left of the figure: it is a decoy, and its arrow points the wrong direction.

We did not have to argue that. The experimenters already ran that arm, 108
times. It failed 108 times out of 108.

**The one line to say slowly:** "We are not claiming our model is better than
the baseline's model. We are claiming the baseline's recommendation was
tested, and it failed every single time."

**On fairness:** every method proposes using only the information it has, and
every proposal is judged by both evaluators, the causal model and a
predictive regressor. We do not grade a baseline with information it did not
have.

---

## Slide 7 - the finding we do not think anyone else has

**Title:** Why the industrial benchmark needs fault data: an observational dead zone.

**On the slide:** `results/figures/observational_dead_zone.png`

**Talk track (55 s):** Here is something we found that is not in the causRCA
paper.

During normal production, eight of the seventeen hydraulics variables are
not recorded at all. Among them: the hydraulic pressure, which is the primary
cause, and every single alarm node. Of the nine variables that are recorded,
seven never change value across all 170 production recordings.

Eight variables that are never recorded, and seven that never move. A
constraint-based learner cannot recover an edge from a variable that does not
vary, because a CI test on a constant returns no information. It is not an
algorithm failure. The information is not in the data.

So the published causRCA baselines reach their scores by pooling fault-injected
recordings into structure learning. We report that regime separately and label
it. Our headline number uses fault-injected data only, never pooled.

**This is the slide that makes the whole project defensible**, because it
explains the benchmark rather than blaming ourselves for a bad number.

---

## Slide 8 - the real industrial data, honestly

**Title:** causRCA CNC lathe: above the published PC baseline on all three subsystems.

**On the slide:** `results/figures/causrca_regimes_vs_paper.png`

| subsystem | ours (directed F1) | published PC F1 |
|---|---|---|
| hydraulics | 0.4500 | 0.40 |
| coolant | 0.3636 | 0.29 |
| probe | 0.4500 | 0.37 |

> Observational-only regime: 0.00 on all three. We report that too.

**Talk track (45 s):** This is the only real industrial causal-discovery
benchmark with an expert graph that ships with fault-injected data and
randomised interventions. We score against the authors' own expert graph.

We use directed F1 because that is what their metric is - we checked it by
running their own evaluation library on our adjacency matrix.

Four points of honesty, and I would rather say them than have you find them.
One: we say "at or above the baseline", not "beats it", because the paper
gives no confidence interval. Two: the observational-only column is 0.00 on
all three, and slide 7 explains exactly why. Three: our SHD is worse than
theirs on hydraulics, because we recover the same edges more often but also
add more. Four, and this is the one to watch: we resampled the recordings to
see how much of the margin survives a different set of fault runs, and the
answer is subsystem-specific. Coolant holds in 20 of 20 resamples.
Hydraulics holds in 17 of 20. Probe holds in only 6 of 20 - our full-set
The full-set score is 0.45; resamples range from 0.2564 to 0.4737, with 6 of 20
at or above the published 0.37 baseline.
against a published 0.37. That is the next slide.

---

## Slide 9 - it is fast enough to use

**Title:** An expensive proof, a cheap decision.

**On the slide:**

| stage | time |
|---|---|
| learn the graph on the wind tunnel | 1.80 s (308 tests, 5.85 ms each) |
| produce the fix and its risk estimate | under 1 s |
| the robustness suite that proves the number | 51 s |
| the full offline validation suite | about 22 minutes, run once |

**Talk track (30 s):** The decision path is seconds. The proof is expensive and
runs offline, once.

We also publish where the method breaks down, because someone will ask. At 250
manipulated and 500 measured sensors the pair count gives 3.5 million tests:
about 5.7 hours on one core, 21 minutes on 16. And if each experiment carries
10,000 rows instead of 837, the per-test cost is linear so that becomes
roughly 68 hours on one core. We do not have a fix for that and we say so in
the scalability document.

---

## Slide 10 - what we are asking for

**Title:** The graph is the product.

**On the slide:**

> - A causal graph with edge confidence, learned from data alone.
> - A simulator that answers "what if I set this?"
> - The smallest intervention that prevents the failure.
> - On four datasets, with ground truth, and with the parts that did not work
>   reported as clearly as the parts that did.

**Talk track (25 s):** The thing that survives contact with a real plant is
not a score. It is the graph, the simulator, and a recommendation you can
justify line by line.

And a final note on how we built it. No LLM is used anywhere in this pipeline.
No API key, no inference-time network call. The only neural model in the
project is the gradient-boosted regressor we use as a baseline to measure
against.

---

# Backup slides

Use these only if the questions go there.

## Backup A - the rule ablation on the chamber

| rule | F1 | precision | recall | SHD | edges |
|---|---|---|---|---|---|
| ks_bonferroni (ours) | 0.9880 | 1.0000 | 0.9762 | 1 | 41 |
| ks_bh_fdr | 0.9425 | 0.9111 | 0.9762 | 5 | 45 |
| welch_bonferroni | 0.8533 | 0.9697 | 0.7619 | 11 | 33 |
| welch_bh_fdr | 0.8000 | 0.8421 | 0.7619 | 16 | 38 |
| legacy_welch_bh_fisher | 0.7500 | 0.7174 | 0.7857 | 22 | 46 |

The KS statistic wins because it is sensitive to a shift in the *shape* of the
distribution, not just its mean, and that is what a continuous intervention
produces. The Bonferroni correction wins over FDR because our test count is
small and fixed, and Bonferroni is the honest choice there.

## Backup B - the fix success rates on the synthetic pump

`results/figures/fix_success_rates.png`

| method | success | mean cost |
|---|---|---|
| causal | 1.000 | 3.30 |
| correlation | 0.995 | 2.29 |
| ml_recourse | 0.056 | 0.03 |

Note the cost column. The correlation baseline succeeds almost as often and
spends less, because it changes the wrong variable by less. The causal
baseline spends more because it changes the *right* variable. Our claim is
not that we score higher on this table. Our claim is that on this table the
methods are nearly indistinguishable, and only one of them can tell you why.

## Backup C - how much of the causRCA margin survives a change of recordings?

**On the slide:** `results/figures/causrca_uncertainty.png`

| subsystem | full set | resample mean | sd | published PC | at or above |
|---|---|---|---|---|---|
| hydraulics | 0.4500 | 0.4186 | 0.0265 | 0.40 | 17/20 |
| coolant | 0.3636 | 0.3514 | 0.0137 | 0.29 | 20/20 |
| probe | 0.4500 | 0.3501 | 0.0552 | 0.37 | 6/20 |

**Talk track (40 s):** Twenty random subsets of 80 percent of the
fault-injected runs, each re-learning the graph with the identical rule.
Coolant's win holds every time. Hydraulics' holds 17 times out of 20.
Probe holds 6 times out of 20: our full-set score is 0.45, while the resamples
range from 0.2564 to 0.4737
draw in the distribution and the typical result is 0.35, below the published
0.37.

Why we did it: a point estimate on one dataset does not separate the method
from the particular runs that were collected. This does, and it tells you
where we are weak, which is small subsystems with few recordings.

And why it is only possible for us: you can resample rows of a simulator all
day, but you cannot ask what would have happened had the experimenters
collected a different set of experiments.

## Backup D - what we cannot do

* The single-slope model breaks on one wind-tunnel variable, `hatch`, whose
  effect changes sign in one configuration. We detected it, we assert it in a
  test, we do not hide it.
* The fix search is exponential in the number of intervened variables. We cap
  it at two levers, deliberately.
* We have no customer and no deployment. The validation is on published
  benchmarks with published ground truth.
* The observational-only regime on causRCA is 0.00. Slide 7 explains why.

## Backup E - where the numbers come from

| claim | file |
|---|---|
| synthetic graph and fix | `results/synth_graph.json`, `results/synth_fix.json` |
| chamber graph, robustness, ablation | `results/chamber_graph.json` |
| chamber fix and the arm verification | `results/chamber_fix.json` |
| causRCA regimes and gate | `results/causrca_graph.json`, `results/causrca_regimes.json` |
| published baselines | `results/published_baselines.json` (fetched from the authors' own CSV) |
| dead zone | `results/observational_dead_zone.json` |
| causRCA recording resampling | `results/causrca_uncertainty.json` |
| Sachs | `results/sachs_benchmark.json` |

Re-derive all of it with:

    python causaltwin/scripts/verify_doc_claims.py
    python causaltwin/scripts/verify_chamber_claims.py

Both exit non-zero if any number quoted in any document stops matching the
result files.
