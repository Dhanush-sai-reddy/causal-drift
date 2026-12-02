# Scalability

Scalability is 10 percent of the judging rubric, and the honest answer is
different for the three parts of the system. This document states what the
costs actually are, where the limits are, and which parts are the product and
which are the validation.

## Measured cost on each dataset

| stage | dataset | work done | wall clock |
|---|---|---|---|
| **structure learning** | Causal Chambers wind tunnel | 308 randomised effect tests, 5.85 ms each | **1.80 s** |
| robustness suite | Causal Chambers | the above, plus 28 leave-one-out fits and 30 permutation shuffles | 51.2 s |
| structure learning | causRCA | 3 subsystems x 3 data regimes, PC with a majority vote over up to 51 recordings | 45.4 s |
| structure learning | synthetic pump | bootstrap PC over 10,000 rows | a few seconds |
| fix engine | synthetic pump | 641 cases x 5 methods x the full intervention search | the dominant cost |
| fix engine | Causal Chambers | one local SEM, a search over 6 levers x 21 settings, 3 methods | under 1 s |
| **full pipeline** | synthetic pump, 641 cases, 5 methods | everything | **1294.2 s** |

The wind-tunnel timings were measured directly: `load_experiments` 0.12 s,
`run_effect_tests(statistic="ks")` 1.80 s for 308 tests, so 5.85 ms per test
over an average of 837 rows per experiment. The 51.2 s figure is the whole
`scripts/run_chamber.py`, which re-runs the detection 59 times for the
leave-one-out and permutation-null checks. The production path is the 1.80 s.

The single most useful fact in that table is the last one. The synthetic
headline experiment takes about twenty-two minutes and the production path
takes seconds. We do not hide the twenty-two minutes, because the synthetic
experiment is the *proof* that the method is right when the truth is known, and
it is the reason we can say the fix works. But it is a validation experiment,
not the product.

## Where the cost comes from, and what scales

### The chamber method is the production path

The randomised-intervention effect test does one thing per candidate pair: it
compares two distributions with the two-sample Kolmogorov-Smirnov test. That
is O(n_rows) per pair per experiment. For the wind tunnel that is 21 manipulated
variables x 11 sensors = 231 pairs, against 28 experiments, so 308 tests,
computed in about four seconds.

The shape of the cost is the same at any scale: `n_pairs = n_manipulated x
n_measured`, and each pair costs one pass over the rows of each experiment that
manipulated it. The count of candidate pairs grows quadratically in the number
of variables, which is the usual limit for any pairwise causal-discovery method
and is not specific to ours.

Two properties make it practical at scale:

* **It is embarrassingly parallel.** Each (pair, experiment) test is
  independent, so the work distributes across cores without any shared state.
* **It is incremental.** A new experiment is scored independently and merged
  into the pair statistics. This is exactly the design the causRCA authors use
  for their majority vote, and it is why their protocol can accumulate
  recordings over time. Our method inherits that property: you can run one
  more randomised experiment tomorrow and fold it in, and you do not have to
  recollect the old data.

The honest limit, worked through rather than waved at. The measured cost is
5.85 ms per test over an average of 837 rows, and one test costs a linear pass
over the rows of one experiment. A machine with 250 manipulated variables and
500 measured sensors gives 125,000 candidate pairs. Against 28 experiments of
the same size that is 3,500,000 tests, so

    3,500,000 x 5.85 ms = 20,475 s, about 5.7 hours on one core,
    or about 21 minutes on 16 cores.

And that assumes the experiments are the same size. The per-test cost is
linear in the rows of the experiment, so an experiment with 10,000 rows instead
of 837 is about 12 times slower per test, which puts the same machine at
roughly 68 hours on one core. This is the real limit of the method and we do
not have a fix for it today.

The mitigation is domain knowledge: we do not have to test a sensor against a
variable it physically cannot be affected by. The causRCA loader already
applies that kind of constraint from the expert graph's own node metadata, and
the synthetic machine declares which variables are physically coupled.

### The fix search is exponential, deliberately

The minimal-fix engine searches over intervention sets. With `k` candidate
levers and `s` candidate settings each, the cost of an exhaustive search over
sets of size at most `m` is O(choose(k, m) * s^m). That is exponential, and we
do not pretend otherwise.

We cap the search at two levers, for two reasons. First, in every dataset we
tested, a single lever was enough to reach the risk target, so the second
lever was never needed. Second, the cost model already prefers the smallest
change, so allowing three levers would mostly add combinations that cost more
without helping.

The search is also parallelisable over intervention sets, since each
candidate is evaluated independently against the model.

### The synthetic experiment is deliberately expensive

641 cases x 5 methods x a search over intervention sets, on a true SCM where
each candidate fix is re-simulated with the *same exogenous noise* as the
original failure. That is a Monte Carlo proof, and Monte Carlo proofs cost what
they cost. It runs once, offline, and the result is a JSON file the UI reads.

## What the numbers mean for a buyer

The thing an operator or a plant manager cares about is the latency of the
recommendation, not the latency of the proof.

* Learning a causal graph on the wind tunnel: **1.8 seconds** on one core.
* Producing the fix and its risk estimate: **under a second**.
* The full offline validation suite: about 22 minutes, run once.
* The robustness suite that proves the number is not an artefact: 51 seconds.

That is the shape of the product: an inexpensive decision path backed by an
expensive proof. We would rather spend the compute on the proof than on the
decision, because the proof is what makes the recommendation trustworthy, and
trustworthiness is the thing being sold.

## What we would do next, in order of value

1. **Constraint pruning from physical coupling.** We already read the expert
   graph's node metadata to avoid testing pairs that cannot be connected. Doing
   the same with a machine's P&ID or its sensor registry would cut the pair
   count by an order of magnitude on real machines.
2. **Parallelise the pair loop.** The tests are independent; this is a
   straightforward change and it scales with cores.
3. **Replace exhaustive lever search with a greedy search plus a local
   refinement**, and report the gap against the exhaustive search as a bound.
4. **Stream the effect statistics** so a graph is available after every
   experiment rather than after the whole batch.

We have not done any of these, so we make no claim about their effect.
