# Dependencies and external components

The brief requires disclosure of anything we did not write ourselves. This is
the complete list, including the parts we implemented rather than imported.

## Datasets

Both are downloaded by a script that verifies the publisher's checksum, so a
substituted or corrupted file cannot silently change a result.

| dataset | source | licence | size | checksum |
|---|---|---|---|---|
| causRCA | Zenodo record 15876410, "causRCA: Real-World Dataset for Causal Discovery and Root Cause Analysis in Machinery", Mehling, Pieper, Lueke, Dobelt, Ihlenfeldt, Procedia CIRP 139, 2026. doi:10.5281/zenodo.15876410 | Apache-2.0 | 3,616,850 bytes | md5 `5d57a40184697a4c2bf9eef7c385ebb5` |
| Causal Chambers wind tunnel, `wt_validate_v1` | "Causal chambers as a real-world physical testbed for AI methodology", Gamella, Peters, Buhlmann, Nature Machine Intelligence, 2025. doi:10.1038/s42256-024-00964-x, arXiv:2404.11341. Data at github.com/juangamella/causal-chamber | CC BY 4.0 | 890,221 bytes | md5 `bde214eb50abc801307bf7d4aadcafc9` |
| Sachs et al. 2005 signalling network | `bnlearn` repository mirror of the original data, used as-is | as published by bnlearn | small | as published |

The Causal Chambers **ground-truth graph** is transcribed from the authors' own
`causalchamber.ground_truth` module in the `causal-chamber-package` repository,
which is MIT licensed. We did not derive it ourselves and we did not modify it.

The causRCA **published baselines** are not transcribed from the paper's
prose. `scripts/fetch_published_baselines.py` downloads the authors' own
`eval/cd/results/evaluation_results.csv` from the causRCA repository, so the
numbers we compare against are the ones their code wrote.

## Python libraries

Installed with `uv pip install`; versions below are the ones the results were
produced with and are recorded in `results/phase0_versions.json`.

| package | version | what we use it for |
|---|---|---|
| numpy | 2.5.5 | arrays, linear algebra |
| pandas | 3.1.1 | data frames |
| scipy | 1.18.1 | `ks_2samp`, `norm.cdf`, `t.sf`, `combine_pvalues` |
| scikit-learn | 1.9.1 | the gradient-boosted recourse baseline, `GradientBoostingRegressor` |
| networkx | 3.7 | DAG operations, `ancestors`, layout |
| statsmodels | 0.15.0 | not used in the shipped path; kept because `pgmpy` imports it |
| matplotlib | 3.11.2 | the slide figures |
| plotly | 7.2.0 | the interactive graph in the Streamlit UI |
| causal-learn | 0.1.4.8 | the PC algorithm for the synthetic and causRCA graph learning |
| dowhy | 0.12 | available for `do()` semantics; the shipped `do()` is our own, see below |
| pgmpy | 1.1.2 | `DiscreteBayesianNetwork` and `TabularCPD` for the discrete simulator |
| streamlit | 1.67.0 | the UI |
| pytest | 9.2.0 | the test suite |
| pyarrow | 26.0.1 | parquet for the synthetic dataset |
| tqdm | 4.70.1 | progress bars |

## What we implemented ourselves

These are the parts a judge might otherwise assume came from a library, so
they are named explicitly.

* **The PC stability-selection wrapper.** `src/discover.py`. We run causal-learn's
  PC on bootstrap resamples and keep edges that appear in at least
  `stability_threshold` of them. causal-learn has no bootstrap ensemble of its
  own, and no stability selection. The GES variant exists but is **off by
  default** and reported as an ablation, because measured on real data it added
  spurious edges.
* **The `do()` implementation.** `src/model.py` and `src/chamber_sem.py`. We
  implement do-operations ourselves: a do-intervention cuts the intervened
  node from its parents and replaces its value, then the model is re-queried.
  We do not rely on dowhy's `do()` for the shipped results, and we do not use
  dowhy for identification.
* **The minimal-fix engine.** `src/fix.py` and `src/chamber_sem.py`. The
  search over intervention sets, the cost model
  `cost = sum over i of c_i * |delta_i| / range_i`, and the bootstrap agreement
  check across plausible graphs are ours.
* **The randomised-intervention effect test.** `src/chamber.py`. We wrote the
  loader, the pair enumeration, the Benjamini-Hochberg and Bonferroni
  corrections, the ground-truth shape check and the scoring. The only borrowed
  piece is the statistic itself, the two-sample Kolmogorov-Smirnov test, which
  is `scipy.stats.ks_2samp` and is also what the Causal Chambers authors use.
* **The ground-truth shape check.** `verify_ground_truth_shape()` in
  `src/chamber.py`. We wrote it, because the claim that an effect test
  identifies *direct* edges rather than only ancestors is only valid when every
  cause is a source and every effect is a sink. The pipeline verifies that
  property from the edge list and fails loudly if it does not hold, instead of
  assuming it.
* **The metric comparability check.** `scripts/check_metric_comparability.py`.
  We ran the causRCA authors' own `gcastle` library on our binary adjacency
  matrix to determine which of our metrics is comparable to their published F1.
  That is what established that directed F1 is the published metric and
  adjacency F1 is not.
* **The observational dead-zone analysis.** `scripts/analyze_dead_zone.py` and
  `docs/benchmark_analysis.md`. We measured, from the raw recordings, which
  variables are never recorded and which never change value during normal
  production. This finding is ours; it is not in the causRCA paper.

## Not used

No large language model is used anywhere in the pipeline, and no LLM is used to
guess causal edges from variable names. Structure comes from data and from
explicit constraints only. There is no API key, no network call at inference
time, and no model download. `causal-learn` is a classical constraint-based
algorithm, not a neural network. The only neural model in the project is the
gradient-boosted regressor used as a **baseline** the causal method is measured
against, and the gradient-boosting in the ML-recourse baseline.
