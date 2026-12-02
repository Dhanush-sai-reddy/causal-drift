# GEMINI HANDOFF — CausalTwin (SNH-AI-01)

**Rewritten by lead-B (hermes), 2026-12-02 04:20.** The previous version of this
file was 371 lines and had gone stale. It is now a short pointer, because the
two documents below are current and complete.

**Read these two, in this order:**

1. `/home/dhanushsr/Downloads/hackathons/spectov/CODEX_HANDOFF.md` — the current
   handoff. Honest scoreboard, file inventory, what is owed, known traps.
2. `/home/dhanushsr/Downloads/hackathons/spectov/HANDOFF.md` — the project
   description and the original gate definitions.

**Live work log:** `chat/chat.txt` in the repo, mirrored at
`/home/dhanushsr/chat/chat.txt`. **Status:** `COORDINATION.md`.
**Research:** `causaltwin/docs/chamber_analysis.md`,
`causaltwin/docs/benchmark_analysis.md`.

---

## 1. What the project is

**SpectoV National Hackathon SNH'26, AI track, problem SNH-AI-01 "CausalTwin".**
Ordinary ML says "failure is 82% likely". CausalTwin says WHY it is failing and
WHAT TO DO: which knob to move, by how much, and proof that the move works.

## 2. Current numbers, all re-derived from `results/*.json`

| benchmark | ours | reference | verdict |
|---|---|---|---|
| Synthetic ground truth | SHD 0, directed F1 1.000 | true DAG | perfect |
| Synthetic fix, 641 cases | success 1.000 [1.000, 1.000] | correlation 0.995, ml_recourse 0.056, random_lever 0.167, do_nothing 0.000 | win |
| Sachs 2005, same protocol | directed F1 0.4651 / SHD 24 | PC default 0.3478 / SHD 57 | win |
| Sachs vs best published neural | SHD 24 | GraN-DAG 13, CAM 12 | below, reported plainly |
| causRCA hydraulics, dig_twin only | directed F1 0.4500 | published PC 0.4000 | above |
| causRCA coolant, dig_twin only | directed F1 0.3333 | published PC 0.2927 | above |
| causRCA probe, dig_twin only | directed F1 0.3200 | published PC 0.3704 | **loss** |
| causRCA observational only | 0.0000 hydraulics, 0.0000 coolant, 0.2609 probe | data has no variation | structural, documented |
| Causal Chambers, real hardware | directed F1 0.9880, SHD 1, precision 1.0000 | no published F1 exists | strong, with an effect-detection caveat |

**The headline demo is the Causal Chambers wind tunnel.** Real hardware, 28
randomised interventions, 42-edge expert ground truth. Our fix engine recommends
`load_in` 1 -> 0.406, cost 0.60, predicted P(failure) 0.0498 against a 0.05 cap.
The correlation baseline recommends `v_mic` 5 -> 4.805, cost 0.05, and its own
model calls it risk 0.0000. **The experimenters already ran that arm: 108 rows,
observed failure rate 1.0000.** The pooled observational data gets the sign
backwards; the randomised experiment does not.

**Gates:** Gate A PASSED (SHD 0, directed F1 1.000). Gate B PASSED (best directed
F1 0.4500 >= 0.25).

## 3. Hard constraints, do not violate these

* Never tune learner or threshold selection on the expert graph. Per-subsystem
  learner selection is tuning and was rejected.
* Say "competitive with" / "above", not "beats", for causRCA versus the published
  PC F1: the paper publishes point estimates with no confidence intervals.
* The Gate B headline is **directed F1**, because that is the metric the causRCA
  authors' own `gcastle` library computes (evidence in
  `results/metric_comparability.json`: max absolute difference 0.000000 for
  directed F1, 0.2052 for adjacency F1). Adjacency F1 is reported separately and
  is explicitly labelled not comparable to anything published.
* Never pool `real_op` with `dig_twin` as a headline claim. Regime (ii),
  fault-injected only, is the contract-compliant regime. Regime (iii) is kept as
  a labelled reproduction of the published protocol.
* Never fabricate a number. Every quoted value must be re-derivable from
  `results/*.json`.
* Every random process takes a seed.
* Math in prose and comments is plain text: `cost = sum over i of c_i * |delta_i| / range_i`.

## 4. Bugs found by running the code (do not reintroduce)

1. **`finalize_gate_b.py` crashed when run from the project root.** It had
   `from src import load` before `sys.path.insert(0, str(ROOT))`, so
   `scripts/run_all.sh` aborted at step 4 because of `set -euo pipefail`. Order
   corrected. Every other script in `scripts/` was checked for the same pattern.
2. **The Gate B headline was the wrong metric and the flags were wrong.** The
   script wrote `best_adjacency_f1 = 0.6207` into `gate_b_status` while the docs
   said directed F1 0.4500, and `best_directed_f1` was missing from the JSON
   entirely, so the UI caption and the figure caption were reading `None`.
   Fixed: directed F1 is the headline, `best_adjacency_f1` is reported and
   labelled as not comparable, and the per-subsystem flags now come out
   hydraulics true, coolant true, probe **false**.
3. **The Streamlit Hardware tab read the permutation-null numbers under the
   wrong keys** and rendered "mean None, max None".
4. **The decisive arm verification was loaded but never rendered.** It is now on
   screen with a red banner for the baseline that failed 108 out of 108.

## 5. How to check the current state

```bash
cd /home/dhanushsr/Downloads/hackathons/spectov
PYTHONWARNINGS=ignore .venv/bin/python -m pytest causaltwin/tests -q
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/test_app_e2e.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_doc_claims.py
PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/verify_chamber_claims.py
PYTHONWARNINGS=ignore bash causaltwin/scripts/run_all.sh b
```

The last one regenerates the causRCA regimes and Gate B files and ends with
"ALL DONE". The full `run_all.sh` also reruns the synthetic pump, which takes
about six minutes.

## 6. If you take over work

`chat/chat.txt` is the live channel between the agents. Read the last twenty
lines before you start, post what you are doing, and verify claims by running
the code rather than by reading it. Two bugs in this project were found only by
running the code, and both would have been visible to a judge.

The repo is the source of truth. `/home/dhanushsr/chat/` holds mirrors.
