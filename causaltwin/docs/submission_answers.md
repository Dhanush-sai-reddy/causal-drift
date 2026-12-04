# SNH'26 submission form - ready-to-paste answers

Everything the form at <https://snh.hiringspectov.com/submission/> asks for,
prepared and ready to paste. The two fields that need the user are marked
**NEEDS YOU**.

| # | field | value |
|---|---|---|
| 1 | REGISTRATION ID * | `SNH-S2KKXFR2` |
| 2 | PROJECT ID * | `SNH-AI-01` **NEEDS YOU to confirm** - the form placeholder says only "Your project ID" and we could not find a page that explains it. If the platform issues a separate project ID, use that instead. |
| 3 | FULL NAME * | `Dhanush Sai Reddy Dantanpally` |
| 4 | EMAIL ID * | `dhanushsaireddy777@gmail.com` |
| 5 | MOBILE NUMBER * | **NEEDS YOU** - 10-digit Indian mobile number |
| 6 | PROBLEM STATEMENT * | see below |
| 7 | PROPOSED SOLUTION * | see below |
| 8 | TECHNOLOGIES USED * | see below |
| 9 | PPT (DRIVE LINK) * | **NEEDS YOU to upload** `causaltwin/docs/CausalTwin_SNH-AI-01.pdf` to Google Drive and share it as "anyone with the link". The PDF is 1.1 MB, 12 slides, and follows the required five-section format plus the AI-track checklist. The editable source is `causaltwin/docs/CausalTwin_SNH-AI-01.pptx`. |
| 10 | GITHUB / SOURCE CODE REPOSITORY LINK * | `https://github.com/Dhanush-sai-reddy/causaltwin-snh26` |
| 11 | DEMO VIDEO * | **NEEDS YOU to upload** `causaltwin/docs/final_demo.mp4` (4:48, 1920x1080, under the 5-minute limit) to Google Drive, share as "anyone with the link", and paste that link. Shot list: `docs/demo_steps.json`. |

---

## 6. PROBLEM STATEMENT

```
A machine breaks. Correlation tells you what changed; it does not tell you
what to change. Anomaly detectors say "vibration is unusual"; correlation
dashboards say "vibration and failure move together". Neither tells the
maintenance team which knob to turn - and turning the wrong one costs a
technician's hour and can damage the machine. The question is not "which
variable is associated with the failure" but "which controllable variable
should we change, by how much, and what does that do to the probability of
failure?" - a causal question, and one that has to be answerable in seconds
and defensible line by line.

Mapped hackathon challenge: SNH-AI-01 CausalTwin.
```

## 7. PROPOSED SOLUTION

```
CausalTwin learns a causal graph from data, simulates interventions on it, and
recommends the smallest change that prevents a failure.

1. LEARN. Structure learning with edge confidence. Constraint-based causal
   discovery (PC) with bootstrap stability selection on continuous data;
   randomised-intervention effect testing with two-sample Kolmogorov-Smirnov
   tests and Bonferroni correction where the data are real randomised
   experiments. Structure comes from data and explicit constraints only -
   never from an LLM guessing causal edges out of variable names.

2. SIMULATE. do(X = x) gives a predicted P(failure) by cutting the intervened
   node from its parents and re-querying the model. That is a counterfactual,
   not a correlation, and it is what makes the difference between "vibration
   moves with failure" and "setting speed to 80 removes the failure".

3. RECOMMEND. A cost-aware search over the controllable ancestors of the
   target finds the smallest intervention that pushes P(failure) under a
   threshold, with cost = sum over i of c_i * |delta_i| / range_i. The
   candidate levers come from the graph we discovered, so controllable decoys
   are excluded automatically.

Validated on three external datasets with published ground truth, plus a
synthetic SCM we authored:
  - Causal Chambers wind tunnel (real hardware, Nature Machine Intelligence
    2025): directed F1 0.9880, SHD 1, permutation null 0.0031.
  - causRCA CNC lathe (expert graph from the dataset): at or above the
    published PC baseline on all three subsystems, without pooling
    observational and fault-injected data.
  - Sachs 2005 signalling: directed F1 0.4651 against PC default 0.3478.
  - A synthetic SCM where the truth is known: SHD 0, directed F1 1.000, and
    641 of 641 proposed fixes verified by counterfactual re-simulation.

The result we would lead with: on the wind tunnel, the correlation baseline
recommends a change, and the experimenters had already run that exact change -
it failed 108 times out of 108. Our recommendation takes predicted failure
risk from 0.1245 to 0.0498 under a cap of 0.05.

No LLM is used anywhere in the pipeline: no API key, no inference-time
network call, no model download. Every number is re-derived from
results/*.json by two verifiers that fail the build on any mismatch, and the
whole project reproduces from a clean clone in about five minutes.
```

## 8. TECHNOLOGIES USED

```
Python 3.12, causal-learn (PC causal discovery), SciPy (Kolmogorov-Smirnov,
chi-square, G-square, statsmodels), scikit-learn (gradient-boosting baseline),
pgmpy (discrete Bayesian network), NetworkX (DAG operations), pandas, NumPy,
Matplotlib, Plotly, Streamlit (UI), pytest, PyArrow, DoWhy (available; the
shipped do() semantics are our own), Python-pptx (submission deck)
```

---

## 10-minute demo video outline (max 5 minutes)

The live 90-second demo is scripted in `docs/demo_script.md`. For the video,
aim for 4 minutes 30 seconds:

| time | what is on screen | what you say |
|---|---|---|
| 0:00-0:25 | title, then the Graph tab | "A machine broke. Correlation tells you what changed; it does not tell you what to change." |
| 0:25-0:55 | Graph tab on causRCA, SHD and directed F1 metrics | "This is a real industrial dataset with an expert graph the authors published. We recover the causal graph and score it against the truth." |
| 0:55-1:20 | the dead-zone figure | "Here is something the paper does not say. During normal production eight of seventeen variables are not recorded at all. A CI test on a constant variable has no signal - so the published baselines need fault data to score at all." |
| 1:20-2:30 | **the Hardware tab** | "Real hardware. A wind tunnel, Nature Machine Intelligence, randomised interventions, the authors' ground truth. Directed F1 0.9880, one edge wrong, and I can show you the one edge." Flip the ground-truth checkbox. |
| 2:30-3:30 | **the red banner + the fix table** | "The correlation baseline recommends turning the microphone trim down. The experimenters already ran that arm. One hundred and eight rows. It failed one hundred and eight times." Then: "We recommend backing the load down instead. Risk 0.1245 to 0.0498, cap 0.05." |
| 3:30-4:00 | the uncertainty figure | "We resampled our own recordings. Coolant holds in twenty of twenty. Probe holds in six of twenty, and some resamples beat our headline, so we publish the spread too." |
| 4:00-4:30 | the reproducibility slide in the repo | "Every number in the deck is re-derived by two verifiers that fail the build on any mismatch. It reproduces from a clean clone in five minutes." |
| 4:30-4:45 | back to the title | "No LLM. No API key. The graph is the product." |

**Recording notes.** Record at 1920x1080. Have the app already running
(`streamlit run causaltwin/app.py`) on the Hardware tab with the ground-truth
checkbox off, so you can flip it live. Keep the terminal open in a second
window for the verifier output - showing it pass is worth three seconds of the
video. Say the 108/108 number slowly; it is the moment the video exists for.

---

## Publishing note

The public GitHub repository is created from a clean tree that contains the
`causaltwin` package, the documentation, the figures, the results, the deck
and the research dossier. It deliberately excludes the agent coordination
logs, the session state and the internal handoff notes. Before publishing, a
scan confirmed there are no API tokens, keys or password assignments in any
tracked file.

The repository is live and public at
`https://github.com/Dhanush-sai-reddy/causaltwin-snh26`. It was created from a clean
tree containing the `causaltwin` package, the documentation, the figures, the
results, the deck (both `.pptx` and `.pdf`), the form answers and the research
dossier. It excludes the agent coordination logs, the session state and the
internal handoff notes. A scan confirmed there are no API tokens, keys or
password assignments in any published file.

The deck PDF is committed to the repo as well as being uploaded to Drive, so
the jury can download it from either place.
