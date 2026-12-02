# SNH'26 AI Track — Competitor Repo Analysis

Cloned from GitHub Dec 2 2026, all public repos matching SNH-AI-01 / CausalTwin.
Clones in `/tmp/opencode/competitors/`. This is OSINT — public code, no scraping of private data.

## Search method
GitHub API searches: `snh-ai-01`, `causaltwin in:name,description`, `spectov SNH26`,
`SNH26 AI`. Found 5 CausalTwin competitors (all SNH-AI-01).

---

## Competitor 1: `rudrapatel0661/causaltwin` — STRONGEST UI, synthetic-only

**Tagline:** "Fix the cause, not the symptom." Live Streamlit Cloud demo deployed.

**Approach:** PCMCI-lite causal discovery on a simulated biscuit line (11 sensors), rolling
dynamic graph every 4h, SCM with hidden-fault detector, Monte Carlo what-if, smallest-fix
search, ISO-7010 factory-safety signage UI (red stop / yellow caution / blue mandatory
action), plain-English confidence layer.

**Claimed numbers (README, synthetic only):**
- Discovery on 10 fresh seeds: mean precision **0.993**, recall **0.977**, decoy wrongly blamed **0/10**
- Rolling per-window (31 windows): precision **0.94**, recall **0.92**, fan decoy **0/31**
- 43 tests passing

**Gap vs us:** ALL results are on their own simulated plant, no real dataset, no ground-truth
benchmark we can audit. Our causRCA/Sachs/Chambers are real data with published GT; our
Chambers fix is validated against experimenter-run arms. We lose on UI polish — their
factory mimic with animated biscuits and ISO signage is more visually impressive than our
Streamlit tabs. Judges who score presentation heavily may prefer them.

---

## Competitor 2: `shreesanth-78/causaltwin` — BEST FRONTEND, synthetic-only

**Approach:** Full-stack FastAPI + React/TypeScript (React Flow, Recharts, Tailwind),
tigramite-based lagged discovery, DoWhy, LightGBM/XGBoost + SHAP baseline,
"Intervention Court" that judges recommendations in a true simulator with decision-time
isolation.

**Claimed numbers (synthetic, seed 42):**
- Graph directed F1 **0.70**, precision 0.64, recall 0.78, SHD 12
- Fused graph (3 seeds): directed F1 **0.733**, precision 0.92, SHD 8
- Intervention Court (36 evaluated incidents): causal optimizer **100%** prevented, 0% traps;
  naive XGBoost+SHAP 61% prevented, 39% traps

**Gap vs us:** Their 0.70 F1 is on their own simulator, not a published benchmark. Our
synthetic F1 is 1.000 (SHD 0) and our causRCA real-data results are 3/3 above published PC.
BUT their React frontend and the "Intervention Court" framing are polished and demo-friendly.
Their court protocol (decision-time isolation, hidden ground truth, no_incident handling) is
methodologically careful — more rigorous than most hackathon entries.

---

## Competitor 3: `dptel22/CausalTwin` — BIGGEST CODEBASE, platform/agent focus

**Tagline:** "Active Causal Root-Cause & Counterfactual Recourse Engine + Parallel Industrial
Dispatch."

**Approach:** FastAPI + LangGraph parallel dispatch + hybrid RAG (BM25 + FastEmbed +
Cross-Encoder) + Meta Llama API copilot + PyTorch CausalTCN (ONNX) + SciPy SLSQP recourse +
XGBoost TreeSHAP foil + 2D P&ID React UI planned. ~10k lines of Python/MD.

**Claimed numbers:**
- 11/11 tests, schema pass rate 1.00, mean root-cause recall 1.00 (on their own fault/healthy
  controls), mean latency 82.98 ms

**Gap vs us:** Extremely ambitious but all numbers are on their own bundled factories and
negative controls, not on published benchmarks. Heavy infrastructure (RAG, LLM, LangGraph)
may be impressive to industry judges but does not produce verifiable causal-discovery claims.
No real interventional validation.

---

## Competitor 4: `nayanjain24/CausalTwin` — rigorous tests, synthetic-only

**Approach:** 7-variable synthetic nonlinear industrial SCM, PC-Stable + Meek R1-R3,
Pearl 3-step counterfactuals, do-operator with bootstrap CIs, FastAPI + Plotly dashboard.
64/64 tests passing.

**Claimed numbers (synthetic, n=10,000, 5 seeds):**
- Discovery (spearman_fisher_z): precision **1.000**, recall **0.688**, F1 **0.815**,
  orientation accuracy 0.625-0.875
- Prediction calibration: ROC-AUC 0.8574, Brier 0.0507

**Gap vs us:** Synthetic-only, explicitly self-acknowledged in their limits. Their F1 0.815
on a 7-variable DAG is below our synthetic 1.000 on an 11-variable pump. More rigorous
tests than most, but no external benchmark.

---

## Competitor 5: `Vinayak654/causaltwin-snh26` — minimal

**Approach:** Tier-constrained sparse regression + 40x bootstrap (95% stability threshold),
unit-level counterfactual, smallest intervention, Streamlit demo.

**Claimed numbers:** 8/8 true edges recovered, 0 false edges — on their own simulated factory.
Honest limits documented (no hidden confounders, linear-Gaussian, known tier order).

**Gap vs us:** Smallest codebase, no real data, no published benchmark, no interventional
validation beyond their own simulator.

---

## Competitive position — honest assessment

**Where we LOSE to competitors:**
1. **UI polish.** rudrapatel0661's animated factory-floor Streamlit app and shreesanth-78's
   React/React Flow frontend are more visually impressive than our 6-tab Streamlit. If
   presentation is heavily weighted, we need to improve our UI or lean hard on our evidence.
2. **Infrastructure breadth.** dptel22 has LangGraph + RAG + Llama + CausalTCN + SLSQP —
   a much wider surface area. Judges who reward "ambitious system" may prefer them.
3. **Demo narrative.** rudrapatel0661's "show the simulator's true answers" toggle and
   factory signage make their demo instantly legible. Our Hardware tab requires more
   explanation.

**Where we WIN decisively:**
1. **Real ground truth, published benchmarks.** causRCA (expert graph), Sachs 2005
   (published network), Causal Chambers (Nature MI 2025, verified MD5). All competitors
   use only self-authored simulators. This is our single biggest differentiator.
2. **Interventional validation against reality.** Chambers fix engine validated against
   experimenter-run arms (baseline v_mic-down arm failed 108/108). Nobody else has this.
3. **Directed F1 3/3 above published PC on causRCA**, Sachs F1 0.4651 vs PC 0.3478,
   Chambers F1 0.9880 / SHD 1. All numbers reproducible from results/*.json.
4. **Honest negative results** (GES off, NOTEARS failed, ensemble failed, preprocessing
   sensitivity, observational dead zone). Competitors mostly report only successes.
5. **Methodological care**: metric comparability verified against authors' own castle
   library (max diff 0.0 for directed F1), Bonferroni over test count (no GT in threshold),
   node-count-based method selection (no GT tuning).

**Verdict:** We win on evidence and rigor. We lose on surface polish and breadth. The
hackathon outcome depends on which the judges weight more. Recommend: lead with the
hardware demo (108/108 failure) to neutralize the UI gap — one undeniable real-world result
beats a prettier synthetic dashboard.

**Action items to close the UI gap (if time):**
- Add a one-line "show ground truth" toggle to our Streamlit Hardware tab (like rudrapatel's)
- Add a static image or animated GIF of the wind tunnel to the Hardware tab
- Make the 3-row method table color-coded (green causal row, red baseline rows)

---

## Re-scan (Dec 2 evening) — updates and 7 new repos

**Updates to originals, pushed after first recon:**
- `shreesanth-78` (18:51 IST): Phase 6 streaming API + live dashboard — step-wise
  simulator, regime shifts, drift scan, re-learn, SSE, React dynamic graph.
- `nayanjain24` (22:20 IST): tier-constrained discovery + Next.js site + Studio.
- `dptel22` (11:41 IST): serve frontend SPA from FastAPI. Polish.
- `rudrapatel0661` (12:56 IST): "final colourful design". Polish.

**7 new repos found:** `neevmodh/causaltwin-hvac` (BOPTEST HVAC emulator, predeclared
transfer rule, honest "simulator not real building"), `vedantdubey2407/causaltwin`
(PCMCI+ NASA C-MAPSS real data but explicitly "no known causal graph, checks
stability not correctness"), `DeepMehta06/CausalTwin` (F1 0.965/SHD 3 on hidden
synthetic truth), `VJenish/CausalTwin` (~22k lines), `manishChav`, `mohitgarg0605`,
`Anurag0018`.

**Net:** vedantdubey is the only other team with real data, and they admit no ground
truth. We remain the only team whose claims can be checked against external truth.
Competitors are converging on our feature set (dynamic graphs, intervention
validation, honest limitations) but none has real GT.

---

## What we learned from reading their code ( techniques worth noting )

These are *their* good ideas. We did NOT copy them into our headline, because each
is tuned to their own simulator — we tested the transferable ones and they failed
on our real data (`spearman_ablation.json`, `lingam_combo_ablation.json`,
`cross_benchmark_nayanjain.json`).

1. **nayanjain24 — explicit edge status categories.** Their `CausalDiscoveryResult`
   separates `directed_edges`, `undirected_edges`, `uncertain_edges`, and
   `conflicted_edges`, with `provenance="estimated"` on all results and a
   `DiscoveryMetadata` record of assumptions. Our `GraphView` exposes only
   directed edges + confidence; we silently convert CPDAG undirected edges to
   both directions (necessary for metric comparability with the authors). Their
   framing is more honest about what the data can identify. We cannot retro-fit
   this into stored JSON without re-deriving the CPDAG (which risks the headline
   near freeze), but it is the single best methodological idea in their repo.

2. **shreesanth-78 — decision-time isolation in the Intervention Court.** Their
   recommenders receive only pre-decision telemetry (`optimizer.known_at`); the
   ground-truth simulator is consulted only in `court.judge`, after every
   recommendation is fixed. We already do the equivalent — same exogenous noise
   applied to the true SCM for every method (`scripts/run_synth.py` lines 87-88) —
   but their explicit protocol framing plus "no_incident" exclusion (incidents
   with no risk to prevent are reported separately) is a sharper way to present it.

3. **shreesanth-78 — seeded forks for ground truth.** Their simulator can fork a
   run with the same seed to reveal counterfactual outcomes. This is the same
   principle as our common-random-numbers evaluation, but their "fork" framing
   makes it legible to a judge in one sentence.

4. **shreesanth-78 — event windows with magnitude and jittered incidents.**
   `Event(kind, start, end, magnitude)` plus `make_incident` jitters magnitudes by
   U(0.8,1.0) and shifts windows by up to 60 minutes. Our Chambers data has no
   event columns, so this does not transfer; but for any future event-log dataset
   this is a clean design.

5. **nayanjain24 — metadata as a first-class output.** Every discovery result
   carries algorithm, alpha, sample size, assumptions, limitations. Our
   result JSONs carry protocol blocks but not a per-result assumptions list.
   Cheap to add in future, not adopted now (freeze).

**Conclusion from reading:** their stronger demos come from *presentation of
protocol* (explicit edge status, decision-time isolation, seeded forks), not from
better learners. We already do the substance of 2 and 3; 1 and 5 are honest
improvements we would adopt with more time. Nothing here beats real ground truth.
