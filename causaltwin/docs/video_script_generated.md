# CausalTwin: video script (GENERATED)

This is generated from `docs/demo_steps.json`. Do not edit it by hand and do not treat it as a second script: the stage script is `docs/presenter_script_kokoro.md`. Both are checked by `scripts/verify_presenter_script.py`.

**Voice:** Kokoro-82M (af_heart), pace 1.22. Generated from `docs/demo_steps.json` by `scripts/make_presenter_audio.py`.
**Length:** about 4.7 minutes of narration.
**Rule:** every number comes from a result JSON. Say "competitive with", not "beats", for the published baselines.

## Step 01: open

SAY: "A model can tell you a machine will fail and still leave you with nothing to turn. That gap is what CausalTwin closes: find the cause, pick the cheapest fix, then check it against an intervention somebody else actually ran."

ACTION: {"type": "scroll_to", "text": "Causal Graph"}
ACTION: {"type": "pause", "ms": 500}

## Step 02: graph

SAY: "CausalTwin learns the causal graph from data. Green endpoint pairs match the ground truth; thickness is confidence. Temperature moves with failure but has no causal path to it. Fan rpm is controllable and also does nothing. The synthetic graph is recovered exactly: structural Hamming distance zero."

ACTION: {"type": "scroll_to", "text": "SHD"}
ACTION: {"type": "pause", "ms": 900}

## Step 03: whatif_down

SAY: "Ask a counterfactual. Lower speed by ten percent: the model cuts speed from its parents and re-queries the simulator. With speed held, failure is 0.2596; at minus ten percent, 0.0746. That is an intervention, not a correlation."

ACTION: {"type": "tab", "name": "2 What-if"}
ACTION: {"type": "slider", "label": "Change (%)", "value": -10}
ACTION: {"type": "pause", "ms": 600}

## Step 04: whatif_up

SAY: "Push speed to plus thirty percent and predicted failure goes to 0.9623. The intervention propagates through the learned graph in one direction only."

ACTION: {"type": "slider", "label": "Change (%)", "value": 30}
ACTION: {"type": "pause", "ms": 600}

## Step 05: teaser

SAY: "Now the real data. First, the CNC lathe benchmark: this graph is learned from fault-injected recordings, with the observational-only dead zone kept separate."

ACTION: {"type": "select", "label": "Dataset", "value": "causRCA"}
ACTION: {"type": "tab", "name": "1 Graph"}
ACTION: {"type": "scroll_to", "text": "Directed F1"}
ACTION: {"type": "pause", "ms": 1000}

## Step 06: decoy

SAY: "Now select fan rpm. It is controllable, so it looks like a lever, but it is not an ancestor of failure. P failure stays at 0.0622 at every slider position, so the fix engine excludes it."

ACTION: {"type": "select", "label": "Dataset", "value": "Synthetic"}
ACTION: {"type": "tab", "name": "2 What-if"}
ACTION: {"type": "select", "label": "Lever", "value": "fan_rpm"}
ACTION: {"type": "pause", "ms": 700}

## Step 07: fix

SAY: "The fix engine searches controllable ancestors for the cheapest fix under the cap. It lowers speed by thirty percent and valve by thirty percent. Cost 3.62, and the fixed system is predicted never to fail."

ACTION: {"type": "tab", "name": "3 Fix"}
ACTION: {"type": "pause", "ms": 700}

## Step 08: scoreboard

SAY: "On the synthetic pump, we test each recommendation on the true system with the same noise as the original case. The causal fix succeeds in all 641 cases. Correlation reaches 99.5 percent; ML recourse only 5.6 percent."

ACTION: {"type": "tab", "name": "4 Scoreboard"}
ACTION: {"type": "scroll_to", "text": "Fix success rate"}
ACTION: {"type": "pause", "ms": 1200}

## Step 09: cnc_scoreboard

SAY: "On the CNC benchmark, fault-injected data is above the published PC baseline on two of three subsystems. Normal production is near constant, so it cannot support the same graph recovery."

ACTION: {"type": "scroll_to", "text": "causRCA Directed F1"}
ACTION: {"type": "pause", "ms": 1200}

## Step 10: sachs

SAY: "Second, Sachs single-cell signalling. On the same measurements and published network, our stability-selected PC reaches directed F1 0.4651 versus 0.3478 for the standard PC default; SHD falls from 57 to 24."

ACTION: {"type": "pause", "ms": 400}

## Step 11: innovation

SAY: "Our main innovation is counterfactual arm verification: compare a recommended fix with real interventions already run. We also audit when observational data cannot identify a graph, and choose established learners by subsystem size. We do not claim a new PC algorithm."

ACTION: {"type": "pause", "ms": 400}

## Step 12: deadzone

SAY: "The CNC limitation matters: eight of seventeen hydraulics variables never appear in normal production, and seven of the nine present variables never move. We report that regime as unidentifiable, rather than claiming a successful graph from constant data."

ACTION: {"type": "pause", "ms": 400}

## Step 13: hardware

SAY: "Now the third real dataset: the Causal Chambers wind tunnel at ETH Zurich. From twenty eight randomised experiments, our effect test recovers 41 of 42 published edges, with directed F1 0.988. This tests effects; direction is identified by the experiment design."

ACTION: {"type": "tab", "name": "5 Hardware"}
ACTION: {"type": "scroll_to", "text": "learned edges"}
ACTION: {"type": "pause", "ms": 800}

## Step 14: hardware_truth

SAY: "This checkbox reveals the authors' full edge list against ours. Forty one of forty two recovered with the right direction. One missed, zero extra."

ACTION: {"type": "checkbox", "label": "Show ground truth (the authors' edge list)", "value": true}
ACTION: {"type": "pause", "ms": 900}

## Step 15: hardware_fix

SAY: "The fix engine on hardware. Failure risk at the reference arm is 0.1245. One intervention: cut inlet load from 1 to 0.406. Cost 0.60. Predicted failure 0.0498, under the five percent cap, and the predictive evaluator puts it at 0.0046."

ACTION: {"type": "checkbox", "label": "Show ground truth (the authors' edge list)", "value": false}
ACTION: {"type": "scroll_to", "text": "Discovered fix"}
ACTION: {"type": "pause", "ms": 800}

## Step 16: hardware_arms

SAY: "Here is the real intervention check. The correlation baseline predicts zero risk for its recommendation. The experimenters ran that arm: all 108 rows failed. Our lower-load recommendation was checked against real low-load arms, with zero failures in two of three experiments."

ACTION: {"type": "scroll_to", "text": "The experimenters already ran"}
ACTION: {"type": "pause", "ms": 1200}

## Step 17: uncertainty

SAY: "We resampled our own recordings, twenty draws each. Coolant clears the published baseline in twenty of twenty draws. Probe clears it in six of twenty, and individual resamples reach 0.4737, above our 0.4500 headline. We publish the spread, not just the best case. The held out arm scoreboard fails its preregistered ship rule. Hard interventions only, and no hidden confounders assumed."

ACTION: {"type": "pause", "ms": 400}

## Step 18: repro

SAY: "This replay steps through twenty eight recorded experiments from the archive, not a live feed. Learners are chosen by node count, before any score is inspected. Every number here is re-derived from result JSON files by verifiers that fail the build on any mismatch. No language model, no API key."

ACTION: {"type": "tab", "name": "6 Live view"}
ACTION: {"type": "pause", "ms": 600}
ACTION: {"type": "slider", "label": "Replay step", "value": 28}
ACTION: {"type": "pause", "ms": 800}

## Step 19: limits

SAY: "The full list of limits, including the negative results, is on this slide."

ACTION: {"type": "pause", "ms": 400}

## Step 20: close

SAY: "One caveat, stated plainly. The wind tunnel identifies direction by construction, so 0.988 measures effect detection, not structure discovery. The graph is the product. The fix is the proof."

ACTION: {"type": "tab", "name": "5 Hardware"}
ACTION: {"type": "scroll_to", "text": "learned edges"}
ACTION: {"type": "pause", "ms": 800}
