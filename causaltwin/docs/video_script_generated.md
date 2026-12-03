# CausalTwin: video script (GENERATED)

This is generated from `docs/demo_steps.json`. Do not edit it by hand and do not treat it as a second script: the stage script is `docs/presenter_script_kokoro.md`. Both are checked by `scripts/verify_presenter_script.py`.

**Voice:** Kokoro-82M (af_heart), pace 1.22. Generated from `docs/demo_steps.json` by `scripts/make_presenter_audio.py`.
**Length:** about 4.6 minutes of narration.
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

SAY: "Here is the result we are working toward. The baseline's advice was tested by the experimenters: one hundred and eight rows, one hundred and eight failures. I will show you why."

ACTION: {"type": "tab", "name": "5 Hardware"}
ACTION: {"type": "scroll_to", "text": "108/108 failures"}
ACTION: {"type": "pause", "ms": 700}
ACTION: {"type": "tab", "name": "2 What-if"}

## Step 06: decoy

SAY: "Now select fan rpm. It is controllable, so it looks like a lever, but it is not an ancestor of failure. P failure stays at 0.0622 at every slider position, so the fix engine excludes it."

ACTION: {"type": "select", "label": "Lever", "value": "fan_rpm"}
ACTION: {"type": "pause", "ms": 700}

## Step 07: fix

SAY: "The fix engine searches controllable ancestors for the cheapest fix under the cap. It lowers speed by thirty percent and valve by thirty percent. Cost 3.62, and the fixed system is predicted never to fail."

ACTION: {"type": "tab", "name": "3 Fix"}
ACTION: {"type": "pause", "ms": 700}

## Step 08: scoreboard

SAY: "The verification runs on the true system, reusing the same noise as the original failure. The causal fix works in all 641 cases. Correlation gets 99.5 percent. ML recourse gets 5.6 percent, because it picks a decoy."

ACTION: {"type": "tab", "name": "4 Scoreboard"}
ACTION: {"type": "pause", "ms": 800}

## Step 09: sachs

SAY: "A second real dataset: Sachs 2005, single cell signalling, a published network of twenty edges. The standard PC default on the same data reaches directed F1 0.3478, with structural Hamming distance 57. CausalTwin's stability selection reaches 0.4651 and 24."

ACTION: {"type": "pause", "ms": 400}

## Step 10: innovation

SAY: "Three contributions, named on this slide: counterfactual arm verification, dead-zone detection, and size-aware learner routing."

ACTION: {"type": "pause", "ms": 400}

## Step 11: deadzone

SAY: "Dead-zone detection explains why the industrial benchmark is hard for a reason the paper does not say. Eight of the seventeen hydraulics variables are never recorded in normal production, and seven of the nine present ones never move. Sixteen of eighteen expert edges are structurally unidentifiable from that data. A conditional independence test on a constant carries no signal, so zero here is correct, not broken."

ACTION: {"type": "pause", "ms": 400}

## Step 12: hardware

SAY: "Real hardware now: the Causal Chambers wind tunnel, ETH Zurich, published in 2025. Twenty eight randomised experiments, thirty two variables, forty two ground truth edges. CausalTwin recovers forty one with the right direction. Directed F1 0.988, one edge wrong."

ACTION: {"type": "tab", "name": "5 Hardware"}
ACTION: {"type": "scroll_to", "text": "learned edges"}
ACTION: {"type": "pause", "ms": 800}

## Step 13: hardware_truth

SAY: "This checkbox reveals the authors' full edge list against ours. Forty one of forty two recovered with the right direction. One missed, zero extra."

ACTION: {"type": "checkbox", "label": "Show ground truth (the authors' edge list)", "value": true}
ACTION: {"type": "pause", "ms": 900}

## Step 14: hardware_fix

SAY: "The fix engine on hardware. Failure risk at the reference arm is 0.1245. One intervention: cut inlet load from 1 to 0.406. Cost 0.60. Predicted failure 0.0498, under the five percent cap, and the predictive evaluator puts it at 0.0046."

ACTION: {"type": "checkbox", "label": "Show ground truth (the authors' edge list)", "value": false}
ACTION: {"type": "scroll_to", "text": "Discovered fix"}
ACTION: {"type": "pause", "ms": 800}

## Step 15: hardware_arms

SAY: "This is Counterfactual Arm Verification. Each method proposes a fix from its own information, but every proposal is scored by a model it did not use to choose it, then matched against a real randomised arm. The correlation baseline's own model says the risk is zero. One hundred and eight rows, and it failed every single one. Our fix was checked against the real low load arms: zero failures in two of three."

ACTION: {"type": "scroll_to", "text": "The experimenters already ran"}
ACTION: {"type": "pause", "ms": 1200}

## Step 16: uncertainty

SAY: "We resampled our own recordings, twenty draws each. Coolant clears the published baseline in twenty of twenty draws. Probe clears it in six of twenty, and individual resamples reach 0.4737, above our 0.4500 headline. We publish the spread, not just the best case. The held out arm scoreboard fails its preregistered ship rule. Hard interventions only, and no hidden confounders assumed."

ACTION: {"type": "pause", "ms": 400}

## Step 17: repro

SAY: "This replay steps through twenty eight recorded experiments from the archive, not a live feed. Learners are chosen by node count, before any score is inspected. Every number here is re-derived from result JSON files by verifiers that fail the build on any mismatch. No language model, no API key."

ACTION: {"type": "tab", "name": "6 Live view"}
ACTION: {"type": "pause", "ms": 600}
ACTION: {"type": "slider", "label": "Replay step", "value": 28}
ACTION: {"type": "pause", "ms": 800}

## Step 18: limits

SAY: "The full list of limits, including the negative results, is on this slide."

ACTION: {"type": "pause", "ms": 400}

## Step 19: close

SAY: "One caveat, stated plainly. The wind tunnel identifies direction by construction, so 0.988 measures effect detection, not structure discovery. The graph is the product. The fix is the proof."

ACTION: {"type": "tab", "name": "5 Hardware"}
ACTION: {"type": "scroll_to", "text": "learned edges"}
ACTION: {"type": "pause", "ms": 800}
