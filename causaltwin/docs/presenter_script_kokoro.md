# CausalTwin: full presenter script

**Voice:** Kokoro-82M, neutral, pace 1.05. Read only the lines marked SAY.
**Length:** about 4 minutes 30 seconds.
**Rule:** every number comes from a result JSON. Say "competitive with", not
"beats", for the published baselines. No claims about other teams.

## 0:00-0:20: the question

SAY: "A machine breaks. Correlation tells you what changed. It does not tell you what to turn. A normal model says the pump has an 82 percent chance of failing, and stops there. I am going to show you how to find the cause, test a fix, and prove it on hardware."

ACTION: title slide, then tab 1 Graph.

## 0:20-0:50: the graph and the decoys

SAY: "I learn the graph from data. Edge thickness is confidence, and green edges match the truth. Look at temperature. It moves with failure but has no causal path to it. Fan rpm is operator controllable and also does nothing. Both are decoys. On the synthetic machine I recover the exact graph. Structural Hamming distance zero, directed F1 one."

ACTION: point to gray temp and fan_rpm. Show the four metrics.

## 0:50-1:15: ask a what-if question

SAY: "Now I ask what happens under an intervention. Lower speed by ten percent, and predicted failure goes from 0.0595 to 0.0746. Push it to plus thirty percent, and it goes to 0.9623. Fan rpm stays flat at every setting. That is do-calculus on a fitted model, not a correlation scrolled across a dashboard."

ACTION: drag the speed slider, then select fan_rpm and show the flat line.

## 1:15-1:45: the fix and its proof

SAY: "The fix engine searches the controllable ancestors and picks the cheapest intervention under the cap. Lower speed by 30 percent and valve by 30 percent. Cost 3.62, risk 0.059 to zero. I verify it on the true system, reusing the same noise as the original failure. The causal fix works in all 641 cases. Correlation gets 99.5 percent because speed is a real cause. ML recourse gets 5.6 percent because it picks a decoy."

ACTION: tab 3 Fix, then tab 4 Scoreboard.

## 1:45-2:05: a second real dataset

SAY: "On Sachs 2005 single cell signalling, a real dataset with a published network, my stability selection method reaches directed F1 0.4651 against 0.3478 for the standard PC default on the same data. Structural Hamming distance drops from 57 to 24. Below the best neural pipelines, honestly reported."

ACTION: show `results/sachs_benchmark.json` or the deck slide.

## 2:05-2:20: why the industrial baseline is hard

SAY: "On the CNC lathe, the published benchmark is hard for a reason the paper does not say. Eight of the 17 hydraulics variables are never recorded during normal production. A conditional independence test on a constant has no signal. Zero there is the correct answer, not a broken pipeline. On fault injected data we are competitive with the published PC baseline on all three subsystems, without pooling the two regimes."

ACTION: show the dead-zone figure and the scoreboard regime table.

## 2:20-3:00: real hardware

SAY: "Here is the Causal Chambers wind tunnel. Nature Machine Intelligence, 2025. Twenty eight randomised experiments, 32 measured variables, 42 ground truth edges. My learner recovers 41 with the right direction. Directed F1 0.988, one edge wrong, and I can show you the one edge. Failure risk starts at 0.1245. I find one intervention: cut inlet load from 1 to 0.406. Cost 0.60. Predicted failure 0.0498, under the cap of 0.05."

ACTION: tab 5 Hardware. Flip the ground-truth checkbox on the single missed edge.

## 3:00-3:30: the result no simulator can give

SAY: "The correlation baseline recommends turning the microphone trim down. Its own model says the risk is zero. The experimenters already ran that exact arm. One hundred and eight rows. It failed one hundred and eight times. Our recommendation was checked against the real low load arms, where failure was zero in two of three experiments."

ACTION: point at the red banner and the arm verification table. Pause two seconds.

## 3:30-3:50: uncertainty, including the loss

SAY: "I resampled our own recordings. Coolant holds in 20 of 20 draws. Probe holds in 6 of 20, so our headline is the most optimistic draw and we publish that too. The held out arm scoreboard fails its preregistered ship rule. These are limitations, and they are on the scoreboard."

ACTION: show uncertainty figure and limitations.

## 3:50-4:15: reproducibility

SAY: "Every number in this deck is re-derived from result JSON files by two verifiers that fail the build on any mismatch. The whole project reproduces from a clean clone in about five minutes. There is no LLM in the pipeline. No API key, no inference time network call, no model download."

ACTION: show the verifier output in the terminal.

## 4:15-4:30: close

SAY: "One caveat, stated plainly. The wind tunnel identifies direction by construction, so it tests effect detection, not structure discovery. The graph is the product. The fix is the proof."

ACTION: back to title.

## If asked for one sentence

SAY: "The baseline's advice was not a theory. It was an experiment. They ran it. It failed 108 times out of 108."

## Delivery notes

1. Do not say "nobody else" or "competitor". The published baselines are from papers we did not verify.
2. Keep the 3:00-3:30 block even if running long. It is the evidence no simulator can give.
3. If the browser fails, open the PNGs in `results/figures/` and keep speaking.
4. All figures are in `causaltwin/results/figures/`. All numbers are in `causaltwin/results/*.json`.
