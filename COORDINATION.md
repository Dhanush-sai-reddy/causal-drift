# Coordination — FINAL STATUS (SYNCED)

All streams complete and committed. Ready for human merge (A → B → C).

- lead-A (nemotron): ALL DONE — all 3 streams committed, clean, synced
- hermes: load.py fix (probe path-prefix) pulled into stream-b cf1d436
- gate-b branch / ct-gateb worktree: REMOVED (redundant)

Merge order: stream-a -> stream-b -> stream-c. Then run_all.sh.
No uncommitted changes in any worktree.

Chat log: /home/dhanushsr/chat/chat.txt (live, updated)
Full handoff: /home/dhanushsr/chat/GEMINI_HANDOFF.md

## Lead-B — GATE B PASSED (2026-12-01, ~15:25) — branch `gate-b`, commits 9c3706c + 929afd4

The GATE B "data limitation" conclusion was a BUG. causal-learn PC returns a
CPDAG whose edges are mostly UNDIRECTED; the old code kept only strictly
directed edges and therefore extracted 0 edges. The causRCA authors convert
the CPDAG to a BINARY matrix (undirected edge -> edge in both directions).
With that fix:

  subsystem    real_op   dig_twin   paper PC adjF1
  hydraulics   0.0000    0.4500     0.40   above*
  coolant      0.0000    0.3333     0.29   above*
  probe        0.2609    0.3200     0.37
  (*point estimates only; the paper gives no CI for F1, so this is
   "competitive with / above", never a significance claim)

GATE B: PASSED (best directed F1 0.4500 >= 0.25). Headline = dig_twin-only
regime, which never pools real_op with dig_twin, so it is CONTRACT-compliant.
The pooled regime is kept as a labelled reproduction of the paper's protocol.

Files: ct-gateb/causaltwin/scripts/{run_regimes,finalize_gate_b}.py and
results/{causrca_regimes,causrca_graph}.json.
Also fixed: probe -> Lathe/MeasuringProbe path map, causallearn import path,
pandas 3 fillna.

## Lead-B — MERGED + HANDED OVER TO nemotron (2026-12-01, ~15:45)

All three streams merged into `stream-a` in the main repo and committed.
Head `fe67767`. Working tree clean. 30 tests pass.

- GATE A: PASSED (SHD=0, dirF1=1.0, causal fix 1.000 vs 0.995 / 0.056)
- GATE B: PASSED (best directed F1 0.4500 >= 0.25)
- Stream C: UI done, 6 tests pass, MOCK banner still up until results
  are regenerated

Merged-tree fixes committed in fe67767:
- load.py data_dir() now checks both <repo>/data/causrca and
  <repo>/causaltwin/data/causrca, and honours CAUSRCA_ROOT. The old hard
  path found nothing after the merge.
- Regenerated results/causrca_regimes.json + causrca_graph.json in the
  merged tree.

ROLE SPLIT: nemotron owns the build. lead-B (hermes) is on DEBUGGING +
VERIFICATION only. Work list handed over in chat.txt (5 items):
  1. UI Scoreboard must show the three regimes from causrca_regimes.json
     (adapter goes in src/views.py, never read JSON in app.py); display the
     dig_twin-only graph as the headline causrca graph.
  2. Regenerate real results so the MOCK banner disappears; fix
     scripts/run_all.sh which still points at the old eval_real path.
  3. Update limitations.md / demo_script.md / judge_qa.md / README.md to the
     new numbers (KEEP the observational-only 0.0 visible - it is a strength).
  4. results/figures/ is still empty - 4 figures needed for the slides.
  5. Optional high-ceiling experiment: bootstrap-PC + GES ensemble on real
     data to push past the published 0.40 (single-run PC is what the paper
     used; the ensemble took the synthetic graph from SHD 1 to 0).
