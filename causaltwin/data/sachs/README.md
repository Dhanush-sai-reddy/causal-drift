# Sachs et al. (2005) flow-cytometry data

Source: Sachs, Perez, Pe'er, Lauffenburger, Nolan, "Causal protein-signaling
networks derived from multiparameter single-cell data", *Science* 308:523-529,
2005. Downloaded through the `pgmpy` dataset mirror
(`pgmpy.datasets.sachs.SachsContinuousJittered`, 7466 rows × 20 columns).

- 11 phosphoprotein columns used for structure learning:
  `raf, mek, plc, pip2, pip3, erk, akt, pka, pkc, p38, jnk`.
- 9 experimental-condition columns are present but ignored during learning, so
  no intervention labels leak into the graph.
- Ground truth: 20 directed edges, `sachs_ground_truth.txt` (pgmpy DAG object)
  and the expert-knowledge list in `sachs_expert_knowledge.txt`. The same
  20-edge list is hard-coded in `scripts/run_sachs.py` so the score is auditable.
- Protocol caveat: all 7466 rows are pooled, including intervention conditions.
  This is the standard Sachs benchmark protocol, and it is stated in the result
  JSON rather than hidden.

Reproduce with `scripts/run_sachs.py`.
