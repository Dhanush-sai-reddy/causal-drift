#!/usr/bin/env bash
# scripts/run_all.sh - regenerate every results JSON with timing.
# Run from the project root:  PYTHONWARNINGS=ignore bash scripts/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_stream_a() {
  log "=== Stream A: synthetic pump (run_synth.py) ==="
  local start=$(date +%s)
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py
  log "Stream A done in $(( $(date +%s) - start ))s"
}

run_stream_b_regimes() {
  log "=== Stream B: causRCA three-regime graph experiment (run_regimes.py) ==="
  local start=$(date +%s)
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_regimes.py
  log "Stream B regimes done in $(( $(date +%s) - start ))s"

  log "=== Stream B: finalize Gate B (finalize_gate_b.py) ==="
  local start2=$(date +%s)
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/finalize_gate_b.py
  log "Stream B Gate B finalized in $(( $(date +%s) - start2 ))s"
}

run_extra_benchmarks() {
  log "=== Extra benchmarks: Sachs 2005 + Causal Chambers ==="
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_sachs.py
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_chamber.py
  log "Extra benchmarks done"
}

case "${1:-all}" in
  a) run_stream_a ;;
  b) run_stream_b_regimes ;;
  c) run_extra_benchmarks ;;
  all|*)
    run_stream_a
    run_stream_b_regimes
    run_extra_benchmarks
    ;;
esac
log "ALL DONE. Results in causaltwin/results/"
