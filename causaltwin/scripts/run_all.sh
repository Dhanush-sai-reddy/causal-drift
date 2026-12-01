#!/usr/bin/env bash
# scripts/run_all.sh - regenerate every results JSON with timing.
# Run from the project root:  PYTHONWARNINGS=ignore bash scripts/run_all.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

log() { echo "[$(date +%H:%M:%S)] $*"; }

run_stream_a() {
  log "=== Stream A: synthetic pump (run_synth.py) ==="
  local start=$(date +%s)
  PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/run_synth.py
  log "Stream A done in $(( $(date +%s) - start ))s"
}

run_stream_b_validation() {
  log "=== Stream B: causRCA validation (eval_real.py) ==="
  local start=$(date +%s)
  PYTHONWARNINGS=ignore .venv/bin/python -c "
import sys; sys.path.insert(0,'causaltwin')
from src import eval_real
eval_real.run_all(subsystem='hydraulics', seed=0)
"
  log "Stream B validation done in $(( $(date +%s) - start ))s"
}

case "${1:-all}" in
  a) run_stream_a ;;
  b) run_stream_b_validation ;;
  all|*)
    run_stream_a
    run_stream_b_validation
    ;;
esac
log "ALL DONE. Results in causaltwin/results/"
