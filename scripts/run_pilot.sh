#!/bin/zsh
# Runs the full pilot in sequence: smoke test -> branching (Exp 1-2) -> equal compute (Exp 3).
# Stops at the first failure. Every step is resumable, so rerunning skips finished images.
# Keep the Mac plugged in with the lid open; caffeinate prevents idle sleep.
set -e
setopt pipefail
cd "$(dirname "$0")/.."
LOG=results/pilot_run.log
mkdir -p results
for exp in smoke_test branching equal_compute; do
  echo "=== $exp start $(date)" | tee -a "$LOG"
  caffeinate -i .venv/bin/python "experiments/$exp.py" 2>&1 | grep --line-buffered -vE "Loading weights|it/s\]" | tee -a "$LOG"
  echo "=== $exp done $(date)" | tee -a "$LOG"
done
