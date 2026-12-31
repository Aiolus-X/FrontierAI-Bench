#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled OMP_NUM_THREADS=1
case "${1:-gpu}" in
  cpu) python baseline/cpu.py train && python baseline/cpu.py predict ;;
  gpu) python baseline/official.py ;;
  *) echo "usage: bash baseline/run.sh [gpu|cpu]" >&2; exit 2 ;;
esac
