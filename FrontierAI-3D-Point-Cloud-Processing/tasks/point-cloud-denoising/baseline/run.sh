#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
if [[ "$#" == 0 ]]; then
  [[ -d data/prepared/inputs ]] || { echo "See data/README.md" >&2; exit 1; }
  bash env/fetch.sh
  python "$PWD/baseline/model.py" train
  python "$PWD/baseline/model.py" infer --result-dir "${RESULT_DIR:-$PWD/result}"
elif [[ "$1" == cpu ]]; then
  shift
  python baseline/cpu.py "$@"
else
  bash env/fetch.sh
  python "$PWD/baseline/model.py" "$@"
fi
