#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
export PC_DATA="$d/bench" PC_RESULT="$d/result" PC_WORK="$d/run"
python tests/fixture.py "$d"
python data/prepare.py --raw "$d/input" --fixture
bash baseline/run.sh cpu
python evaluator/score.py --result-dir "$PC_RESULT" --fixture
if python evaluator/score.py --result-dir "$PC_RESULT" > /dev/null 2>&1; then
    echo 'fixture accepted in official mode' >&2; exit 1
fi
python tests/metrics.py
