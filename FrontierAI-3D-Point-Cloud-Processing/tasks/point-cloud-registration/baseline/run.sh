#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo="$PWD/env/R2"
result=result
if [[ $# -eq 2 && "$1" == "--result-dir" ]]; then
  result=$2
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash baseline/run.sh [--result-dir DIR]" >&2
  exit 2
fi
for file in registration.npz model.pt infer.py predict.py r2_adapter.py; do
  if [[ -e "$result/$file" ]]; then
    echo "Use a fresh --result-dir to preserve $result/$file" >&2
    exit 1
  fi
done
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R2_DATA_ROOT="${R2_DATA_ROOT:-$PWD/data/r2}"
if [[ ! -f "$R2_DATA_ROOT/pairs.json" || ! -d "$R2_DATA_ROOT/data/test" ]]; then
  echo "Run python data/prepare.py --fetch --clouds /path/to/3DMatch first" >&2
  exit 1
fi
R2_DATA_ROOT="$(cd "$R2_DATA_ROOT" && pwd)"
export R2_DATA_ROOT
if [[ ! -f "$repo/configs/r2_3dmatch_retrained.py" ]]; then
  echo "Install the pinned R2 environment with bash env/install_r2.sh" >&2
  exit 1
fi
if [[ -z "${R2_CHECKPOINT:-}" ]]; then
  budget=${REG_TIMEOUT_SECONDS:-108000}
  [[ "$budget" =~ ^[1-9][0-9]{0,5}$ && "$budget" -le 108000 ]] || { echo "Invalid time budget" >&2; exit 2; }
  python "$repo/scripts/prepare_masks.py" --config "$repo/configs/r2_3dmatch_retrained.py" --data-root "$R2_DATA_ROOT"
  mkdir -p "$PWD/baseline/outputs"
  R2_OUTPUT_DIR="$(mktemp -d "$PWD/baseline/outputs/run.XXXXXXXX")"
  export R2_OUTPUT_DIR
  status=0
  timeout --kill-after=30s "$budget" sh "$repo/scripts/train.sh" \
      -g 2 -d 3dmatch -c r2_3dmatch_retrained -b 8 -n indoor || status=$?
  if [[ "$status" == 124 ]]; then
    echo "Training deadline reached. Exporting the best completed validation." >&2
  elif [[ "$status" != 0 ]]; then
    exit "$status"
  fi
  R2_CHECKPOINT="$(python - <<'PY'
import os
from pathlib import Path
checkpoints = list(Path(os.environ["R2_OUTPUT_DIR"]).rglob("checkpoints/best_val.pth"))
if len(checkpoints) != 1:
    raise SystemExit("Expected exactly one best_val.pth in this run")
print(checkpoints[0])
PY
)"
else
  echo "Checkpoint-only check. Do not submit it as a fresh training run." >&2
fi
test -f "$R2_CHECKPOINT" || { echo "Missing checkpoint $R2_CHECKPOINT" >&2; exit 1; }
echo "Checkpoint $R2_CHECKPOINT"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
else
  export CUDA_VISIBLE_DEVICES=0
fi
python baseline/predict.py --data-root "$R2_DATA_ROOT" --result-dir "$result" \
  --checkpoint "$R2_CHECKPOINT" --r2-dir "$repo"
