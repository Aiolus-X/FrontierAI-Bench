#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0
repo="$PWD/env/R2"
if [ ! -d "$repo" ]; then
  git init -q "$repo"
fi
if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$repo" fetch --depth 1 https://github.com/DengH293/R2.git "$rev"
  git -C "$repo" checkout --detach "$rev"
fi
if [ "$(git -C "$repo" rev-parse HEAD)" != "$rev" ]; then
  echo "Unexpected R2 revision in $repo (expected $rev)" >&2
  exit 1
fi
cd "$repo"
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools==75.8.0 wheel==0.45.1 packaging==24.2 ninja==1.11.1.3 psutil==6.1.1 \
  numpy==1.26.4 scipy==1.15.2 tqdm==4.67.1
python -m pip install spconv-cu120==2.3.6 cumm-cu120==0.4.11
python -m pip install --only-binary=:all: -f https://data.pyg.org/whl/torch-2.5.0+cu124.html \
  torch-cluster==1.6.3 torch-scatter==2.1.2
export MAX_JOBS=${MAX_JOBS:-4}
python -m pip install --no-build-isolation flash-attn==2.7.3
python -m pip install --no-build-isolation ./third_party/pointops
python -m pip install --no-deps -e .
python - <<'PY'
import torch
from r2.models import R2
from r2.engines import eval_3dmatch
from flash_attn import flash_attn_varlen_qkvpacked_func
from pointops._C import farthest_point_sampling_cuda, knn_query_cuda
if not torch.cuda.is_available():
    raise SystemExit("NVIDIA CUDA device unavailable")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
