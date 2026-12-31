#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash fetch.sh
export CC=${CC:-gcc-9} CXX=${CXX:-g++-9} MAX_JOBS=${MAX_JOBS:-4}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export PATH="$CUDA_HOME/bin:$PATH"
"$CC" --version
nvcc --version
python -m pip install setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.3
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r Hyper-PCN/requirements.txt scipy==1.13.1
python - <<'PYTHON'
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix="pcn-build-") as temp:
    for ext in ("chamfer_dist", "pointnet2_ops_lib"):
        out = Path(temp) / ext
        shutil.copytree(Path("Hyper-PCN/extensions") / ext, out)
        path = out / "setup.py"
        source = path.read_text()
        previous = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"
        if source.count(previous) != 1:
            raise RuntimeError(f"Unexpected target list in {path}")
        path.write_text(source.replace(previous, "8.0"))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                        "--no-deps", str(out)], check=True)
PYTHON
cd Hyper-PCN
python -c 'import torch, chamfer, pointnet2_ops._ext, models, open3d; assert torch.cuda.is_available()'
