#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash env/fetch.sh
src=$PWD/.cache/upstream
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.0
command -v nvcc >/dev/null
python -m pip install -r env/requirements.txt setuptools==69.5.1 wheel==0.43.0 ninja==1.11.1.1 iopath==0.1.10 fvcore==0.1.5.post20221221
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install pytorch-lightning==2.4.0 torchmetrics==1.4.3 tensorboard==2.17.1 torch-geometric==2.6.1 pandas==2.2.3 point-cloud-utils==0.31.0 einops==0.8.0
python -m pip install --no-index --find-links 'https://data.pyg.org/whl/torch-2.3.0+cu118.html' torch-cluster==1.6.3 torch-scatter==2.1.2 torch-sparse==0.6.18
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.7'
build=$(mktemp -d .cache/compile.XXXXXX)
trap 'rm -rf "$build"' EXIT
cp -R "$src/Chamfer3D" "$src/pointops" "$build/"
sed -i 's/sm_75/sm_80/g' "$build/Chamfer3D/setup.py"
for module in Chamfer3D pointops; do
  (cd "$build/$module" && python -m pip install --no-build-isolation --no-deps .)
done
(cd "$src" && python -c 'from models.denoiseCD import DenoiseNetCD')
