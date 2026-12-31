#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash env/fetch.sh
src=$PWD/.cache/upstream
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.0
command -v nvcc >/dev/null
python -m pip install -r env/requirements.txt setuptools==69.5.1 wheel==0.43.0 ninja==1.11.1.1 iopath==0.1.10 fvcore==0.1.5.post20221221
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install open3d==0.18.0 einops==0.8.0 transforms3d==0.4.2 termcolor==2.4.0 tensorboard==2.17.1 scikit-learn==1.5.2
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.4'
build=$(mktemp -d .cache/compile.XXXXXX)
trap 'rm -rf "$build"' EXIT
cp -R "$src/pointops" "$src/pointnet2_ops_lib" "$build/"
sed -i '/^os.environ\["TORCH_CUDA_ARCH_LIST"\]/d' "$build/pointnet2_ops_lib/setup.py"
for module in pointops pointnet2_ops_lib; do
  (cd "$build/$module" && python -m pip install --no-build-isolation --no-deps .)
done
(cd "$src" && PYTHONPATH="$src/pointnet2:$src" python -c 'from models.pointnet2_with_pcld_condition import PointNet2CloudCondition')
