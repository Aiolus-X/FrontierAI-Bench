# 环境

## 数据准备、CPU 自检及评分

在任务根目录用 Python 3.11 或 3.12 新建虚拟环境，激活后运行 `bash env/setup.sh`，再运行 `bash smoke.sh`。无需下载数据或编译 CUDA 扩展。

## V-DETR 训练与推理

单独使用 Linux、CUDA 11.3 开发环境和 Conda。以下命令对应[官方安装说明](https://github.com/V-DETR/V-DETR/tree/9062d75fe2c91e5d4a771b5325483fc330a3e827#installation)，需要匹配的 C++ 编译器和 nvcc。

~~~bash
bash baseline/checkout.sh env/upstream
conda create -n rsi-vdetr -y python=3.8 openblas-devel -c conda-forge
conda activate rsi-vdetr
python -m pip install 'setuptools<70' wheel
python -m pip install -f https://download.pytorch.org/whl/torch_stable.html torch==1.12.1+cu113 torchvision==0.13.1+cu113
python -m pip install -r env/upstream/requirements.txt pandas==1.3.5 'Cython<3' 'timm==0.6.13' 'wandb==0.15.12'
git clone -b v0.5.4 --depth 1 https://github.com/NVIDIA/MinkowskiEngine.git env/MinkowskiEngine
(cd env/MinkowskiEngine && python setup.py install --blas_include_dirs="$CONDA_PREFIX/include" --blas=openblas)
python -m pip install mmcv-full==1.6.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
(cd env/upstream/third_party/pointnet2 && python setup.py install)
(cd env/upstream/utils && python cython_compile.py build_ext --inplace)
python -c 'import torch, MinkowskiEngine, mmcv.ops; assert torch.cuda.device_count() >= 8'
~~~

上游源码固定到指定提交。不要把数据放进仓库。旧版 PyTorch、MinkowskiEngine 与编译器的兼容性需在目标机器确认。
