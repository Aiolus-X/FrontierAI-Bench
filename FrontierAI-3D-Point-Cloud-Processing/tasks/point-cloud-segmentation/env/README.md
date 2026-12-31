# 环境

## 数据准备、CPU 自检及评分

在任务根目录用 Python 3.11 或 3.12 新建虚拟环境，激活后执行 `bash env/setup.sh`，然后执行 `bash smoke.sh`。无需下载数据或编译 CUDA 扩展。

## LPFP 训练与推理

在 Linux、CUDA 11.3 开发环境中使用单独的 Conda 环境。下列命令沿用[作者环境](https://github.com/Javion1111/PointLiBR/blob/cba84bddef3c28fc262a134b3d88709f4a164998/install.sh)中与分割相关的部分，不执行其中删除旧环境的操作。

~~~bash
bash baseline/checkout.sh env/upstream
conda create -n rsi-lpfp -y python=3.7 ninja
conda activate rsi-lpfp
conda install -y pytorch=1.10.1 torchvision=0.11.2 cudatoolkit=11.3 -c pytorch -c nvidia
conda install -y pytorch-cluster pytorch-scatter pytorch-sparse -c pyg
conda install -y -c torch-points3d torch-points-kernels
python -m pip install torch-geometric==2.0.0 numpy==1.21.6
python -m pip install -r env/upstream/requirements.txt
for op in pointnet2_batch pointops; do
  (cd "env/upstream/openpoints/cpp/$op" && python setup.py install) || exit 1
done
(cd env/upstream/openpoints/cpp/subsampling && python setup.py build_ext --inplace)
python -c 'import torch, torch_scatter; assert torch.cuda.device_count() >= 4'
~~~

`env/upstream` 需保持固定 Git 版本，数据和工作目录放在上游仓库外。旧版 PyTorch 和编译器的兼容性需在目标 CUDA 机器确认。
