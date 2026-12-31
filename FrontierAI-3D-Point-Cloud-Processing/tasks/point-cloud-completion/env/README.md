# 运行环境

所有命令从 `point-cloud-completion/` 运行。轻量测试和正式复现使用分开的 Python 环境。

## CPU 自检与评分

使用 Python 3.9–3.12、NumPy 和 SciPy。已有准备好的 `targets` 及清单时，独立评分无需 PyTorch、Open3D 或 GPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r env/requirements.txt
bash smoke.sh
```

自检在临时目录生成合成点云，覆盖固定采样、补零、镜像插值、预测读写、双向距离、F1 边界和类平均。检查缺漏、额外文件、符号链接、非有限值、错误维度、类型和尾随数据。完成后自动清理。

## Hyper-PCN 训练与推理

Ubuntu 22.04 x86-64，Python 3.9，CUDA Toolkit 11.8，GCC/G++ 9，Git、GNU coreutils、两张 A100。训练用两卡，推理用一张。先准备好 CUDA 工具链、编译器和 GPU 驱动。

```bash
conda create -y -n hyper-pcn python=3.9 pip
conda activate hyper-pcn
export CUDA_HOME=/usr/local/cuda-11.8
bash env/setup_gpu.sh
```

脚本下载并核对 [Hyper-PCN 固定版本](https://github.com/Rinfly/Hyper-PCN/tree/e890be8653af8ac55ee73d573936d50d461e80e5)，安装 PyTorch 2.1.1、torchvision 0.16.1、[上游依赖](https://github.com/Rinfly/Hyper-PCN/blob/e890be8653af8ac55ee73d573936d50d461e80e5/requirements.txt)及 SciPy 1.13.1。正式环境采用作者的 NumPy 1.26.0 和 Open3D 0.18.0。编译 Chamfer 与 PointNet++ 扩展时，仅在临时副本中将目标架构设为 A100 的 `8.0`。最后检查核心模块导入和 CUDA 可用性。

仅准备数据时，也可在 Python 3.9 环境单独执行 `bash env/fetch.sh` 并安装 `numpy==1.26.0 open3d==0.18.0`。准备数据后，CPU 基线与评分可直接读取 NumPy 文件。
