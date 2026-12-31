# 环境

## CPU 自检与独立评分

使用 Python 3.10 至 3.12，在任务根目录运行以下命令。依赖安装后可断网自检，无须权重、点云或 GPU。

```bash
python -m pip install -r env/requirements.txt
bash smoke.sh
```

## R² 训练与推理

使用独立的 Linux x86-64 环境、Python 3.10、CUDA 12.4 工具包、兼容的 C++ 编译器和支持 FlashAttention 2 的 NVIDIA GPU。需要 Git、curl 和 GNU coreutils 中的 timeout。

```bash
conda create -n r2-bench python=3.10 -y
conda activate r2-bench
nvidia-smi
nvcc --version
bash env/install_r2.sh
```

脚本下载固定提交 [0c67a22](https://github.com/DengH293/R2/tree/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0) 至 `env/R2`，安装 PyTorch 2.5.0+cu124、spconv、FlashAttention 和作者随附的 pointops，最后检查 GPU 与自定义算子的导入。GPU 环境按[作者说明](https://github.com/DengH293/R2/blob/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0/docs/INSTALL.md)使用 SciPy 1.15.2。独立 CPU 评分环境使用 SciPy 1.13.1。
