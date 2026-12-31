# 运行环境

在任务根目录执行。建议为每个任务使用独立的 Python 3.10 虚拟环境。

## CPU 评分与小规模检查

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r env/requirements.txt
bash smoke.sh
~~~

smoke.sh 在临时目录生成合成原始数据，依次执行数据准备、CPU 预测、独立计分，并验证缺件、额外文件、非有限坐标、行数及列数错误会被拒绝。结束后自动清理。

## GPU 基线

需要 Linux x86_64、A100、CUDA Toolkit 11.8（含 nvcc）、兼容驱动、Git、GCC/G++ 11 和可访问软件源的网络。请从干净的 Python 3.10 环境执行。安装脚本先取得固定提交，检查版本，再在临时目录编译面向 sm_80 的扩展。

~~~bash
bash env/install_gpu.sh
~~~

模型使用 [ASDN 43704a0](https://github.com/git-guocc/ASDN/tree/43704a0b1601b3b2a18d8d0e32cfc9e59638d592)、PyTorch 2.3.1、PyTorch3D 0.7.7、PyTorch Lightning 2.4.0、PyG 2.6.1、Chamfer3D 和 pointops。临时构建副本将 Chamfer3D 的 sm_75 改为 sm_80。原始源码、权重和数据不随本任务包分发。仅运行 bash env/fetch.sh 可单独取回固定版本至 .cache/upstream。
