# 运行环境

正式训练使用 Linux x86-64、CPython 3.11、GNU coreutils（`timeout`）和一张 16 GB NVIDIA GPU，驱动需支持 CUDA 12.8。训练环境和只读数据可以预置在挂载卷上。`source.json` 中的 20 GB 指任务可写空间。

从 `image-classification/` 执行以下命令。GPU 版使用官方 CUDA 12.8 wheel，自带运行时。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r env/requirements.txt
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

本地 CPU 验证时，把第一条 pip 命令里的 `cu128` 换成 `cpu`，再安装同一份 requirements。训练入口可传 `--device cpu`。在容器中使用多进程 DataLoader 时请给 `/dev/shm` 留出至少 512 MiB，或用 `--workers 0`。

依赖组合见 [PyTorch 历史版本安装表](https://pytorch.org/get-started/previous-versions/#v291)。
