# Hyper-PCN

[原作者代码](https://github.com/Rinfly/Hyper-PCN/tree/e890be8653af8ac55ee73d573936d50d461e80e5) · [训练配置](https://github.com/Rinfly/Hyper-PCN/blob/e890be8653af8ac55ee73d573936d50d461e80e5/cfgs/PCN_models/Hyper_PCN.yaml) · [论文](https://rinfly.com/assets/pdf/hyper-pcn.pdf#page=6)

## 正式复现

在任务根目录按[环境](../env/README.md)和[数据准备](../data/README.md)安装依赖并设置数据路径。默认使用 0、1 号 GPU，可设置 `CUDA_VISIBLE_DEVICES`。

```bash
bash baseline/run.sh
python evaluator/score.py
```

| 参数 | 设置 |
| --- | --- |
| 训练采样 | 随机视角，随机抽取 2,048 点，局部与完整点云同步随机镜像 |
| 模型 | Hyper_PCN，逐级上采样倍率为 2 和 8，保留最后一级输出 |
| 优化 | AdamW，权重衰减 0.0005，多级 CD-L1 之和 |
| 学习率 | 前 20 轮预热至 0.0002，随后余弦衰减至 0.00001 |
| 批量 | 双卡合计 32，丢弃尾批，每轮 905 步 |
| 轮次 | 随机种子 0，训练轮次 0 至 420，首尾均计入 |
| 选模 | 在验证集上选 CD-L1 最低的权重 |

`configure.py` 在 `env/Hyper-PCN/cfgs/FrontierPCN/` 生成单独配置，保留原始 YAML。作者配置默认将验证指向 `test`，本任务改用 `val`。训练进程内所有评估配置均只指向 `val`。由独立推理脚本逐物体读取固定的测试输入。官方实现的 CD-L1 在部分情况下会过滤坐标和为零的点，本评分器对固定大小输出的全部点计分。

`run.sh` 使用 GNU timeout 控制训练时长，取 `experiments/Hyper_PCN/FrontierPCN/<本次运行>/ckpt-best.pth`。到时若尚无完整验证权重则退出并报错。模型文件、推理入口及测试集预测写入 `result/`。为防止混用实验，重复运行请指定新目录。

```bash
PCN_TIMEOUT_SECONDS=14400 bash baseline/run.sh --result-dir runs/short
python evaluator/score.py --result-dir runs/short
```

## 从已有验证权重重新导出

以下命令中的权重应来自本次 PCN 训练。`infer.py` 严格加载 `base_model`，在评估模式下读取最后一级输出。评分器只读预测数组。单物体推理时输入应为准备好的 `float32[2048,3]` 文件。

```bash
python baseline/infer.py --checkpoint result/model.pt --result-dir runs/reexport
python evaluator/score.py --result-dir runs/reexport
python result/infer.py --input path/to/input.npy --output path/to/prediction.npy
```

自定义结果路径位于任务目录外时，使用其中的 `infer.py` 前先设置 `export PCN_TASK="$PWD"`，指向任务根目录。

## CPU 几何基线

无需训练。将可见点与其三个近邻的中点一起沿 `z=0` 平面镜像，按顺序补足 16,384 个点。可在准备好的 PCN 测试输入上实际运行。该基线仅供检查接口与比较简单几何方法。

```bash
python baseline/infer.py --mirror --result-dir runs/mirror
python evaluator/score.py --result-dir runs/mirror
```

无数据时使用 `bash smoke.sh`。输出带 `synthetic-mirror` 标记，仅用于程序自检。
