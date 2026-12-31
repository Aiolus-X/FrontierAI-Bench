# R²

## 正式训练

先准备 [GPU 环境](../env/README.md)和[点云与划分](../data/README.md)。在任务目录运行以下命令。正式训练从随机初始化开始，不加载作者或其他预训练权重。

```bash
unset R2_CHECKPOINT
bash baseline/run.sh
python evaluator/score.py
```

脚本先按训练清单生成重叠掩码，随后调用 [R² 训练入口](https://github.com/DengH293/R2/blob/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0/scripts/train.sh)。每轮在去重后的验证集上评估，保存历次最佳验证召回率对应的 `best_val.pth`。作者验证逻辑按源点云在预测变换和真实变换下的平均点位移选权重，测试指标则使用官方信息矩阵。训练记录位于 `baseline/outputs/run.*/`。

| 项目 | 设置 |
| --- | --- |
| [配置](https://github.com/DengH293/R2/blob/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0/configs/r2_3dmatch_retrained.py) | `r2_3dmatch_retrained`，角度耦合损失权重 10 |
| 优化 | AdamW，初始学习率 0.0002，余弦衰减到 0.000001，权重衰减 0.01 |
| 训练 | 2 卡，每卡 8 对，混合精度，随机种子 3407，最多 200 轮 |
| 训练采样 | 每片最多 30,000 点，可用训练集重叠掩码做随机裁剪 |
| 推理 | 单卡，每批 1 对，每片最多 1,500 个 FPS 锚点，两套测试共用一份权重，关闭测试增强 |

训练、验证、保存权重共用 108,000 秒。时间到达时使用最近可用的验证最优权重。如果没有完成一次验证，程序会报错。作者报告两张 RTX 4090 完成 200 轮约需 33 小时 10 分，本任务的 A100 预算未经实机复测。[作者运行记录](https://github.com/DengH293/R2/tree/0c67a22c1f0876855a3632f5b44fb13fcaf7dbc0#training)

3 小时短试验可执行以下命令，应选用新的结果目录。

```bash
REG_TIMEOUT_SECONDS=10800 bash baseline/run.sh --result-dir trial
python evaluator/score.py --result-dir trial
```

## 独立导出与推理

`baseline/predict.py` 只读取公开的点云路径和 ID。适配器以两片点云质心的中点平移坐标，按点数更多的片段确定尺度及参考标志，调用固定版本 R² 的体素采样、网络、互为最近邻匹配与 SVD 求解。预测以米为单位，按源到目标方向保存。两套测试不需要重叠掩码。

以下命令可以对本次正规训练得到的权重重新导出预测，或推理单个点云对。单对推理也接受 `[N,3]` 浮点 NPY 文件。

```bash
python baseline/predict.py --checkpoint result/model.pt --result-dir exported
python evaluator/score.py --result-dir exported
python result/infer.py source.npy target.npy --output transform.npy
```

## 两种自检

1. `bash smoke.sh` 在临时目录构造小幅刚体变换的合成点云，以裁剪式 ICP 求解。它检查数据方向、场景平均、阈值和非法提交拒绝逻辑，不下载真实数据，也不代表模型成绩。
2. [作者重训权重](https://huggingface.co/Dh293/R2)仅用于核对推理与评测协议，不能作为正式提交。准备相同的 GPU 环境与点云后，可在独立目录执行以下命令。记录权重的 SHA-256 以便核对实际使用的版本。

```bash
curl -fL --retry 3 'https://huggingface.co/Dh293/R2/resolve/main/r2_3dmatch_retrained.pth?download=true' -o env/retrained.pth
sha256sum env/retrained.pth
R2_CHECKPOINT=env/retrained.pth bash baseline/run.sh --result-dir protocol-check
python evaluator/score.py --result-dir protocol-check
```
