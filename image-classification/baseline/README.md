# 训练、推理与复评

从 `image-classification/` 运行。先按 [环境说明](../env/README.md) 安装依赖，按 [数据说明](../data/README.md) 准备固定版本的图像。

```bash
bash baseline/run.sh --data-dir data/prepared --result-dir result
sample=$(find data/prepared/val -type f -name '*.jpg' -print -quit)
python3 result/infer.py "$sample"
python3 evaluator/score.py --result-dir result --test-dir data/prepared/test
```

训练只读取 train 和 val。评测进程只需任务环境、`evaluator/score.py`、`data/train_counts.json`、提交的 `model.pt` 和组织者准备的 test 目录。

默认 seed 42，batch size 128，6 个数据加载进程。训练使用 0.35–1.0 面积比例的随机裁剪到 96×96，再以 0.5 概率水平翻转，输入映射到 [-1, 1]。单卡 CUDA 使用 FP16 自动混合精度。Nesterov SGD 的 momentum 为 0.9，weight decay 为 0.0001，交叉熵标签平滑为 0.05。峰值学习率为 `0.1 × batch_size / 256`，进度按已完成步数占计划总步数的比例计算，前 5% 进度预热，随后余弦退火。评测将短边缩放到 112，再做 96×96 中心裁剪。

每轮后按验证集 Top-1 保留最佳权重。如果预算内没能完成一次验证，保存最后一次训练得到的权重并将 `val_accuracy` 记为 null。训练预留 10 秒保存文件，外层入口用 GNU timeout 执行硬截止。实际完成的更新数受硬件和存储速度影响。`model.pt` 记录所选 checkpoint 的更新次数、seed、验证分数、类别顺序、架构名和 `state_dict`。独立评测按实际命中数汇总，输出一行 JSON。

重复实验时用新的 `--result-dir`。可用 `--epochs` 下调轮数，或用 `--workers`、`--batch-size` 调整吞吐。复现实验应记录 GPU 型号、软件版本、命令和训练输出。
