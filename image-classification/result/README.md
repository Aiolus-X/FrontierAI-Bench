# 训练产物

运行 `bash baseline/run.sh` 后，这里会生成 `model.pt`（训练所得权重和类别映射）及 `infer.py`（网络结构与单图推理入口）。正式基线分数由 `evaluator/score.py` 在 5,000 张测试图上计算。

## 真实数据 CPU 验证

[已保存的权重](cpu-verification/model.pt) 来自任务版本 `40852e9`。GitHub 的 Linux runner 提供 4 个逻辑 CPU（Xeon Platinum 8573C）。训练使用默认 seed 42、batch size 64、2 个数据加载进程，命令为 `bash baseline/run.sh --device cpu --workers 2 --batch-size 64`。

训练在 590.38 秒内更新 1,016 步，尚未完成第一轮，保存了最后一步的权重。模型对 5,000 张真实测试图预测正确 806 张，Top-1 Accuracy 为 **16.12%**。此处记录的是 CPU 验证运行，单卡 CUDA 和 FP16 的性能仍待测量。[评分 JSON](cpu-verification/score.json) · [下载校验、训练与评测日志](https://github.com/Aiolus-X/FrontierAI-Bench/actions/runs/50659286920)

在 `image-classification/` 下准备好数据后，可直接复评该 checkpoint 或预测一张验证图。

```bash
python3 evaluator/score.py --device cpu --result-dir result/cpu-verification --batch-size 64 --workers 2
sample=$(find data/prepared/val -type f -name '*.jpg' -print -quit)
python3 result/cpu-verification/infer.py "$sample"
```
