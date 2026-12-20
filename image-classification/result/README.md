# 训练产物

运行 `bash baseline/run.sh` 后，这里会生成 `model.pt`（训练所得权重和类别映射）及 `infer.py`（网络结构与单图推理入口）。正式基线分数由 `evaluator/score.py` 在 5,000 张测试图上计算。
