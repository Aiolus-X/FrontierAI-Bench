# Image Classification

## 1. Task Description

输入一张图像，预测其中主要对象所属的 ImageNet-100 类别。每张图只有一个真值标签，类别用 WordNet synset ID（WNID）表示。

## 2. Training set & Validation set & Test set

本任务采用 CMC 定义的 ImageNet-100。训练集包含 121,689 张，验证集包含 5,000 张，测试集包含 5,000 张。验证集用于选模型，测试集只用于最终评分。下载和确定性划分见 [data/README.md](data/README.md)。

## 3. Evaluation Metrics

主指标为全测试集 Top-1 Accuracy，即预测类别等于真值的图像数除以测试图像总数。评分器输出 0–1 的比例，越高越好。例如在 5,000 张中预测正确 4,500 张，得分为 0.90。

## 4. Baseline

从随机初始化训练 torchvision ResNet-18。四组残差层分别含 2、2、2、2 个 BasicBlock，通道数依次为 64、128、256、512，全局平均池化后接 100 类线性层。短预算配方使用 96×96 随机裁剪、水平翻转、带标签平滑的交叉熵、Nesterov SGD 和余弦退火。训练与复现命令见 [baseline/README.md](baseline/README.md)。

公开参考结果中，torchvision ResNet-18 在 **ImageNet-1K** 上的 Top-1 为 69.758%。该结果的数据集和训练预算均不同，不能作为本任务的得分。[ResNet 原论文](https://arxiv.org/abs/1512.03385) · [torchvision ResNet-18 结果](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html)

本仓库已在真实 ImageNet-100 上完成一次 CPU 端到端验证。ResNet-18 从零训练 590.38 秒、更新 1,016 步，测试集 Top-1 为 **16.12%（806/5,000）**。该次运行在第一个 epoch 内达到时间预算。指定的单卡 CUDA 配方仍待实测。[验证权重与复评命令](result/README.md) · [完整运行日志](https://github.com/Aiolus-X/FrontierAI-Bench/actions/runs/50659286920)

## 5. Expected Output

训练入口将权重写入 `result/model.pt`，将可重建相同网络的模型定义及单图推理入口写入 `result/infer.py`。单图推理返回类别索引和 WNID。独立评分器从权重恢复标准 ResNet-18，读取评测方提供的 test 目录，输出 `accuracy`、`correct`、`total`。[运行说明](baseline/README.md)

## 6. Constraints

- 只允许使用指定训练集更新参数。验证集只用于选择 checkpoint 或超参数，测试集及其标签仅评测方使用。
- 固定 ResNet-18 骨干和 100 类输出，禁止外部数据、预训练权重、教师模型和模型集成。评测时每张图单次中心裁剪、单次前向。
- 单次训练最多使用 1 张 16 GB GPU、8 CPU、32 GB 内存、20 GB 可写磁盘，至多 10 epochs 或 600 秒，先到即止。计时包含训练进程启动、验证及产物写出。依赖安装、共享数据准备和独立评测在训练计时之外。正式运行由执行环境分配并限制硬件资源。[source.json](source.json)
