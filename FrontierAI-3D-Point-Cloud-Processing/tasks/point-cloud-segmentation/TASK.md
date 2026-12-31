# Point Cloud Segmentation

## 1. 任务说明

给定室内场景的 XYZ 坐标和 RGB 颜色，为每个点预测一个语义类别。输出与输入逐点对应，重点考察相邻物体的区分及边界定位。

## 2. 数据集

| S3DIS v1.2 Aligned | 房间数 | 用途 |
| --- | ---: | --- |
| Areas 1–4 | 156 | 开发阶段训练 |
| Area 6 | 48 | 开发阶段验证 |
| Areas 1–4、6 | 204 | 固定方案后重新训练 |
| Area 5 | 68 | 仅终评 |

[数据下载、预处理与类别顺序](data/README.md)

## 3. 评测指标

主指标为 **mIoU（%）**，辅助指标为 **OA（%）**，均越高越好。将所有房间按原始点序累计到同一张 13 × 13 混淆矩阵。每类用交集点数除以并集点数，13 类等权平均得到 mIoU。正确点数占全部点数的比例为 OA。

## 4. 基线

[LPFP（PTv1*，TIP 2024）](https://github.com/Javion1111/PointLiBR#model-zoo) 在 Area 5 上报告 mIoU **73.5%**、OA **92.0%**。本任务为避免在终评集选模，固定使用第 100 轮权重，需独立复测。

[环境](env/README.md) · [训练与推理](baseline/README.md)

## 5. 产物与读取方式

| 文件 | 内容 |
| --- | --- |
| `result/model.pt` | 第 100 轮模型检查点 |
| `result/infer.py` | 批量推理入口 |
| `result/predictions/Area_5_<room>.npy` | 每间房一个长度为 N 的整数数组，取值 0 至 12 |

运行 `python evaluator/score.py --result-dir result`。评分器核对文件清单、点数和标签值，逐文件读取预测和保留标签。JSON 中 `score` 等于 `mIoU`，另含 `OA` 和各类 IoU。

## 6. 约束

- 仅在训练区域拟合。允许从 XYZ 推导高度，不使用网格法线、外部数据、预训练权重或 Area 5 标签。每个房间只运行一次完整的体素划分和点级投影。
- 预算为 4 张 A100 80 GB、32 核 CPU、128 GB 内存、80 GB 可写盘，建议参数上限 80M。训练最多 100 轮或 39,600 秒，先到为止。短试验预留 3 小时，测试另按单卡 30 分钟规划。

[资源配置](source.json)
