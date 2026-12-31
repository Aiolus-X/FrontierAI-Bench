# Point Cloud Denoising

## 1. 任务说明

给定含测量噪声的三维点云，校正点的位置，使其贴近物体表面并保留棱边和尖角。输出与输入点数相同，不提供噪声强度。

## 2. 数据集

| PU-Net 划分 | 形状数 | 输入 |
| --- | ---: | --- |
| 训练 | 40 | 每个形状采样 1 万、3 万、5 万点，训练时加入 0.5% 至 2% 高斯噪声 |
| 开发 | 36 + 4 | 从上述 40 个形状中留出 4 个验证，同一形状的所有密度归入同一划分 |
| 测试 | 20 | 1 万、5 万点分别加 1%、2%、2.5% 高斯噪声，共 120 个输入 |

噪声标准差相对于干净点云的包围球半径定义。[数据下载与划分](data/README.md)

## 3. 评测指标

主指标为 CD × 10⁵，辅助指标为 P2M × 10⁵，均越低越好。CD 取预测点和干净点之间双向最近邻平方距离的均值之和。P2M 取预测点到最近三角面、每个三角面到最近预测点的平方距离均值之和。先对同组的 20 个形状取平均，再对六组等权平均。

CD 使用干净点云的单位球，P2M 使用参考网格的单位球。两者均以对应包围盒中心为球心，以最远点距离为半径。P2M 按 [PyTorch3D 0.7.7](https://github.com/facebookresearch/pytorch3d/blob/v0.7.7/pytorch3d/loss/point_mesh_distance.py) 的默认阈值，将归一化后面积小于 0.005 的三角面按三条边处理。

## 4. 基线

[ASDN](https://github.com/git-guocc/ASDN/tree/43704a0b1601b3b2a18d8d0e32cfc9e59638d592) 在 [DSNet 表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Cheng_Routing_on_Demand_DSNet_for_Efficient_Progressive_Point_Cloud_Denoising_CVPR_2026_paper.pdf#page=7) 的六组复评均值为 CD 15.46、P2M 5.92。这是文献参考值。本任务固定两次去噪并使用独立生成的盲测输入，需重新计分。

[环境](env/README.md) · [训练与推理](baseline/README.md)

## 5. 产物与读取方式

从任务目录运行以下命令。首行训练 ASDN 并导出 120 个预测文件，次行由评测端执行。

~~~bash
bash baseline/run.sh
python evaluator/score.py --result-dir result
~~~

每个输入对应一个同名的 result/NNNN.xyz，按输入坐标系逐行写入三个有限浮点数，不带表头、颜色或法向。评分器检查文件集合和各样本点数，末行输出 JSON，score 等于 CD，另含 P2M、groups 和 count。

| 文件 | 内容 |
| --- | --- |
| `result/NNNN.xyz` | 每个测试输入对应的一份预测点云 |
| `result/model.pt` | 导出点云所用的模型权重 |
| `result/infer.py` | 单个输入的推理入口，依赖固定版本的上游代码 |

评分器只读取点坐标，不执行提交目录中的代码。

## 6. 约束

- 只用训练划分拟合模型。基线载入作者公开的分类器权重。按样本独立推理，统一迭代次数，不得按测试噪声真值选参数。
- 正式预算为 2 张 A100 80 GB、16 核 CPU、64 GB 内存、40 GB 可写盘，参数上限 40M。训练至多 800 轮或 89 小时，先到为止。短试验按 2 小时、测试按 1 小时预留。
- 训练和推理进程不得访问测试真值、网格、噪声种子、映射或其他方法的预测。正式评测由外部调度器限制资源和挂载权限。

[资源配置](source.json)
