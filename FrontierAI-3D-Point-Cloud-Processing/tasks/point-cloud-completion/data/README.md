# PCN

从 [PCN 数据发布页](https://gateway.infinitescript.com/s/ShapeNetCompletion) 获取 ShapeNetCompletion 压缩包（约 10.6 GB），按提供方条款使用。解压后将 `PCN_ROOT` 指向同时包含 `train`、`val`、`test` 的目录。任务包不分发原始点云、测试真值或第三方权重。

```text
$PCN_ROOT/
  train/partial/<taxonomy_id>/<model_id>/{00..07}.pcd
  train/complete/<taxonomy_id>/<model_id>.pcd
  val/partial/<taxonomy_id>/<model_id>/00.pcd
  val/complete/<taxonomy_id>/<model_id>.pcd
  test/partial/<taxonomy_id>/<model_id>/00.pcd
  test/complete/<taxonomy_id>/<model_id>.pcd
```

安装[正式环境](../env/README.md)后，在任务根目录运行。默认原始目录为 `data/PCN`，默认准备目录为 `data/prepared`。如需改路径，请在同一终端设置 `PCN_ROOT` 和 `PCN_PREPARED`，训练和评分会沿用。

```bash
export PCN_ROOT="$PWD/data/PCN"
bash env/fetch.sh
python data/prepare.py
```

脚本校验[官方物体清单](https://github.com/Rinfly/Hyper-PCN/blob/e890be8653af8ac55ee73d573936d50d461e80e5/data/PCN/PCN.json)的 SHA-256，检查训练及验证文件，将测试输入与真值分开存放。官方清单覆盖飞机、柜子、汽车、椅子、灯具、沙发、桌子和船只。清单文件的 SHA-256 为 `ead83212d420fcee5fc461603e76bb88131f3faadeb6132e8657cfa04386c9d2`。

| 阶段 | 命令 | 读取与产出 |
| --- | --- | --- |
| 训练准备 | `python data/prepare.py --phase train` | 检查每个训练物体 8 份输入，每个验证物体 1 份输入，以及各自真值 |
| 盲测输入 | `python data/prepare.py --phase inputs` | 从 `test/partial` 生成 `inputs/<taxonomy_id>/<model_id>.npy` |
| 组织方评分 | `python data/prepare.py --phase targets` | 从 `test/complete` 生成 `targets/<taxonomy_id>/<model_id>.npy` |

三种命令均将官方清单复制为准备目录下的 `PCN.json`。默认命令运行全部阶段。组织方部署时，将 `train` 和 `val` 挂载给训练进程。推理进程仅挂载 `inputs` 和清单，独立评分进程使用 `targets`、清单及参评预测。测试原始真值与准备后的真值都应隔离。

训练时每轮随机选择一个视角。测试固定 `00.pcd`，取字符串 `<taxonomy_id>/<model_id>/00` 的 SHA-256 摘要前 8 字节，按大端无符号整数作为 NumPy PCG64 种子。随机排列点索引并取前 2,048 个，点数不足时按原作者预处理在末尾补零。保留测试真值全部 16,384 个点。预测和真值使用同一坐标系，评分前不进行对齐或缩放。

## 补充验证

按[作者仓库](https://github.com/Rinfly/Hyper-PCN/tree/e890be8653af8ac55ee73d573936d50d461e80e5)的 ShapeNet 配置另行训练。[数据下载](https://drive.google.com/file/d/1jUB5yD7DP97-EqqU2A9mmr61JpNwZBVK/view)

- ShapeNet-55 按 25%、50%、75% 三种缺失比例验证，对应 `easy`、`median`、`hard`。
- ShapeNet-34 只在 34 个已见类别训练，使用同一组权重分别评测 34 个已见类别和 21 个未见类别。
- 单独报告 CD-L2 × 10³，即两个方向最近邻平方距离均值之和乘 1,000。跨类别结果不计入 PCN 分数和训练预算。
