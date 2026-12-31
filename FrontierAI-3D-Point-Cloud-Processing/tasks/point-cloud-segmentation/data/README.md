# S3DIS v1.2 Aligned

按[原作者提供的申请入口](https://docs.google.com/forms/d/e/1FAIpQLScDimvNMCGhy_rmBA2gHfDu3naktRm6A8BPwAWWDv-Uhm6Shw/viewform?c=0&w=1)获取对齐版数据。使用包含 Area_1 至 Area_6 的根目录。每间房须有 Annotations 目录及分实例 TXT 文件，每行六列为 XYZRGB。无需另下预处理缓存。

由数据管理员在任务根目录的 CPU 环境运行以下命令。

~~~bash
python data/prepare.py --raw /datasets/Stanford3dDataset_v1.2_Aligned_Version
~~~

- 按文件名排序拼接每间房的点，XYZ 减去房间各轴最小值，RGB 保持原值。沿用[上游已知坏字符处理](https://github.com/Javion1111/PointLiBR/blob/cba84bddef3c28fc262a134b3d88709f4a164998/preprocess/s3dis/collect_indoor3d_data.py)，仅读取时修正，不修改原文件。
- 标签从 0 到 12 依次为 ceiling、floor、wall、beam、column、window、door、chair、table、sofa、bookcase、board、clutter。顺序取自 [PointLiBR S3DIS 类定义](https://github.com/Javion1111/PointLiBR/blob/cba84bddef3c28fc262a134b3d88709f4a164998/openpoints/dataset/s3dis.py)，未识别类别映射至 clutter。
- 默认输出到新目录 `data/prepared`，可用 `PC_DATA` 改路径。train 下是 204 个 N×7 的 NPY 文件。test 下是 68 个 N×6 文件。private 下是清单和标签，**只挂载到评分进程**。训练环境不得挂载原始标注。
- 做开发验证时从 train 单独留出 Area 6 的 48 个文件，开发训练仅用 Areas 1–4。正式脚本按 204 间重训，不做 Area 5 验证。
