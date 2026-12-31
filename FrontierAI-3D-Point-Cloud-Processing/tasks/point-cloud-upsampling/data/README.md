# PU1K

按数据提供方条款获取 [PDANS 指定的点云包](https://drive.google.com/file/d/1oTAx34YNbL6GDwHYL2qqvjmYtTVWcELg/view)（约 972 MB）和 [PU1K 原始网格包](https://drive.google.com/file/d/1tnMjJUeh1e27mCRSNmICwGCQDl20mFae/view)（约 3.19 GB）。解压点云包，根目录须包含以下文件。

~~~text
PU1K/
  train/pu1k_poisson_256_poisson_1024_pc_2500_patch50_addpugan.h5
  test/input_2048/input_2048/<shape>.xyz
  test/input_2048/gt_8192/<shape>.xyz
~~~

从任务目录执行以下命令。网格参数指向含测试形状的目录，支持递归查找同名的 OFF、OBJ 或 PLY 三角网格。

~~~bash
python data/prepare.py --raw /datasets/PU1K --mesh-root /datasets/PU1K-mesh
~~~

- 按[作者数据读取方式](https://github.com/Baty2023/PDANS/blob/15355e200e8e86658c602951a2751cd9125b2e51/pointnet2/dataloader/dataset_loader.py)检查 HDF5 内的 poisson_256 和 poisson_1024，各 69,000 个块。训练文件名称包含 addpugan，沿用作者指定的预制训练包。
- 脚本核对测试形状 ID、点数和有限性，抽样检查三类几何文件的坐标系是否一致。缺少配对、存在重名网格或坐标系不符时中止。不可用预测结果重新对齐目标。
- 开发验证须在生成局部块之前按原始网格 ID 划分。若预制文件缺少形状 ID，请从训练网格重新采样。默认训练不使用测试集选模型。

| 目录 | 用途 |
| --- | --- |
| data/prepared/train | 训练 HDF5 |
| data/prepared/inputs | 127 个匿名稀疏 XYZ |
| data/prepared/private | 仅评分端可读，含 ID 映射、稠密点和网格 |

在评测端准备数据。原始包与 private 目录不挂载给模型。若真值单独存放，评分时使用 --private-dir 指定其路径。
