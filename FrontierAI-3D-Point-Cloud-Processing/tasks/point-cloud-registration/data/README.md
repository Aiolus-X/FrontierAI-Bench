# 3DMatch 与 3DLoMatch

## 获取点云

下载 PARE-Net 预处理的 [3DMatch.rar](https://drive.google.com/file/d/1_6tW-DREQdpGi4idLin8yITHuS_qXXnw/view?usp=drive_link)（约 523 MB）或使用[百度网盘](https://pan.baidu.com/s/1mgqaelsAaV5Jx8o8nAseWQ)提取码 `qyhn`。解压到任务目录外。找到直接包含 `train/` 和 `test/` 的目录，以下以 `/datasets/3DMatch` 为例。两套测试共用这份点云。只加载来自可信来源的 PTH 与 PKL 文件。

## 生成划分

在任务根目录执行以下命令，自动获取固定版本的 [GeoTransformer 元数据](https://github.com/qinzheng93/GeoTransformer/tree/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/3DMatch/metadata)，逐文件核对 Git 对象标识，再检查所有点云路径。脚本支持点云置于场景目录下及其 `fragments/` 子目录下两种布局。

```bash
python data/prepare.py --fetch --clouds /datasets/3DMatch
```

已在本地取得固定版本元数据时可离线运行。仅核对划分用 `--lists-only`，正式运行用 `--clouds`。第二种方式评分时须用 `python evaluator/score.py --metadata /datasets/GeoTransformer/data/3DMatch/metadata` 指定原始元数据。

```bash
python data/prepare.py --metadata /datasets/GeoTransformer/data/3DMatch/metadata --lists-only
python data/prepare.py --metadata /datasets/GeoTransformer/data/3DMatch/metadata --clouds /datasets/3DMatch
```

| 路径 | 用途 |
| --- | --- |
| `data/private/` | 自动获取时保存原始清单与两套测试的 `gt.log`、`gt.info`，仅供准备端及评分端使用 |
| `data/r2/metadata/{train,val}.pkl` | 训练集和去重验证集，保留训练及验证所需位姿 |
| `data/r2/data/{train,test}/` | 指向已解压点云的软链接 |
| `data/r2/data/train_pair_overlap_masks/` | 正式训练前由作者脚本在 CPU 上生成，可复用 |
| `data/r2/pairs.json` | 按原始顺序列出两个测试集的 `id`、`source`、`target` 三列，不含标签 |

## 划分核查

对每条记录将 `pcd0` 和 `pcd1` 两个路径排序，以此识别同一片段对。保留训练集 20,642 对，从 1,331 对验证记录中过滤与训练集重复的 75 对，剩 1,256 对。测试对均未出现在这两个开发划分中。

评分按 `gt.log` 中 `frag_id1 > frag_id0 + 1` 筛选，并逐块核对 `gt.info` 的片段编号。两套测试均保留原有的 8 个场景。3DMatch 计分 1,279 对，3DLoMatch 计分 1,726 对。有 96 对片段在两套计分清单中均出现，各自按所属清单评分，互不合并。

正式评测时应将原始划分和真值保存在评分端，仅把生成的 `data/r2` 输入交给训练和推理程序。单机复现命令默认共用文件系统，不提供进程隔离。
