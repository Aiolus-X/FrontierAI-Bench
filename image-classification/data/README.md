# ImageNet-100 数据准备

本任务固定采用 CMC 的 100 个 WordNet 类别及下列镜像版本。不同研究使用的 ImageNet-100 类别可能不同。镜像按类重命名了图片，划分依赖该版本的文件名。使用图片须遵守 ImageNet 的使用条款。[固定版本下载（10 个 ZIP）](https://huggingface.co/datasets/asafaa/imagenet100-cmc/tree/6cc705b814f3a19af8e801d25bb55995ef0ce13e) · [CMC 类别清单](https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt) · [ILSVRC 2012 原始数据与条款](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

从 `image-classification/` 运行。下载约 8.49 GB。准备脚本逐张读 ZIP，直接写最终目录，不需要再手动解压一份。推荐将归档放在数据卷，训练进程只挂载准备好的 train 和 val。

```bash
set -e
mkdir -p data/archives
base='https://huggingface.co/datasets/asafaa/imagenet100-cmc/resolve/6cc705b814f3a19af8e801d25bb55995ef0ce13e'
for split in train val; do
  for part in 01 02 03 04 05; do
    file="imagenet100_cmc_${split}_part${part}.zip"
    curl -fL --retry 3 -C - -o "data/archives/$file" "$base/$file"
  done
done
(cd data/archives && sha256sum --check ../SHA256SUMS)
python3 baseline/data_prepare.py --archives data/archives --output data/prepared
```

| 准备后的目录 | 图片数 | 划分规则 |
| --- | ---: | --- |
| `train/<wnid>/` | 121,689 | 原始 train 去掉每类的 50 张验证图片 |
| `val/<wnid>/` | 5,000 | 在每类原始 train 中按文件名的 SHA-256 字节序排列，取前 50 张，同值按文件名排序 |
| `test/<wnid>/` | 5,000 | 原始 val 全量，每类 50 张，由评测方持有 |

所有目录按同一份 WNID 字典序编码为 0–99。准备程序按镜像发布的每类计数检查完整性，发现缺分片、缺类或重复图像路径会报错。它会在全部分片成功处理后发布输出目录。重建时指定新的 `--output`。[上游计数](https://huggingface.co/datasets/asafaa/imagenet100-cmc/blob/6cc705b814f3a19af8e801d25bb55995ef0ce13e/stats.json)
