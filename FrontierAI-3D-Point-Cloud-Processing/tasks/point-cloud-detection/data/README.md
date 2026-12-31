# ScanNet v2

按 [ScanNet 数据使用协议](https://github.com/ScanNet/ScanNet#scannet-data)申请访问，由获授权的数据管理员下载 train 和 val。数据和许可文件不随任务包分发。

## 原始数据导出

上游导出脚本导入了未随仓库发布的 scannet_utils。本目录提供所需的 PLY 与 TSV 读取函数，以下命令通过 PYTHONPATH 加载。先按 [env](../env/README.md) 准备 V-DETR。在上游 scannet 目录外新建一个空目录进行导出，避免改变固定版本源码。原始目录每个扫描须含 *_vh_clean_2.ply、*.aggregation.json、*_vh_clean_2.0.010000.segs.json 和带 axisAlignment 的场景 TXT。准备官方 scannetv2-labels.combined.tsv 和 [train、val 划分文件](https://github.com/ScanNet/ScanNet/tree/3830fce7f8b2e48ef047ef7fd76ea5f62903f51c/Tasks/Benchmark)。

~~~bash
# 在任务根目录执行，替换为本机有权使用的目录
export RAW=/datasets/scannet-v2
export SPLITS=/datasets/ScanNet/Tasks/Benchmark
export STAGE=/datasets/scannet-export
mkdir -p "$STAGE/meta_data"
ln -s "$RAW/scans" "$STAGE/scans"
cp "$RAW/scannetv2-labels.combined.tsv" "$STAGE/meta_data/"
awk 'NF {print $1}' "$SPLITS/scannetv2_train.txt" "$SPLITS/scannetv2_val.txt" > "$STAGE/meta_data/scannet_train.txt"
script="$PWD/env/upstream/scannet/batch_load_scannet_data.py"
export PYTHONPATH="$PWD/data${PYTHONPATH:+:$PYTHONPATH}"
(cd "$STAGE" && python "$script")
~~~

## 冻结划分

切换到 CPU 评分环境。在任务根目录运行以下命令。

~~~bash
python data/prepare.py --raw "$STAGE/scannet_train_detection_data" --splits "$SPLITS"
~~~

已有 V-DETR 预处理数组可直接执行这一步。缺省 --splits 时仅联网拉取两张官方清单。按排序后 ID 的 SHA-256 校验两组划分。若导出缺少文件则停止。过滤没有目标框的扫描，打印过滤前后数量并保存保留清单。

- 默认输出 `data/prepared`，可用 `PC_DATA` 调整。train 保存训练扫描的 *_vert、*_bbox、*_sem_label 和 *_ins_label 数组。test 只含对齐后的 XYZRGB。
- private 保存终评框、清单和过滤记录，仅提供给评分进程。训练和推理不得挂载原始标注、导出目录和 private。
- 0 至 17 对应的 NYU40 ID 依次为 3、4、5、6、7、8、9、10、11、12、14、16、24、28、33、34、36、39。沿用[作者类别映射](https://github.com/V-DETR/V-DETR/blob/9062d75fe2c91e5d4a771b5325483fc330a3e827/datasets/scannet.py)。开发留出时以 sceneXXXX 为键，忽略后缀 _YY。
