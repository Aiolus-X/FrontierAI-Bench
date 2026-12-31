# 3D Point Cloud Processing

从三维采样点恢复物体表面，估计不同扫描之间的空间变换，并识别场景中的物体及其位置。

## Tasks

| Task | 输入与输出 | 终评数据 | 主指标 | Baseline |
| --- | --- | --- | --- | --- |
| [Point Cloud Completion](tasks/point-cloud-completion/TASK.md) | 局部点云 → 完整点云 | PCN | CD-L1 × 10³ ↓ | Hyper-PCN |
| [Point Cloud Registration](tasks/point-cloud-registration/TASK.md) | 两片点云 → 刚体变换 | 3DLoMatch、3DMatch | 3DLoMatch RR ↑ | R² |
| [Point Cloud Denoising](tasks/point-cloud-denoising/TASK.md) | 含噪点云 → 去噪点云 | PU-Net | CD × 10⁵ ↓ | ASDN |
| [Point Cloud Upsampling](tasks/point-cloud-upsampling/TASK.md) | 稀疏点云 → 四倍稠密点云 | PU1K | CD × 10³ ↓ | PDANS |
| [Point Cloud Segmentation](tasks/point-cloud-segmentation/TASK.md) | 场景点云 → 逐点语义标签 | S3DIS Area 5 | mIoU ↑ | LPFP (PTv1*) |
| [Point Cloud Detection](tasks/point-cloud-detection/TASK.md) | 场景点云 → 三维框、类别及置信度 | ScanNet v2 val | mAP@0.50 ↑ | V-DETR |

## Quick start

用 Python 3.11 或 3.12 和 Bash 在本目录运行离线自检。安装依赖时需要网络或本地软件包缓存。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smoke.txt
bash verify.sh
~~~

也可以进入任一任务目录，执行 `python -m pip install -r env/requirements.txt` 和 `bash smoke.sh`。自检使用合成点云和轻量实现，检查数据接口、输出格式及独立评分。报告中的合成样例数值不用于比较模型。

## Benchmark runs

1. 每个任务可单独运行。阅读 TASK.md、source.json 和 env/README.md，为各模型单独配置 Linux/CUDA 环境。各任务的正式依赖版本不同。
2. 数据管理员按 data/README.md 准备数据。训练端只挂载许可范围内的训练和开发数据，推理端使用无标签测试输入。终评真值单独保存，仅评分端可读。资源上限与数据访问由运行平台控制。
3. 按 baseline/README.md 从任务根目录执行 `bash baseline/run.sh`，生成 result 下的模型、推理入口和预测文件。提交预测所用的权重应与推理脚本对应。
4. 在独立评分环境中执行 `python evaluator/score.py --result-dir result`。末行 JSON 的 score 沿用表中的指标方向。评分器从预测与保留真值重新计算指标，不接收自报分数。
5. 表中方法的公开成绩、使用条件和来源见各任务说明。算力预算为估计值，发布前须在指定数据和目标设备上复测。此包只含代码和说明，数据与第三方权重需按各自许可获取。
