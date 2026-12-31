# LPFP PTv1*

[模型配置](https://github.com/Javion1111/PointLiBR/blob/cba84bddef3c28fc262a134b3d88709f4a164998/cfgs/lpfp_pcln/lpfp_ptnet_setmodify_t.yaml) · [数据与优化器配置](https://github.com/Javion1111/PointLiBR/blob/cba84bddef3c28fc262a134b3d88709f4a164998/cfgs/lpfp_pcln/default.yaml)

先按 [env](../env/README.md) 和 [data](../data/README.md) 准备。在任务根目录执行。

~~~bash
# LPFP 环境
CUDA_VISIBLE_DEVICES=0,1,2,3 bash baseline/run.sh
# 切换到评分环境，单独挂载 private
python evaluator/score.py --result-dir result
~~~

`official.py` 复制固定版本源码到新工作目录，使用每卡 2 个样本、4 cm 体素、每块至多 24,000 点、每轮重复 30 次的配置。删除上游按 Area 5 选优的路径和未提供的 validate_sphere 导入。训练后用末轮权重单卡推理，沿用作者体素覆盖与原始点序投影，直接保存标签。评测不执行提交者代码。

仅重跑推理时，在同一 LPFP 环境和任务根目录执行 `PC_WORK=rerun PC_RESULT=repeat python result/infer.py`。使用脚本同目录的可信 model.pt，无需训练集。默认 `PC_SRC=env/upstream`、`PC_WORK=run`、`PC_DATA=data/prepared`、`PC_RESULT=result`，每次使用新的工作目录和预测目录。

CPU 参照实现以颜色、高度、归一化坐标和近邻离散程度拟合高斯分类器。用 `bash baseline/run.sh cpu` 在真实划分上运行，模型保存在工作目录 model.npz。用 `bash smoke.sh` 在临时合成数据上自检。两者均不代表 LPFP 成绩。
