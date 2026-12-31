# V-DETR

先按 [env](../env/README.md) 和 [data](../data/README.md) 准备。正式训练使用 [V-DETR](https://github.com/V-DETR/V-DETR/tree/9062d75fe2c91e5d4a771b5325483fc330a3e827) 的 ScanNet 配置，8 卡、每卡一个场景、每场景采样 100,000 点、1 cm 体素、540 轮。显式启用 use_color、xyz_color、hard_anchor。

~~~bash
# V-DETR 环境
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash baseline/run.sh
# 切换到评分环境，单独挂载 private
python evaluator/score.py --result-dir result
~~~

`official.py` 在新工作目录复制固定提交，保留训练和末轮检查点，关闭联网记录、官方 val 选优和内部评分。训练阶段上游要求的第二个加载器仅指向一个训练样本，不参与训练或选模。单卡推理用空框和占位点标签满足读取接口，只将点云与坐标范围送入模型。沿用作者 NMS 及分数计算，把相机坐标角点还原为输入坐标系的轴对齐框。外部评分器不执行提交者代码。

仅重跑推理时，在同一 V-DETR 环境和任务根目录执行 `PC_WORK=rerun PC_RESULT=repeat python result/infer.py`，使用脚本旁的可信 model.pt，无需训练集。默认 `PC_SRC=env/upstream`、`PC_WORK=run`、`PC_DATA=data/prepared`、`PC_RESULT=result`。每次使用新的工作目录和预测目录。

另提供 CPU 几何参照实现，用训练目标拟合各类别的尺寸中位数，通过体素连通域生成候选框。用 `bash baseline/run.sh cpu` 在真实划分上运行，保存工作目录下的 model.npz。用 `bash smoke.sh` 在合成数据上自检，两者均不代表 V-DETR 成绩。
