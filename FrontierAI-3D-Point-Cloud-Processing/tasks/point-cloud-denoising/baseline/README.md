# ASDN

先完成[环境安装](../env/README.md)和[数据准备](../data/README.md)。以下命令从任务根目录执行。

~~~bash
bash baseline/run.sh
python evaluator/score.py
~~~

默认载入 [classify.ckpt](https://github.com/git-guocc/ASDN/tree/43704a0b1601b3b2a18d8d0e32cfc9e59638d592/pretrained)，训练主网络，保存 .cache/asdn/last.ckpt，再导出 result/ 下的点云。指定新输出目录可设置 RESULT_DIR。也可分步执行。

~~~bash
bash baseline/run.sh train
bash baseline/run.sh infer --checkpoint .cache/asdn/last.ckpt --result-dir result
~~~

| 参数 | 值 |
| --- | --- |
| 每轮 | 40 个训练形状 × 3 种密度 × 1,000 块 |
| 训练 | 双卡混合精度，每卡 24 块，每块 1,000 点，最多 800 轮 |
| 优化 | Adam，初始学习率 0.0005，每 5 轮检查一次调度指标 |
| 推理 | 每个输入统一迭代 2 次，patch_size 1000、seed_k 6、seed_k_alpha 10 |
| 模型种子 | 2024 |

适配器直接调用作者网络，移除上游 debug 路径依赖，按实际 patch_based_denoise 签名调用。开发时用 36 个训练形状和 4 个留出形状选模型。全量训练合并 40 个形状，调度器仍在其中 4 个训练形状上监测损失，只导出末轮模型，不能将该损失当作独立验证成绩。

~~~bash
bash baseline/run.sh train --dev --epochs 5 --checkpoint .cache/dev/last.ckpt
~~~

若只复查作者已发布的模型，使用以下路径。结果与从头训练的模型分别记录。

~~~bash
bash baseline/run.sh infer --checkpoint .cache/upstream/pretrained/ASDN.ckpt --result-dir result-author
python evaluator/score.py --result-dir result-author
~~~

无需 GPU 时，以下两种检查分别使用临时合成数据和已准备的真实输入。两者使用局部 PCA 投影，不能作为 ASDN 复现成绩。

~~~bash
bash smoke.sh
bash baseline/run.sh cpu --result-dir result-cpu
python evaluator/score.py --result-dir result-cpu
~~~

GPU 推理同时导出 result/model.pt 和 result/infer.py。保留安装时取得的 .cache/upstream 并从任务根目录执行以下命令，可对单个文件重新推理。单独推理会重新初始化随机数生成器。

~~~bash
python result/infer.py data/prepared/inputs/0000.xyz --output single.xyz
~~~
