# PDANS

完成[环境安装](../env/README.md)和[数据准备](../data/README.md)后，从任务根目录执行。

~~~bash
bash baseline/run.sh
python evaluator/score.py
~~~

默认输出 .cache/pdans/model.pkl 和 result/ 下的预测。设置 RESULT_DIR 可指定新输出目录。分步命令如下。

~~~bash
bash baseline/run.sh train --epochs 350
bash baseline/run.sh infer --checkpoint .cache/pdans/model.pkl --result-dir result
~~~

| 参数 | 值 |
| --- | --- |
| 训练块 | 256 点输入、1,024 点监督，按输入块中心和半径统一归一化 |
| 训练 | 单卡，批量 12，350 轮，Adam 初始学习率 0.0002 |
| 扩散 | 训练 1,000 步，推理使用 DDIM 30 步，gamma 0.5 |
| 测试 | 每次 1 个形状，倍率 4，输入 2,048 点，输出 8,192 点 |
| 随机种子 | 42 |

适配器使用[作者网络和损失](https://github.com/Baty2023/PDANS/tree/15355e200e8e86658c602951a2751cd9125b2e51/pointnet2)。覆盖仓库的绝对路径、2,000 轮和批量 9，按论文固定为 350 轮和批量 12。训练循环严格到指定轮数，每 10 轮和最后一轮更新一次权重。推理按 ID 读取稀疏点云，不加载目标点云。

如需单独检查[作者公开权重目录](https://drive.google.com/drive/u/0/folders/1-wblidYA1mvkhF9_pI-GYgMzYTifKzUd)中的 PU1K 四倍模型，确认文件来源后执行以下命令，单独记录成绩。

~~~bash
bash baseline/run.sh infer --checkpoint /models/pu1k.pkl --result-dir result-author
python evaluator/score.py --result-dir result-author
~~~

CPU 检查使用局部切平面插值。首行运行临时合成数据，后两行处理已准备的真实数据，均不代表 PDANS 的复现成绩。

~~~bash
bash smoke.sh
bash baseline/run.sh cpu --result-dir result-cpu
python evaluator/score.py --result-dir result-cpu
~~~

GPU 推理同时导出 result/model.pt 和 result/infer.py。保留安装时取得的 .cache/upstream 并从任务根目录执行以下命令，可对单个文件重新推理。单独推理会重新初始化随机数生成器。

~~~bash
python result/infer.py data/prepared/inputs/0000.xyz --output single.xyz
~~~
