# PU-Net

使用 [Score-Based Point Cloud Denoising 发布的数据](https://github.com/luost26/score-denoise#dataset) 中的 [data.zip](https://drive.google.com/file/d/1LdrQhcqDJa-A5Ngiywt0C_KFD60vRqfA/view)（约 195 MB）。按数据提供方条款下载，解压后将包含 pointclouds 和 meshes 的 PUNet 目录传给准备脚本。

~~~bash
python data/prepare.py --raw /datasets/PUNet
~~~

- pointclouds/train 下应有 10000_poisson、30000_poisson 和 50000_poisson，各含同名的 40 个 XYZ 文件。按形状名排序，最后 4 个用于开发验证。
- pointclouds/test 下取 10000_poisson 和 50000_poisson，每种密度 20 个形状。meshes/test 下提供 20 个同名 OFF 文件。
- 准备脚本统一坐标系，为六组条件生成固定的高斯扰动，并打乱文件编号。首次构建时生成一次随机种子，保存在 data/prepared/private/seed.txt。正式评测只构建一次，各方法使用同一批输入。需要从原始数据重建同一版本时执行下方命令。

~~~bash
python data/prepare.py --raw /datasets/PUNet --out /datasets/rebuilt \
  --seed-file data/prepared/private/seed.txt
~~~

| 目录 | 用途 |
| --- | --- |
| data/prepared/PUNet/pointclouds/{train,val} | 训练和开发验证 |
| data/prepared/inputs | 推理用匿名 XYZ 文件 |
| data/prepared/private | 仅评分端可读，含形状映射、种子、干净点和网格 |

请在评测端准备数据。原始包与 private 目录不挂载给模型。若真值单独存放，评分时使用 --private-dir 指定其路径。
