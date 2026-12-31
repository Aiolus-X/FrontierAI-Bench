# 结果格式

正式运行后生成 `registration.npz`、`model.pt`、`infer.py`、`predict.py` 与 `r2_adapter.py`。单对推理读取同目录权重，依赖已安装的 R²。独立评分只读取 `registration.npz`，无须加载模型或执行提交程序。

| NPZ 键 | 类型与形状 | 约定 |
| --- | --- | --- |
| `ids` | NumPy Unicode，`[3005]` | 对应 `data/r2/pairs.json` 中的每个 ID，顺序任意，各出现一次 |
| `transforms` | float32 或 float64，`[3005,4,4]` | 同行 ID 的源到目标刚体变换 |

所有数值须有限。最后一行为 `[0,0,0,1]`，绝对误差容许 1e−6。左上角 3 × 3 旋转矩阵须满足 `RᵀR = I`、`det(R) = 1`，绝对误差容许 1e−4。右上角为平移，单位米。缺项、重复、额外 ID、反射、非法形状或非有限值都会导致评分失败。

```python
import numpy as np

with np.load("result/registration.npz", allow_pickle=False) as data:
    print(data["ids"][0])
    print(data["transforms"][0])
```
