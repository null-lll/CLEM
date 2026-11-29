# CLEM · 可组合的拉格朗日动力学模型

这个模型学习一个机构怎样储能、怎样耗能，以及施加外力后怎样运动。同一份权重可以预测加速度、反推力矩、计算能量，也可以作为组件参加新的机械系统。当前实现适用于以转角和平移描述的光滑机械系统，尤其适合平面机构与弹性连接。

最直观的例子是小车摆和三质量振子链。在两者独立运动的数据上分别训练模型，之后把小车连到链中的某个质量块。连接参数已知时，可以直接预测整个五自由度系统；端点和参数未知时，用少量三帧位置窗口估计端点、刚度与阻尼，两个组件都无需重训。

[设计、方程与相关论文](MODEL.md) · [本机实验结果](RESULTS.md) · [组合后的预测曲线](results/assembly.png)

## 运行已有模型

从本目录打开 PowerShell，运行以下命令即可使用已经训练好的两个组件，预测它们连接后两秒内的运动。

```powershell
python demo.py
```

单个组件的接口如下。所有输入均为二维数组，每行对应一个样本；含角度的坐标和速度分别使用 rad 和 rad/s。

```python
import numpy as np
from energy_model import EnergyModel

arm = EnergyModel.load("results/arm.npz")
q = np.array([[0.5, -0.2]])
v = np.array([[0.1, 0.0]])
torque = np.array([[1.0, -0.3]])
a = arm.forward(q, v, torque)
print(a, arm.inverse(q, v, a), arm.energy(q, v))
```

## 在另一个机构上拟合

用 R 表示转动关节，P 表示移动关节，次序与广义坐标列对应。下例中各状态数组的形状为 (样本数, 2)。`force` 包括全部广义力，欠驱动坐标的已知零输入也需填入。转角跨越 ±π 时，先沿每条原始轨迹展开，再提取三帧窗口。窗口不得跨越不同轨迹的边界。

```python
from energy_model import EnergyModel

model = EnergyModel("PR")
model.fit(snapshots=(q, v, acceleration, force))
# 也可以只提供等间隔位置窗口，或把两类观测同时传给 fit。
model.fit(windows=(q_prev, q_now, q_next, dt, mean_force))
model.save("my_cartpole.npz")
```

每次 fit 重新估计整个组件。已标定外力时，位置窗口不需要速度或加速度标签。对于新机构，能否准确拟合取决于字典能否表达其运动学、坐标选择、数据覆盖与外力测量质量。

## 重现实验

本机使用 Python 3.13.2 和 CPU，已附实测数据、权重和全部评测文件。新环境可先运行 `python -m pip install -r requirements.txt`。

```powershell
python benchmark.py
python real_data.py
python verify.py
python plot_results.py
python demo.py
```

| 文件 | 内容 |
|---|---|
| [energy_model.py](energy_model.py) | 能量字典、两种观测算子、约束训练和正反动力学 |
| [assembly.py](assembly.py) | 已知端口的组件连接，未知单端口的位置窗口辨识 |
| [benchmark.py](benchmark.py) | 三个独立解析对象、带噪观测、留出轨迹与五自由度组合实验 |
| [real_data.py](real_data.py) | SARCOS 数据校验、姿态分组留出、七轴实测比较 |
| [verify.py](verify.py) | 惯性正定、功率平衡、周期性、正反解一致性及中点离散收敛的数值检查 |
| [results](results/) | 三类仿真组件与七轴权重、分组索引、逐次指标、检查记录和图 |

SARCOS 的 44,484×28 原始训练矩阵存放于 data/sarcos_inv.mat，复用自此前下载的公开数据，脚本会核对 SHA-256。数据由 Sethu Vijayakumar 提供。[GPML 数据说明](https://gaussianprocess.org/gpml/data/)
