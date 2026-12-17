# 椭圆孔板多基函数 KAN–DEM 项目

## 1. 项目目的

该项目把原来集中在一个脚本中的 Chebyshev、Gaussian RBF 和 B-spline
KAN–DEM 重构为：

1. `KAN_NN/`：独立网络结构库；
2. `solid_mechanics/`：平面应力、硬边界、积分采样；
3. `train_ellipse_plate.py`：开孔板具体问题；
4. `run_ablation.py`：不同网络、K值和孔长宽比的批量消融；
5. `postprocess_results.py`：统一误差、效率和孔边应力图。

主脚本不再包含各类KAN的具体递推式。后续更换算例时，只需要编写新的
力学主脚本，直接调用 `KAN_NN.build_network()`。

## 2. 网络类型

```text
chebyshev       切比雪夫
gaussian_rbf    高斯RBF
bspline         B样条
jacobi11        Jacobi(alpha=beta=1)
jacobi22        Jacobi(alpha=beta=2)
jacobi33        Jacobi(alpha=beta=3)
legendre        勒让德
hermite         埃尔米特
laguerre        拉盖尔
bessel          Bessel多项式
taylor          幂/Taylor基
fourier         Fourier基
wavelet         小波基
mlp             普通tanh全连接网络
```

对于所有KAN，`--basis-count K`均表示每条KAN边恰好使用K个基函数，因此
不同基函数在相同K下具有相同的KAN系数数量。程序会在 `metrics.json` 中
记录准确的可训练参数量。

## 4. 两种边界条件

### 复现旧代码

```bash
--bc-mode clamped_top_bottom
```

在上、下边界精确施加：

```text
ux = 0, uy = +U0  (top)
ux = 0, uy = -U0  (bottom)
```

这会限制泊松横向收缩，但与原实验一致。

### 标准单轴拉伸

```bash
--bc-mode symmetric_uniaxial
```

只规定上下边界的 `uy`，`ux`保持自由；同时硬编码居中孔板的奇偶对称性，
以消除刚体平移。该设置通常更符合标准开孔板拉伸问题。

注意：两种边界条件的COMSOL结果不能互相比较。

## 5. 推荐运行顺序


## 6. 提高精度的建议

1. 应力比较必须使用 `float64`；
2. 先固定 `K=6` 比较网络，不要默认K越大越准确；
3. 薄椭圆孔优先增加积分点，而不是只增大网络；
4. 若位移正确但孔边应力振荡，逐步将 `traction-weight` 从 `1e-3` 调到
   `3e-3` 或 `1e-2`；
5. 若域内平衡误差较大，将 `equilibrium-weight` 从 `1e-4` 调到 `3e-4`；
6. 如果能量下降但应力不收敛，应增加近孔积分点并延长LBFGS；
7. 正式论文至少使用3个随机种子，报告均值和标准差；
8. 必须同时报告位移误差、应力误差、孔边残余牵引、参数量和总时间。

## 7. 纯DEM与混合高精度模式

纯深能量法：

```bash
--equilibrium-weight 0 --traction-weight 0
```

混合高精度形式（默认）：

```bash
--equilibrium-weight 1e-4 --traction-weight 1e-3
```

后者仍以总势能为主，但显式控制域内平衡和自由边界牵引，通常能改善应力
精度。论文中应把它称为 hybrid energy-residual formulation，并通过消融
说明两个小权重项的作用，不能仍然写成纯DEM。

## 8. 建议的论文消融

至少包括：

- MLP、Chebyshev、RBF、B-spline、Jacobi(1,1)/(2,2)/(3,3)；
- K=4、6、8；
- 纯DEM与混合损失；
- 普通Cartesian输入与hole-aware输入；
- 均匀采样与近孔重要性积分；
- 圆孔、椭圆孔、尖椭圆孔；
- 参数量—误差和时间—误差图。

只有在相同边界条件、相同积分点、相同训练次数和相同精度定义下，才能
得出哪种基函数更适合固体力学应力集中问题。

