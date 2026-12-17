# 论文算例4：多椭圆孔多孔介质

该目录只保留论文第四算例需要的五种网络、硬约束深度能量求解器、FEM参考解和论文后处理。

## 目录结构

```text
KAN_NN/
  chebyshev.py        纯 Chebyshev KAN
  legendre.py         纯 Legendre KAN
  gaussian_rbf.py     纯 Gaussian RBF-KAN
  bspline.py          纯三次 B-spline KAN
  mlp.py              tanh MLP 基线
  __init__.py         五种网络的统一入口

DEM_solver/
  geometry.py         三个旋转椭圆孔的几何定义
  quadrature.py       孔边加密三角形高斯积分
  mechanics.py        平面应力、硬约束变换和相对 L2 误差

solve_porous_kan_dem.py   单个网络训练
run_five_models.py        依次运行五种网络
postprocess_paper.py      表格、L2历史曲线和场图大组图

reference/
  geometry_porous_3ellipses.json
  porous_comsol_reference.npz

results/                   训练后自动生成
paper_outputs/figures/     后处理图片
paper_outputs/tables/      CSV和LaTeX表格
```

四种KAN均为纯基函数边映射：

```text
phi(x) = sum_k c_k B_k(tanh(x))
```

不含SiLU基础分支和额外偏置。同一网络宽度、深度和基函数数量 `K` 下，四种KAN的参数量完全一致。

## 硬约束深度能量法

竖向位移通过输出变换严格施加：

```text
u2(x,y) = eps*y + eps*h*eta*(1-eta)*N2(x,y),  eta=y/h
```

因此对任意网络参数都有：

```text
u2(x,0)=0,  u2(x,h)=eps*h
```

水平位移通过减去左下角网络值得到锚定，只去除水平刚体平移。侧边和三个孔边均为自由边界，在深度能量法中作为自然边界处理，不使用边界罚项。

## 运行五种网络

建议先进入该目录：

```bash
cd Porous_Example4_Clean
```

正式计算命令：

```bash
python -u run_five_models.py \
  --device cuda \
  --basis-count 6 \
  --width 24 \
  --depth 3 \
  --adam-steps 3000 \
  --lbfgs-steps 500 \
  --log-every 100 \
  --history-stride 4 \
  --skip-existing | tee run_five_models.log
```

`--mlp-width -1` 是默认设置，会自动选择不超过KAN参数量的最大MLP宽度。五种网络使用相同的材料、几何、积分点、优化步数和随机种子。

每个模型的结果目录只保存：

```text
config.json       完整运行参数
history.csv       能量以及8项L2误差随迭代步的变化
metrics.json      最终L2误差、参数量、时间、显存和边界残差
model.pt          训练权重
quadrature.npz    积分点
fields.npz        最终全场结果
```

训练历史中的L2误差使用固定的COMSOL网格子集计算。默认 `history_stride=4`，用于降低训练过程中的评估开销；最终表格中的误差仍使用完整 `301×301` FEM参考网格。

## 论文后处理

五种网络全部完成后运行：

```bash
python -u postprocess_paper.py \
  --root results \
  --reference reference/porous_comsol_reference.npz \
  --figures paper_outputs/figures \
  --tables paper_outputs/tables \
  --dpi 600 | tee postprocess.log
```

生成内容：

```text
paper_outputs/tables/example4_metrics_compact.tex
    正文紧凑表格：u2、e22、s22、参数量和训练时间

paper_outputs/tables/example4_metrics_full.tex
    完整表格：u1、u2、e11、e22、e12、s11、s22、s12

paper_outputs/tables/example4_metrics.csv
    全部数值，便于重新排版

paper_outputs/figures/figure_example4_l2_history.pdf/png
    2×4子图；每个子图包含五种网络的相对L2误差—迭代曲线

paper_outputs/figures/figure_example4_selected_fields_and_errors.pdf/png
    一张大组图；只展示u2、e22、s22，每个量同时包含FEM参考、
    五种网络的预测云图以及对应归一化误差图
```

场图误差定义为：

```text
100 * (prediction - FEM) / max(abs(FEM))
```

默认用误差绝对值的99.5%分位数设置对称色标，以避免单个异常像素压缩整张图的色彩范围。
