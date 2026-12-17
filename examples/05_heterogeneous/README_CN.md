# 论文算例 5：含三个椭圆夹杂的非均质板

本目录包含五种网络、硬约束深度能量求解器、界面匹配 FEM 参考解生成器，以及一次性论文后处理。几何沿用算例 4 的单位方板和三个旋转椭圆；区别是椭圆区域由空洞改为与基体完美粘结的弹性夹杂。

默认材料参数为

```text
基体：E_m = 210000 MPa, nu_m = 0.3
夹杂：E_i = 262500 MPa = 1.25 E_m, nu_i = 0.3
```

## 目录结构

```text
KAN_NN/
  chebyshev.py                  Chebyshev KAN
  legendre.py                   Legendre KAN
  gaussian_rbf.py               Gaussian RBF-KAN
  bspline.py                    三次 B-spline KAN
  mlp.py                        参数量匹配的 tanh MLP

DEM_solver/
  geometry.py                   三个旋转椭圆夹杂及穿界面取线
  quadrature.py                 夹杂界面加密的三角形积分
  mechanics.py                  分片材料、硬约束和误差计算

reference/
  geometry_heterogeneous_3ellipses.json
  generate_fem_reference.py
  heterogeneous_fem_reference.npz
  heterogeneous_fem_mesh.msh
  heterogeneous_fem_summary.json

solve_heterogeneous_kan_dem.py  单个网络训练
run_five_models.py              顺序运行五种网络
postprocess_paper.py            一次生成全部论文图表
```

四种 KAN 使用纯基函数边映射

```text
phi(x) = sum_k c_k B_k(tanh(x))
```

不含基础分支和额外偏置。在相同宽度、深度和基函数数量下，四种 KAN 的参数量一致。

## 物理模型与硬约束

区域为单位方板。底边满足 `u2=0`，顶边满足 `u2=eps*h`，其中 `eps=1e-3`；侧边无外力，左下角固定一个水平自由度以消除刚体平移。网络输出采用

```text
u2(x,y) = eps*y + eps*h*eta*(1-eta)*N2(x,y),  eta=y/h
```

因此上下边的竖向位移对任意网络参数均严格满足。位移场由一个连续网络表示；分片本构张量进入势能积分，因此位移连续性由试函数直接保证，界面牵引连续性由能量弱式自然满足，不使用界面罚项。

## 环境

```bash
python -m pip install numpy scipy matplotlib torch gmsh
```

项目已经包含正式 FEM 参考解。只有修改几何、材料或网格参数时才需要重新生成：

```bash
python -u reference/generate_fem_reference.py \
  | tee reference/fem_reference.log
```

默认参考网格约含 11.8 万节点和 23.5 万个三角形，并与三个夹杂界面严格匹配。

## 正式训练

在项目根目录运行：

```bash
python -u run_five_models.py \
  --results results_lbfgs3000 \
  --device cuda \
  --basis-count 6 \
  --width 24 \
  --depth 3 \
  --adam-steps 3000 \
  --lbfgs-steps 3000 \
  --learning-rate 5e-4 \
  --log-every 100 \
  --history-stride 4 \
  --checkpoint-every 1500 \
  --skip-existing \
  | tee run_five_models_lbfgs3000.log
```

建议先让五个模型使用完全相同的 3000 Adam + 3000 L-BFGS 设置。只有误差历史明确表明某个模型继续降低离散势能却增大 FEM 场误差时，才采用相应早期检查点。若需单独限制 Legendre 的 L-BFGS 步数，可添加 `--legendre-lbfgs-steps N`。

每个模型目录包含：

```text
config.json       运行配置
history.csv       势能和八项相对 L2 误差历史
metrics.json      最终误差、参数量、时间和显存
model.pt          最终权重
quadrature.npz    体积分点与材料分区
fields.npz        全场及穿界面取线数据
checkpoints/      阶段边界和指定间隔的权重
```

## 一次性论文后处理

```bash
python -u postprocess_paper.py \
  --root results_lbfgs3000 \
  --reference reference/heterogeneous_fem_reference.npz \
  --geometry-json reference/geometry_heterogeneous_3ellipses.json \
  --figures paper_outputs/figures \
  --tables paper_outputs/tables \
  --dpi 600 \
  | tee postprocess.log
```

该命令输出：

```text
paper_outputs/figures/figure_example5_setup.pdf/png
paper_outputs/figures/figure_example5_l2_history.pdf/png
paper_outputs/figures/figure_example5_selected_fields_and_errors.pdf/png
paper_outputs/figures/figure_example5_interface_profiles.pdf/png

paper_outputs/tables/example5_metrics_compact.tex
paper_outputs/tables/example5_metrics_full.tex
paper_outputs/tables/example5_metrics.csv
paper_outputs/tables/example5_interface_profiles.csv
paper_outputs/tables/example5_summary.json
```

综合场图比较 `u2`、`epsilon22` 和 `sigma22` 的 FEM 参考场、五种网络预测及归一化误差。穿界面曲线沿第一个椭圆夹杂的长轴延伸，红色虚线表示两个界面位置，用于比较各网络对材料跳变和界面附近高梯度的解析能力。

全场相对误差采用

```text
||q_net - q_FEM||_2 / ||q_FEM||_2
```

后处理还在夹杂边界邻域内单独计算界面带误差，避免全场误差掩盖界面局部误差。
