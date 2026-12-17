# BasisKAN-DEM（中文说明）

用 **Deep Energy Method（DEM）** 求解的基函数参数化 Kolmogorov--Arnold 网络，
面向弹性结构问题：试空间通过硬约束构造，边界条件由边函数精确承载，网络只需
最小化总势能，不需要强形式残差、不需要边界损失项。

本仓库所有算例的 `equilibrium_weight = traction_weight = 0`。

## 主要结论

全局支撑的正交多项式边基（Chebyshev、Legendre）在**导数量**（应变、应力、
弯矩）上优于局部支撑的 B-spline 与 Gaussian RBF 基，也优于参数量对齐的 MLP；
而位移精度上各基差距很小。

| 序号 | 算例 | 目录 |
|---|---|---|
| 1 | `Kirchhoff_Plate_Example1` | Kirchhoff plate bending | [benchmarks/01_kirchhoff_plate](benchmarks/01_kirchhoff_plate) |
| 2 | `Elastic_Plate_Example2_Clean` | Quarter plate with a circular hole | [benchmarks/02_quarter_hole](benchmarks/02_quarter_hole) |
| 3 | `ellipse_plate_multi_kan_dem3` | Plate with a central elliptical hole | [benchmarks/03_elliptic_hole](benchmarks/03_elliptic_hole) |
| 4 | `Porous_Example4_Clean` | Porous plate with three elliptic cavities | [benchmarks/04_porous_cavities](benchmarks/04_porous_cavities) |
| 5 | `Heterogeneous_Example5_Clean` | Heterogeneous plate (extra validation) | [benchmarks/05_heterogeneous](benchmarks/05_heterogeneous) |

算例 5（非均匀板）作为附加验证收录，论文正文使用算例 1--4。

## 复现协议

* `dtype = float64`，`seed = 42`，每个配置训练一次。
* Adam + L-BFGS 两阶段，实际步数记录在各 `results/*/config.json`。
* 精度以相对 `L2` 误差衡量（全场 / 孔边 / 尖端路径），参考解来自 Abaqus 或 COMSOL。
* 硬约束精确满足：所有记录的 run 中 `essential_boundary_max_error_m = 0`。
* `hole_rms_traction_pa` 作为不依赖 FEM 对比的自然边界条件检查量。

## 快速开始

```bash
pip install -r requirements.txt
cd benchmarks/02_quarter_hole
python solve_quarter_hole_kan_dem.py --model chebyshev --degree 4
```

## 未收录的大文件

全场快照（`fields.npz`）、权重（`.pt`）、网格（`.msh`）、COMSOL 全场导出以及
超大矢量图未纳入仓库，完整清单见 `EXCLUDED.log`，另行归档（Zenodo DOI 待补）。

## 许可

MIT，见 [LICENSE](LICENSE)。
