# Example 5 - heterogeneous plate with three elliptic inclusions

Benchmark 5 reuses the geometry of benchmark 4, but the ellipses are perfectly
bonded elastic inclusions rather than voids. It is provided as an additional
validation case; the four-benchmark manuscript uses examples 1-4.

Default materials:

```
matrix    E_m = 210000 MPa, nu_m = 0.3
inclusion E_i = 262500 MPa = 1.25 E_m, nu_i = 0.3
```

```
KAN_NN/          chebyshev.py legendre.py gaussian_rbf.py bspline.py mlp.py
DEM_solver/      geometry.py quadrature.py mechanics.py  (patchwise material)
reference/       generate_fem_reference.py + interface-matched FEM reference
solve_heterogeneous_kan_dem.py   train one network
run_five_models.py               train all five in sequence
postprocess_paper.py             all tables and figures
```

The quadrature is refined across the inclusion/matrix interfaces, and the FEM
reference is generated with a mesh that conforms to those interfaces.

Run:

```bash
python reference/generate_fem_reference.py
python run_five_models.py
python postprocess_paper.py
```

See `README_CN.md` for the original (Chinese) notes.
