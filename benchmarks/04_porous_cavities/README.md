# Example 4 - porous plate with three elliptic cavities

Self-contained code for benchmark 4: five trial spaces, the hard-constraint
deep energy solver, the COMSOL reference and the paper post-processing.

```
KAN_NN/          chebyshev.py legendre.py gaussian_rbf.py bspline.py mlp.py
DEM_solver/      geometry.py quadrature.py mechanics.py
solve_porous_kan_dem.py   train one network
run_five_models.py        train all five in sequence
postprocess_paper.py      tables, L2 histories and the field composite
reference/       geometry_porous_3ellipses.json, porous_comsol_reference.npz
```

All four KANs use a pure basis-function edge map `phi(x) = sum_k c_k B_k(tanh(x))`
with no SiLU branch and no extra bias, so at equal width, depth and `K` the four
KANs have exactly the same parameter count. The MLP baseline is size-matched to
that budget.

Run:

```bash
python run_five_models.py
python postprocess_paper.py
```

See `README_CN.md` for the original (Chinese) notes.
