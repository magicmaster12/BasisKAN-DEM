# Example 2: quarter plate with a circular hole

This directory is the clean, reproducible version of the second numerical
example.  It contains only the five trial spaces, one deep-energy solver, one
post-processor and the COMSOL reference data.

## Fair-comparison settings

- Chebyshev, Legendre, Gaussian RBF and cubic B-spline KANs all use
  `[2, 24, 24, 24, 2]` and six basis functions per edge.
- Each KAN therefore contains exactly 7,488 trainable basis coefficients.
- KAN edges contain only `sum_k c_k B_k(tanh(x))`: there is no `w*x+b`, SiLU
  residual/base branch or layer bias.
- The conventional tanh MLP uses `[2, 58, 61, 58, 2]` and 7,487 parameters.
  The one-parameter difference from the KAN budget is negligible (0.013%).
- All models use the same seed, double precision, hard boundary
  transformation, optimizer schedule, quadrature points and reference data.
- COMSOL fields are used only for monitoring and final evaluation; they do not
  enter the loss.

The MLP retains its ordinary affine layers.  Removing the MLP biases would
force a globally odd network and would no longer be a representative MLP
baseline.  The no-base-branch/no-bias restriction applies to the four KANs.

## Quadrature

The solver contains no Monte-Carlo integration path.  It creates one fixed
triangulation and applies the seven-point, degree-five Dunavant Gaussian rule
to every triangle.  Defaults (`39 x 39` background nodes and 161 hole-arc
nodes) give 2,960 triangles and 20,720 fixed quadrature points.  The integrated
domain area has a relative error of approximately `5.2e-7`.

## Run the five models

Run these commands from this directory:

```bash
python -u solve_quarter_hole_kan_dem.py --model mlp \
  --output results_quarter_hole/mlp --device cuda --dtype float64 \
  --adam-steps 3000 --lbfgs-steps 3000 --chunk 2048

python -u solve_quarter_hole_kan_dem.py --model chebyshev \
  --output results_quarter_hole/chebyshev --device cuda --dtype float64 \
  --basis-count 6 --adam-steps 3000 --lbfgs-steps 3000 --chunk 2048

python -u solve_quarter_hole_kan_dem.py --model legendre \
  --output results_quarter_hole/legendre --device cuda --dtype float64 \
  --basis-count 6 --adam-steps 3000 --lbfgs-steps 3000 --chunk 2048

python -u solve_quarter_hole_kan_dem.py --model gaussian_rbf \
  --output results_quarter_hole/gaussian_rbf --device cuda --dtype float64 \
  --basis-count 6 --rbf-width 1.5 \
  --adam-steps 3000 --lbfgs-steps 3000 --chunk 2048

python -u solve_quarter_hole_kan_dem.py --model bspline \
  --output results_quarter_hole/bspline --device cuda --dtype float64 \
  --basis-count 6 --bspline-degree 3 \
  --adam-steps 3000 --lbfgs-steps 3000 --chunk 2048
```

Add `--overwrite` only when an existing result directory is intentionally to
be replaced.  Reduce `--chunk` if GPU memory is insufficient; this changes
only memory consumption, not the fixed integral.

## Post-process

```bash
python -u postprocess_quarter_hole.py \
  --root results_quarter_hole \
  --output paper_outputs_quarter_hole \
  --dpi 600
```

The script creates the combined reference/error fields, relative-error bars,
error histories, hole-boundary stress profiles, a CSV summary and a LaTeX
table sized to `\textwidth`.
