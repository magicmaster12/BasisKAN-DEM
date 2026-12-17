# Five-network Kirchhoff plate benchmark

This folder contains a fair hard-constrained deep-energy comparison of:

- Chebyshev KAN;
- Legendre KAN;
- Gaussian RBF-KAN;
- cubic B-spline KAN;
- parameter-matched tanh MLP.

The four KANs use the same architecture and coefficient count. The MLP width
is selected automatically to match that count. All models use the same LHS
quadrature points, optimization budget, Navier reference and exact trial
transformation. Reference fields are used only for monitoring and final
assessment, never in the loss or stopping rule.

## Recommended 5090 run

```bash
python -u solve_kirchhoff_plate.py \
  --model all \
  --output results_kirchhoff_plate \
  --device cuda \
  --dtype float64 \
  --width 24 \
  --depth 3 \
  --basis-count 6 \
  --train-points 20000 \
  --validation-points 20000 \
  --adam-steps 3000 \
  --adam-batch 4096 \
  --lbfgs-steps 2000 \
  --chunk 1000 \
  --overwrite
```

Run one model by replacing `--model all` with `mlp`, `chebyshev`, `legendre`,
`gaussian_rbf`, or `bspline`.

## Paper postprocessing

```bash
python -u postprocess_kirchhoff_plate.py \
  --root results_kirchhoff_plate \
  --output paper_outputs_kirchhoff_plate \
  --dpi 600
```

The postprocessor writes vector PDF and 600-dpi PNG figures, a detailed CSV,
and a compact LaTeX table. The most useful main-text outputs are:

1. `fig_training_history.pdf`: energy, deflection and aggregate moment errors;
2. `fig_moment_xx_error_fields.pdf`: a direct test of second-AD accuracy;
3. `fig_centerline_comparison.pdf`: deflection and bending moment profiles;
4. `table_kirchhoff_five_models.tex`: compact accuracy/cost comparison.

The deflection and curvature field montages can be moved to supplementary
material if the main paper becomes too long.
