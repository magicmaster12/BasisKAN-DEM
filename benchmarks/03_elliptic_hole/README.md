# Multi-basis KAN–DEM for an elliptic-hole plate

This project refactors the original single-file experiment into a reusable
network library plus a solid-mechanics problem driver. It follows the clean
organization of J-PIKAN while using independently implemented, matched-capacity
basis layers.

## Included networks

All KAN families use exactly `K` basis coefficients on every network edge:

- Chebyshev;
- Gaussian RBF;
- cubic/open-uniform B-spline;
- Jacobi `(1,1)`, `(2,2)`, `(3,3)`;
- Legendre, Hermite, Laguerre, Bessel and Taylor polynomials;
- Fourier and fixed-center wavelet bases;
- a conventional tanh MLP baseline.

High-order families are normalized by their RMS value on `[-1,1]`. This
substantially improves optimization stability and makes the `K=4,6,8`
comparison fairer than directly using raw polynomials with very different
magnitudes.

## Mechanics formulation

For plane stress,

`Pi = integral_Omega 0.5 * epsilon:C:epsilon dOmega`.

Displacement boundary conditions are built into the network output exactly.
Two choices are available:

- `clamped_top_bottom`: reproduces the original code, with `ux=0` and
  `uy=+/-U0` on the upper/lower edges;
- `symmetric_uniaxial`: standard centered-hole tension, with prescribed `uy`,
  free lateral contraction and exact reflection symmetries.

The default high-accuracy objective augments the deep energy with small
equilibrium and natural-traction residuals:

`loss = energy + w_eq * ||div(sigma)||^2 + w_t * ||sigma*n||^2`.

Set both weights to zero for a pure DEM calculation.

## Structure

```text
KAN_NN/                  unified basis/KAN library
solid_mechanics/         geometry, quadrature and plane-stress physics
train_ellipse_plate.py   one problem/basis run
run_ablation.py          sequential basis/aspect/K sweep
postprocess_results.py   tables and publication figures
tests/test_smoke.py      derivatives, hard BC and quadrature checks
legacy/                  original scripts supplied by the user
scripts/                 quick and full run examples
```

## Installation and check

```bash
pip install -r requirements.txt
python -m unittest tests.test_smoke -v
```

## Quick smoke run

```bash
bash scripts/run_quick.sh
```

## One production case

```bash
python -u train_ellipse_plate.py \
  --basis jacobi22 --basis-count 6 \
  --aspect 1 --width 32 --depth 3 \
  --n-points 20000 \
  --adam-steps 3000 --lbfgs-steps 1000 \
  --equilibrium-weight 1e-4 --traction-weight 1e-3 \
  --device cuda \
  --output results/aspect_1/jacobi22_k6
```

To use the physically standard lateral-free tensile condition, add:

```bash
--bc-mode symmetric_uniaxial
```

Do not compare a `symmetric_uniaxial` run against COMSOL data generated with
the old clamped boundary condition (or vice versa).

## Run the complete comparison

```bash
bash scripts/run_full_ablation.sh
```

The complete command is deliberately large: 14 networks × 3 values of K × 6
aspect ratios. Start with one aspect and `K=6` before committing to the sweep.

## Postprocessing

```bash
python postprocess_results.py --root results --output figures
```

Each case saves:

- `config.json`, `model.pt`, `history.csv`, `metrics.json`;
- `quadrature.npz`, `fields.npz`;
- `hole_stress.csv`, `tip_path.csv`;
- optional COMSOL/FEM comparison CSV files.

## Accuracy recommendations

1. Use float64 for stresses and thin ellipses.
2. Begin with `K=6`; a larger K is not automatically more accurate.
3. Retain hole-aware features and importance quadrature near ellipse tips.
4. Compare total parameter counts, not only K.
5. Run at least three random seeds for paper tables.
6. Report displacement, stress, free-boundary traction and runtime together.
7. Perform point-count and optimizer convergence studies before claiming one
   basis is superior.

## J-PIKAN relationship

The J-PIKAN fluid scripts cannot simply be reused because the Navier–Stokes
residual, outputs and boundary conditions differ from elasticity. This project
reuses the architectural idea—separate basis library and problem driver—but
implements the plane-stress energy, stress recovery, hard mechanical boundary
conditions and near-hole quadrature specifically for solid mechanics. See
`NOTICE.md` for citation and licensing details.

