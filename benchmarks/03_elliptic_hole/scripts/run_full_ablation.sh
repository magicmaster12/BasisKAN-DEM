#!/usr/bin/env bash
set -euo pipefail
python -u run_ablation.py \
  --bases chebyshev gaussian_rbf bspline jacobi11 jacobi22 jacobi33 \
          legendre hermite laguerre bessel taylor fourier wavelet mlp \
  --basis-counts 4 6 8 \
  --aspects 1.0 0.5 0.2 0.1 0.05 0.02 \
  --width 32 --depth 3 --n-points 20000 \
  --adam-steps 3000 --lbfgs-steps 1000 \
  --equilibrium-weight 1e-4 --traction-weight 1e-3 \
  --device cuda --skip-existing \
  2>&1 | tee full_ablation.log

