#!/usr/bin/env bash
set -euo pipefail
python -u train_ellipse_plate.py \
  --basis jacobi22 --basis-count 6 --aspect 1 \
  --width 16 --depth 2 --n-points 2048 \
  --adam-steps 20 --lbfgs-steps 0 \
  --eval-grid 61 --hole-points 256 \
  --device cpu --output results_quick/aspect_1/jacobi22_k6

