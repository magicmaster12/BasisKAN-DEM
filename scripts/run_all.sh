#!/usr/bin/env bash
# Reproduce the five benchmarks of the BasisKAN-DEM study.
# Each example is self-contained: it ships its own KAN_NN package because the
# five copies differ (example 03 is refactored into basis_functions/layers).
set -euo pipefail

python benchmarks/01_kirchhoff_plate/solve_kirchhoff_plate_gaussian.py
python benchmarks/02_quarter_hole/solve_quarter_hole_kan_dem.py
python benchmarks/03_elliptic_hole/train_ellipse_plate.py
python benchmarks/04_porous_cavities/run_five_models.py
python benchmarks/05_heterogeneous/run_five_models.py

echo "Now postprocess each example, e.g.:"
echo "  python benchmarks/03_elliptic_hole/postprocess_results.py --aspect 1"
