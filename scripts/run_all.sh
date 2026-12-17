#!/usr/bin/env bash
# Reproduce the five benchmarks of the BasisKAN-DEM study.
# Each example is self-contained: it ships its own KAN_NN package because the
# five copies differ (example 03 is refactored into basis_functions/layers).
set -euo pipefail

python examples/01_kirchhoff_plate/solve_kirchhoff_plate_gaussian.py
python examples/02_quarter_hole/solve_quarter_hole_kan_dem.py
python examples/03_elliptic_hole/train_ellipse_plate.py
python examples/04_porous_cavities/run_five_models.py
python examples/05_heterogeneous/run_five_models.py

echo "Now postprocess each example, e.g.:"
echo "  python examples/03_elliptic_hole/postprocess_results.py --aspect 1"
