# Manuscript <-> repository mapping

| Manuscript | Code | Key outputs |
|---|---|---|
| Sec. 3.1 Kirchhoff plate, Table 1-2, Fig. 2-3 | `benchmarks/01_kirchhoff_plate` | `results_kirchhoff/*/metrics.json` |
| Sec. 3.2 Quarter plate + circular hole, Table 3-4, Fig. 4-7 | `benchmarks/02_quarter_hole` | `results_quarter_hole/*/metrics.json` |
| Sec. 3.3 Elliptic hole, lambda = 1 / 0.5 / 0.1, Table 5, Fig. 8-14 | `benchmarks/03_elliptic_hole` | `results/aspect_*/<run>/hole_fem_comparison.csv` |
| Sec. 3.4 Porous plate, Table 6, Fig. 15-17 | `benchmarks/04_porous_cavities` | `results_*/<run>/metrics.json` |
| (not in the manuscript) Heterogeneous plate | `benchmarks/05_heterogeneous` | `results_lbfgs3000/*/metrics.json` |

## Notes for anyone re-running the numbers

1. **Sample counts differ between aspects in example 3.** The lambda = 1 runs
   used `n_points = 20000`, while lambda = 0.5 and 0.1 used `n_points = 80000`.
   Cross-aspect comparisons therefore include a resolution change; see each
   `config.json`.
2. **Optimiser budgets in example 3, lambda = 1 are not uniform**
   (Chebyshev 3000 Adam steps, B-spline 400 L-BFGS steps, MLP 2000 L-BFGS
   steps, the rest 1000/1000). Aspects 0.5 and 0.1 are uniform at 1000/1000.
3. **Tip-path shear error is not meaningful.** Along the tip path the FEM
   reference for sigma_xy has a norm of about 6 Pa against 2365 Pa for
   sigma_xx, so `tip_relative_l2_sxy` divides by a near-zero quantity and
   returns values of 250 % - 26000 %. It is reported in `metrics.json` but is
   not used anywhere in the manuscript.
4. **Example 3, lambda = 0.1 is only marginally converged** for every basis:
   the hole-boundary traction residual is 10 - 20 % of the peak stress there,
   against 0.7 - 2.5 % at lambda = 1.
