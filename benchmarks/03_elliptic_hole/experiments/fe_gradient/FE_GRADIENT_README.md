# BasisKAN--DEM finite-element gradient mode

## Formulation

For a body-fitted linear triangle with nodes `a=1,2,3`, the neural network is
evaluated only at the nodal coordinates:

\[
\mathbf u_a=\mathbf u_\theta(\mathbf x_a).
\]

The displacement and its physical gradient inside the element are

\[
\mathbf u_h(\mathbf x)=\sum_{a=1}^{3}N_a(\mathbf x)\mathbf u_a,
\qquad
\nabla\mathbf u_h
=\sum_{a=1}^{3}\mathbf u_a\otimes\nabla N_a.
\]

The plane-stress strain and stress are

\[
\boldsymbol\varepsilon_h
=\frac12\left(\nabla\mathbf u_h+\nabla\mathbf u_h^{\mathsf T}\right),
\qquad
\boldsymbol\sigma_h=\mathbb C:\boldsymbol\varepsilon_h.
\]

For P1 triangles the strain is constant in each element. With no body force or
prescribed traction, the normalized DEM objective is

\[
\Pi_h(\theta)
=\frac{1}{|\Omega|}\sum_{e=1}^{N_e}
A_e\,\psi\!\left(\boldsymbol\varepsilon_h^{(e)}(\theta)\right).
\]

Backpropagation is still used with respect to the network parameters. Only the
spatial automatic differentiation is replaced by the FE shape-function
gradient.

## Files

- `solid_mechanics/problem.py`: adds `finite_element_gradient`.
- `solid_mechanics/quadrature.py`: reads P1 Gmsh meshes, computes triangle
  areas and shape gradients, recovers nodal stresses and interpolates fields.
- `solid_mechanics/__init__.py`: exports the AD and FE utilities.
- `generate_ellipse_mesh.py`: creates the body-fitted locally refined mesh.
- `train_ellipse_plate_fe.py`: supports `--gradient-mode autodiff|fe`.

The FE run writes the usual `fields.npz`, CSV and JSON files, plus
`fe_fields_raw.npz` containing unsmoothed element stresses and recovered nodal
stresses.

## Installation

```bash
pip install gmsh meshio
```

## Generate the lambda=0.1 medium mesh

```bash
cd "<HOME>/桌面/Basis-KAN/ellipse_plate_multi_kan_dem"

mkdir -p meshes

python -u generate_ellipse_mesh.py \
  --aspect 0.1 \
  --h-tip 0.002 \
  --h-hole 0.005 \
  --h-far 0.04 \
  --tip-radius 0.08 \
  --transition-distance 0.25 \
  --output "meshes/ellipse_lambda0.1_medium.msh"
```

Add `--show` to inspect the mesh in the Gmsh window.

Check the shape-function gradients and mesh geometry:

```bash
python check_fe_gradient.py \
  --mesh-file "meshes/ellipse_lambda0.1_medium.msh"
```

## Run Chebyshev KAN with FE gradients

```bash
python -u train_ellipse_plate_fe.py \
  --model chebyshev \
  --degree 4 \
  --width 30 \
  --depth 4 \
  --aspect 0.1 \
  --bc-mode clamped_top_bottom \
  --feature-mode cartesian \
  --gradient-mode fe \
  --mesh-file "meshes/ellipse_lambda0.1_medium.msh" \
  --adam-steps 1000 \
  --lbfgs-steps 1000 \
  --learning-rate 5e-4 \
  --equilibrium-weight 0 \
  --traction-weight 0 \
  --chunk-size 10000 \
  --eval-grid 1001 \
  --eval-chunk 4096 \
  --hole-points 2048 \
  --log-every 100 \
  --device cuda \
  --dtype float64 \
  --fem-hole "data/hole stress.txt" \
  --fem-tip "data/tip_stress.txt" \
  --output "results/aspect_0.1/chebyshev_degree4_fe_medium" \
  2>&1 | tee "results/chebyshev_lambda0.1_fe_medium.log"
```

## Controlled AD comparison

Use the same network and optimizer with `--gradient-mode autodiff`; the mesh
argument is then omitted. Keep the old `--n-points` value for comparison.

## Mesh convergence

Recommended tip sizes for lambda=0.1 are `0.004`, `0.002` and `0.001` m.
Compare energy, hole-boundary stress errors, tip-path errors and training time.
Use the medium mesh for all five networks only after the medium/fine results
are sufficiently close.

The recovered `fields.npz` is intended for plots and pointwise comparisons.
Use `fe_fields_raw.npz` to inspect the unsmoothed element stresses and disclose
the area-weighted nodal recovery in the paper.
