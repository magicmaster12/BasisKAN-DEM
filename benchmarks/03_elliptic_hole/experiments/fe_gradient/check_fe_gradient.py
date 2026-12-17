#!/usr/bin/env python3
"""Small consistency check for the P1 FE-gradient implementation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from solid_mechanics.problem import finite_element_gradient
from solid_mechanics.quadrature import load_linear_triangle_mesh, triangle_geometry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-file", type=Path, default=None)
    args = parser.parse_args()

    nodes = np.array(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    elements, areas, shape_gradients = triangle_geometry(
        nodes, np.array(((0, 1, 2),), dtype=np.int64)
    )
    # Exact linear field: u_x=2x+3y, u_y=-x+4y.
    displacement = np.column_stack((
        2.0*nodes[:, 0]+3.0*nodes[:, 1],
        -nodes[:, 0]+4.0*nodes[:, 1],
    ))
    gradient = finite_element_gradient(
        torch.as_tensor(displacement[elements], dtype=torch.float64),
        torch.as_tensor(shape_gradients, dtype=torch.float64),
    ).numpy()
    expected = np.array((((2.0, 3.0), (-1.0, 4.0)),))
    if not np.allclose(gradient, expected, rtol=0.0, atol=1.0e-13):
        raise AssertionError(f"gradient mismatch: {gradient} != {expected}")
    if not np.allclose(areas, (0.5,)):
        raise AssertionError(f"area mismatch: {areas}")
    print("Linear-field FE-gradient check: passed")

    if args.mesh_file is not None:
        mesh = load_linear_triangle_mesh(args.mesh_file)
        print(f"Mesh nodes: {len(mesh.nodes)}")
        print(f"Mesh triangles: {len(mesh.elements)}")
        print(f"Mesh area: {mesh.area:.12g}")
        print(
            "Partition-of-unity gradient error: "
            f"{np.max(np.abs(mesh.shape_gradients.sum(axis=1))):.3e}"
        )


if __name__ == "__main__":
    main()
