"""Cavity-refined triangular Gaussian quadrature for the porous benchmark.

The deep-energy functional is integrated over the *material* region only.  The
rule is deterministic (no Monte-Carlo resampling), which matters because the
five trial spaces must see exactly the same integration points:

1. a background grid over the square, with cavity points removed;
2. the exact outer-boundary nodes;
3. for every cavity, its own boundary plus concentric rings at the requested
   ``ring_scales`` -- this is what resolves the stress concentration at the
   cavity rims;
4. a Delaunay triangulation of all nodes, whose triangles are then classified
   by their centroid, so the triangulated hole interiors are dropped.

Classifying by centroid rather than by edge midpoints is deliberate: testing
straight chords against the curved ellipse would delete the thin material
sliver between each inscribed chord and its arc.

The integrated area is checked against the analytic cavity area, so a too
coarse ring resolution fails loudly instead of quietly biasing the energy.
"""

from __future__ import annotations

import numpy as np

from .geometry import (
    Ellipse, ellipse_points, material_area, material_mask, unique_rows,
)

TRIANGLE_RULES = {
    1: (np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]), np.array([1.0])),
    2: (
        np.array([
            [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
        ]),
        np.full(3, 1.0 / 3.0),
    ),
}


def outer_boundary_points(plate_width: float, plate_height: float,
                          count: int) -> np.ndarray:
    """Nodes along the four edges of the square plate."""
    edge_x = np.linspace(0.0, plate_width, count)
    edge_y = np.linspace(0.0, plate_height, count)
    return np.vstack((
        np.column_stack((edge_x, np.zeros_like(edge_x))),
        np.column_stack((edge_x, np.full_like(edge_x, plate_height))),
        np.column_stack((np.zeros_like(edge_y), edge_y)),
        np.column_stack((np.full_like(edge_y, plate_width), edge_y)),
    ))


def cavity_ring_nodes(ellipse: Ellipse, ring_scales, points_per_ring: int,
                      plate_width: float, plate_height: float,
                      ellipses: list[Ellipse]) -> list[np.ndarray]:
    """Boundary and offset rings of one cavity, clipped to the plate and solid."""
    rings = []
    for scale in ring_scales:
        ring = ellipse_points(ellipse, points_per_ring, scale)
        inside = (
            (ring[:, 0] >= 0.0) & (ring[:, 0] <= plate_width)
            & (ring[:, 1] >= 0.0) & (ring[:, 1] <= plate_height)
        )
        ring = ring[inside]
        if scale > 1.0:
            ring = ring[material_mask(ring, ellipses)]
        rings.append(ring)
    return rings


def build_quadrature(
    plate_width: float,
    plate_height: float,
    ellipses: list[Ellipse],
    nx: int = 61,
    ny: int = 61,
    boundary_points: int = 160,
    ring_scales=(1.0, 1.15, 1.40, 1.80),
    order: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(points, weights, nodes, triangles)`` of the material quadrature."""
    from scipy.spatial import Delaunay

    if order not in TRIANGLE_RULES:
        raise ValueError("quad_order must be 1 or 2")

    x = np.linspace(0.0, plate_width, nx)
    y = np.linspace(0.0, plate_height, ny)
    xx, yy = np.meshgrid(x, y)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    grid = grid[material_mask(grid, ellipses)]

    additions = [outer_boundary_points(plate_width, plate_height, max(nx, ny) * 2)]
    for ellipse in ellipses:
        additions.extend(
            cavity_ring_nodes(ellipse, ring_scales, boundary_points,
                              plate_width, plate_height, ellipses)
        )
    nodes = unique_rows(np.vstack((grid, *additions)))

    triangles = Delaunay(nodes).simplices.copy()
    centroid = nodes[triangles].mean(axis=1)
    keep = material_mask(centroid, ellipses)
    triangles = triangles[keep]
    vertices = nodes[triangles]

    edge1 = vertices[:, 1] - vertices[:, 0]
    edge2 = vertices[:, 2] - vertices[:, 0]
    area = 0.5 * np.abs(edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0])
    positive = area > 1.0e-14
    area, triangles, vertices = area[positive], triangles[positive], vertices[positive]

    barycentric, rule_weights = TRIANGLE_RULES[order]
    points = np.einsum("qv,tvd->tqd", barycentric, vertices).reshape(-1, 2)
    weights = (area[:, None] * rule_weights[None, :]).reshape(-1)
    return points, weights, nodes, triangles


def area_report(points: np.ndarray, weights: np.ndarray, plate_width: float,
                plate_height: float, ellipses: list[Ellipse]) -> dict[str, float]:
    """Integrated versus analytic material area and the resulting porosity."""
    exact = material_area(plate_width, plate_height, ellipses)
    integrated = float(np.sum(weights))
    return {
        "integrated_area": integrated,
        "exact_material_area": exact,
        "relative_area_error": abs(integrated - exact) / exact,
        "porosity": 1.0 - exact / (plate_width * plate_height),
    }


__all__ = [
    "TRIANGLE_RULES", "area_report", "build_quadrature", "cavity_ring_nodes",
    "outer_boundary_points",
]
