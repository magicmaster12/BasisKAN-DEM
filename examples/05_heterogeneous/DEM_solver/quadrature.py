"""Deterministic interface-refined quadrature for the composite benchmark."""

from __future__ import annotations

import numpy as np

from .geometry import (
    Ellipse, ellipse_points, exact_inclusion_area, inclusion_mask, unique_rows,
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
    edge_x = np.linspace(0.0, plate_width, count)
    edge_y = np.linspace(0.0, plate_height, count)
    return np.vstack((
        np.column_stack((edge_x, np.zeros_like(edge_x))),
        np.column_stack((edge_x, np.full_like(edge_x, plate_height))),
        np.column_stack((np.zeros_like(edge_y), edge_y)),
        np.column_stack((np.full_like(edge_y, plate_width), edge_y)),
    ))


def interface_ring_nodes(ellipse: Ellipse, ring_scales,
                         points_per_ring: int, plate_width: float,
                         plate_height: float) -> list[np.ndarray]:
    rings: list[np.ndarray] = []
    for scale in ring_scales:
        ring = ellipse_points(ellipse, points_per_ring, scale)
        inside = ((ring[:, 0] >= 0.0) & (ring[:, 0] <= plate_width)
                  & (ring[:, 1] >= 0.0) & (ring[:, 1] <= plate_height))
        rings.append(ring[inside])
    return rings


def build_quadrature(
    plate_width: float,
    plate_height: float,
    ellipses: list[Ellipse],
    nx: int = 61,
    ny: int = 61,
    boundary_points: int = 160,
    ring_scales=(0.75, 0.90, 1.0, 1.10, 1.25, 1.50),
    order: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return quadrature points/weights and the underlying triangular mesh."""
    from scipy.spatial import Delaunay

    if order not in TRIANGLE_RULES:
        raise ValueError("quad_order must be 1 or 2")

    x = np.linspace(0.0, plate_width, nx)
    y = np.linspace(0.0, plate_height, ny)
    xx, yy = np.meshgrid(x, y)
    grid = np.column_stack((xx.ravel(), yy.ravel()))

    additions = [outer_boundary_points(
        plate_width, plate_height, max(nx, ny) * 2)]
    for ellipse in ellipses:
        additions.extend(interface_ring_nodes(
            ellipse, ring_scales, boundary_points,
            plate_width, plate_height))
    nodes = unique_rows(np.vstack((grid, *additions)))

    triangles = Delaunay(nodes).simplices.copy()
    vertices = nodes[triangles]
    centroid = vertices.mean(axis=1)
    in_plate = ((centroid[:, 0] >= -1.0e-12)
                & (centroid[:, 0] <= plate_width + 1.0e-12)
                & (centroid[:, 1] >= -1.0e-12)
                & (centroid[:, 1] <= plate_height + 1.0e-12))
    triangles, vertices = triangles[in_plate], vertices[in_plate]

    edge1 = vertices[:, 1] - vertices[:, 0]
    edge2 = vertices[:, 2] - vertices[:, 0]
    area = 0.5 * np.abs(edge1[:, 0] * edge2[:, 1]
                        - edge1[:, 1] * edge2[:, 0])
    positive = area > 1.0e-14
    area, triangles, vertices = area[positive], triangles[positive], vertices[positive]

    barycentric, rule_weights = TRIANGLE_RULES[order]
    points = np.einsum("qv,tvd->tqd", barycentric, vertices).reshape(-1, 2)
    weights = (area[:, None] * rule_weights[None, :]).reshape(-1)
    return points, weights, nodes, triangles


def area_report(points: np.ndarray, weights: np.ndarray, plate_width: float,
                plate_height: float, ellipses: list[Ellipse]) -> dict[str, float]:
    exact_total = plate_width * plate_height
    exact_inclusion = exact_inclusion_area(ellipses)
    integrated_total = float(np.sum(weights))
    inside = inclusion_mask(points, ellipses)
    integrated_inclusion = float(np.sum(weights[inside]))
    return {
        "integrated_area": integrated_total,
        "exact_material_area": exact_total,
        "relative_area_error": abs(integrated_total - exact_total) / exact_total,
        "exact_inclusion_area": exact_inclusion,
        "integrated_inclusion_area": integrated_inclusion,
        "relative_inclusion_area_error": (
            abs(integrated_inclusion - exact_inclusion) / exact_inclusion),
        "inclusion_fraction": exact_inclusion / exact_total,
    }


__all__ = [
    "TRIANGLE_RULES", "area_report", "build_quadrature",
    "interface_ring_nodes", "outer_boundary_points",
]
