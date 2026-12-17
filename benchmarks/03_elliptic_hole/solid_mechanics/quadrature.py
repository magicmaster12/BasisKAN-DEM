"""Importance quadrature for a rectangular plate with a centered ellipse."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .problem import Geometry


def sample_domain(
    geometry: Geometry, n_points: int, seed: int = 42, y_power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    if n_points < 64 or y_power < 1.0:
        raise ValueError("n_points >= 64 and y_power >= 1 are required")
    a, b = geometry.hole_a, geometry.hole_b
    xlim, ylim = geometry.half_width, geometry.half_height
    tip_radius = min(a * geometry.aspect**2, 0.02 * xlim)
    radii = sorted({
        tip_radius, min(5 * tip_radius, 0.24 * xlim),
        min(25 * tip_radius, 0.24 * xlim), 0.05 * xlim, 0.20 * xlim,
    })
    bounds = [-xlim, xlim, -a, a]
    for tip in (-a, a):
        for radius in radii:
            bounds.extend((tip - radius, tip + radius))
    bounds = np.array(sorted({float(np.clip(x, -xlim, xlim)) for x in bounds}))
    intervals = [(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])
                 if hi - lo > 1.0e-12]
    total_pairs = max(n_points // 2, len(intervals))
    lengths = np.asarray([hi - lo for lo, hi in intervals])
    targets = (total_pairs - len(intervals)) * (
        0.5 / len(intervals) + 0.5 * lengths / lengths.sum()
    )
    allocations = np.floor(targets).astype(int) + 1
    remainder = total_pairs - int(allocations.sum())
    if remainder > 0:
        order = np.argsort(targets - np.floor(targets))[::-1]
        allocations[order[:remainder]] += 1

    point_parts, weight_parts = [], []
    for index, ((lo, hi), pairs) in enumerate(zip(intervals, allocations)):
        exponent = math.ceil(math.log2(pairs))
        uv = qmc.Sobol(d=2, scramble=True, seed=seed + index).random_base2(exponent)[:pairs]
        x = lo + (hi - lo) * uv[:, 0]
        ratio = np.clip(x / a, -1.0, 1.0)
        inner_y = np.where(
            np.abs(x) < a, b * np.sqrt(np.maximum(0.0, 1.0 - ratio**2)), 0.0
        )
        t = uv[:, 1]
        y = inner_y + (ylim - inner_y) * t**y_power
        weights = (
            (hi - lo) * (ylim - inner_y) * y_power
            * np.maximum(t, 1.0e-15)**(y_power - 1.0) / pairs
        )
        point_parts.extend((np.column_stack((x, y)), np.column_stack((x, -y))))
        weight_parts.extend((weights, weights))
    points = np.concatenate(point_parts)
    weights = np.concatenate(weight_parts)
    level = (points[:, 0] / a)**2 + (points[:, 1] / b)**2
    if np.any(level < 1.0 - 1.0e-12):
        raise AssertionError("quadrature point inside the hole")
    return points, weights


def sample_natural_boundary(
    geometry: Geometry, points_per_part: int, bc_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return points, normals, weights and free-traction component masks."""
    a, b = geometry.hole_a, geometry.hole_b
    xlim, ylim = geometry.half_width, geometry.half_height
    n = max(int(points_per_part), 16)
    theta = (np.arange(n) + 0.5) * 2.0 * np.pi / n
    hole = np.column_stack((a * np.cos(theta), b * np.sin(theta)))
    # Outward normal of the material points into the hole.
    hole_normal = -np.column_stack((np.cos(theta) / a, np.sin(theta) / b))
    hole_normal /= np.linalg.norm(hole_normal, axis=1, keepdims=True)
    ds_dtheta = np.sqrt((a * np.sin(theta))**2 + (b * np.cos(theta))**2)
    hole_weight = ds_dtheta * (2.0 * np.pi / n)

    coordinate = (np.arange(n) + 0.5) / n
    y = -ylim + 2.0 * ylim * coordinate
    left = np.column_stack((-xlim * np.ones(n), y))
    right = np.column_stack((xlim * np.ones(n), y))
    points = [hole, left, right]
    normals = [hole_normal, np.tile((-1.0, 0.0), (n, 1)), np.tile((1.0, 0.0), (n, 1))]
    weights = [hole_weight, np.full(n, 2.0 * ylim / n), np.full(n, 2.0 * ylim / n)]
    masks = [np.ones((n, 2)), np.ones((n, 2)), np.ones((n, 2))]

    if bc_mode == "symmetric_uniaxial":
        x = -xlim + 2.0 * xlim * coordinate
        bottom = np.column_stack((x, -ylim * np.ones(n)))
        top = np.column_stack((x, ylim * np.ones(n)))
        points.extend((bottom, top))
        normals.extend((np.tile((0.0, -1.0), (n, 1)), np.tile((0.0, 1.0), (n, 1))))
        weights.extend((np.full(n, 2.0 * xlim / n), np.full(n, 2.0 * xlim / n)))
        # uy is prescribed on top/bottom, so only the x traction is natural.
        masks.extend((np.tile((1.0, 0.0), (n, 1)), np.tile((1.0, 0.0), (n, 1))))

    return np.vstack(points), np.vstack(normals), np.concatenate(weights), np.vstack(masks)


def hole_coordinates(geometry: Geometry, count: int) -> tuple[np.ndarray, np.ndarray]:
    uniform = np.arange(count) * 2.0 * np.pi / count
    offsets = np.geomspace(1.0e-6, 0.12, 180)
    theta = np.unique(np.r_[uniform, 0.0, np.pi, offsets, 2*np.pi-offsets,
                             np.pi-offsets, np.pi+offsets])
    points = np.column_stack((geometry.hole_a*np.cos(theta), geometry.hole_b*np.sin(theta)))
    return theta, points


@dataclass(frozen=True)
class LinearTriangleMesh:
    """Body-fitted first-order triangular mesh and precomputed FE geometry."""

    nodes: np.ndarray
    elements: np.ndarray
    element_areas: np.ndarray
    shape_gradients: np.ndarray

    @property
    def area(self) -> float:
        return float(self.element_areas.sum())


def triangle_geometry(
    nodes: np.ndarray,
    elements: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orient P1 triangles counter-clockwise and compute areas and grad(N)."""
    nodes = np.asarray(nodes, dtype=np.float64)
    elements = np.asarray(elements, dtype=np.int64).copy()
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError("nodes must have shape (n_node, 2)")
    if elements.ndim != 2 or elements.shape[1] != 3:
        raise ValueError("elements must have shape (n_element, 3)")

    coordinates = nodes[elements]
    x1, y1 = coordinates[:, 0, 0], coordinates[:, 0, 1]
    x2, y2 = coordinates[:, 1, 0], coordinates[:, 1, 1]
    x3, y3 = coordinates[:, 2, 0], coordinates[:, 2, 1]
    determinant = (x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)

    clockwise = determinant < 0.0
    if np.any(clockwise):
        temporary = elements[clockwise, 1].copy()
        elements[clockwise, 1] = elements[clockwise, 2]
        elements[clockwise, 2] = temporary
        coordinates = nodes[elements]
        x1, y1 = coordinates[:, 0, 0], coordinates[:, 0, 1]
        x2, y2 = coordinates[:, 1, 0], coordinates[:, 1, 1]
        x3, y3 = coordinates[:, 2, 0], coordinates[:, 2, 1]
        determinant = (x2-x1)*(y3-y1) - (x3-x1)*(y2-y1)

    tolerance = np.finfo(np.float64).eps * max(1.0, np.ptp(nodes[:, 0]), np.ptp(nodes[:, 1]))**2
    if np.any(determinant <= tolerance):
        raise ValueError("mesh contains a degenerate triangle")

    gradients = np.empty((len(elements), 3, 2), dtype=np.float64)
    gradients[:, 0, 0] = (y2-y3) / determinant
    gradients[:, 0, 1] = (x3-x2) / determinant
    gradients[:, 1, 0] = (y3-y1) / determinant
    gradients[:, 1, 1] = (x1-x3) / determinant
    gradients[:, 2, 0] = (y1-y2) / determinant
    gradients[:, 2, 1] = (x2-x1) / determinant
    return elements, 0.5*determinant, gradients


def load_linear_triangle_mesh(path: Path | str) -> LinearTriangleMesh:
    """Read a Gmsh mesh using meshio and retain its linear triangles."""
    try:
        import meshio
    except ImportError as error:
        raise RuntimeError("FE-gradient mode requires meshio: pip install meshio") from error

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    source = meshio.read(path)
    triangles = [cell.data for cell in source.cells if cell.type == "triangle"]
    if not triangles:
        raise ValueError(f"{path} contains no three-node triangle cells")
    nodes = np.asarray(source.points[:, :2], dtype=np.float64)
    elements = np.vstack(triangles).astype(np.int64, copy=False)

    # Remove nodes that belong only to line/vertex cells and compact numbering.
    used = np.unique(elements)
    inverse = np.full(len(nodes), -1, dtype=np.int64)
    inverse[used] = np.arange(len(used))
    nodes = nodes[used]
    elements = inverse[elements]
    elements, areas, gradients = triangle_geometry(nodes, elements)
    return LinearTriangleMesh(nodes, elements, areas, gradients)


def recover_nodal_values(
    mesh: LinearTriangleMesh,
    element_values: np.ndarray,
) -> np.ndarray:
    """Area-weighted recovery of element values at mesh nodes."""
    values = np.asarray(element_values, dtype=np.float64)
    scalar = values.ndim == 1
    if scalar:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != len(mesh.elements):
        raise ValueError("element_values must start with n_element")

    accumulated = np.zeros((len(mesh.nodes), values.shape[1]), dtype=np.float64)
    weights = np.zeros(len(mesh.nodes), dtype=np.float64)
    weighted = values * mesh.element_areas[:, None]
    for local_node in range(3):
        np.add.at(accumulated, mesh.elements[:, local_node], weighted)
        np.add.at(weights, mesh.elements[:, local_node], mesh.element_areas)
    if np.any(weights <= 0.0):
        raise ValueError("mesh contains an unused node")
    recovered = accumulated / weights[:, None]
    return recovered[:, 0] if scalar else recovered


def interpolate_nodal_values(
    mesh: LinearTriangleMesh,
    nodal_values: np.ndarray,
    query_points: np.ndarray,
) -> np.ndarray:
    """Interpolate recovered nodal fields without triangulating across the hole."""
    import matplotlib.tri as mtri
    from scipy.spatial import cKDTree

    values = np.asarray(nodal_values, dtype=np.float64)
    points = np.asarray(query_points, dtype=np.float64)
    scalar = values.ndim == 1
    if scalar:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != len(mesh.nodes):
        raise ValueError("nodal_values must start with n_node")
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("query_points must have shape (n_query, 2)")

    triangulation = mtri.Triangulation(
        mesh.nodes[:, 0], mesh.nodes[:, 1], triangles=mesh.elements
    )
    output = np.empty((len(points), values.shape[1]), dtype=np.float64)
    missing = np.zeros(len(points), dtype=bool)
    for component in range(values.shape[1]):
        interpolator = mtri.LinearTriInterpolator(triangulation, values[:, component])
        result = interpolator(points[:, 0], points[:, 1])
        output[:, component] = np.asarray(result.filled(np.nan), dtype=np.float64)
        missing |= ~np.isfinite(output[:, component])

    # Exact CAD-boundary coordinates can lie a few ulps outside the polygonal
    # boundary.  Use the nearest mesh node only for those exceptional queries.
    if np.any(missing):
        tree = cKDTree(mesh.nodes)
        distance, index = tree.query(points[missing], k=1)
        scale = max(np.ptp(mesh.nodes[:, 0]), np.ptp(mesh.nodes[:, 1]))
        replacement = np.full((len(index), values.shape[1]), np.nan)
        close = distance <= 2.5e-2*scale
        replacement[close] = values[index[close]]
        output[missing] = replacement
    return output[:, 0] if scalar else output

