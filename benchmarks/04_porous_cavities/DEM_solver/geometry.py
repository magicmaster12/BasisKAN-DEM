"""Geometry of the porous square with three elliptic cavities.

The benchmark follows Sec. 4.1 of Nguyen, Jebahi and Chinesta (CMAME 452,
118768, 2026): a unit square in plane stress containing three rotated
elliptic cavities, loaded by a macroscopic vertical strain.  Everything that
only describes *where the material is* lives here: the level-set style cavity
description, the material mask, cavity sampling and normals, and the exact
cavity area used to check the quadrature.

The cavity dimensions are not tabulated in the source paper; the defaults
below reproduce its Fig. 18 by displayed proportions.  Substitute the author or
FEM geometry through ``reference/geometry_porous_3ellipses.json`` (or
``--geometry-json``) without touching any other file.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Ellipse:
    """An elliptic cavity in global coordinates; ``angle_deg`` rotates it."""

    cx: float
    cy: float
    a: float
    b: float
    angle_deg: float


#: Published default geometry (three cavities, porosity about 8.8 %).
DEFAULT_ELLIPSES = (
    Ellipse(cx=0.32, cy=0.72, a=0.135, b=0.060, angle_deg=55.0),
    Ellipse(cx=0.70, cy=0.70, a=0.105, b=0.090, angle_deg=90.0),
    Ellipse(cx=0.50, cy=0.32, a=0.160, b=0.065, angle_deg=-20.0),
)


def ellipse_level(points: np.ndarray, ellipse: Ellipse, scale: float = 1.0) -> np.ndarray:
    """Signed ellipse level: ``< 1`` inside the cavity, ``= 1`` on its rim."""
    angle = np.deg2rad(ellipse.angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    dx = points[..., 0] - ellipse.cx
    dy = points[..., 1] - ellipse.cy
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy
    return (local_x / (scale * ellipse.a)) ** 2 + (local_y / (scale * ellipse.b)) ** 2


def material_mask(points: np.ndarray, ellipses: Iterable[Ellipse]) -> np.ndarray:
    """``True`` where the point lies in the solid (outside every cavity)."""
    keep = np.ones(points.shape[:-1], dtype=bool)
    for ellipse in ellipses:
        keep &= ellipse_level(points, ellipse) >= 1.0 - 1.0e-10
    return keep


def ellipse_points(ellipse: Ellipse, count: int, scale: float = 1.0) -> np.ndarray:
    """Points on a concently scaled copy of the cavity boundary."""
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    local = np.column_stack(
        (scale * ellipse.a * np.cos(theta), scale * ellipse.b * np.sin(theta))
    )
    return local @ rotation_matrix(ellipse.angle_deg).T + np.array(
        [ellipse.cx, ellipse.cy]
    )


def cavity_points(ellipse: Ellipse, theta: np.ndarray) -> np.ndarray:
    """Boundary points for a given array of cavity angles."""
    local = np.column_stack((ellipse.a * np.cos(theta), ellipse.b * np.sin(theta)))
    return local @ rotation_matrix(ellipse.angle_deg).T + np.array(
        [ellipse.cx, ellipse.cy]
    )


def cavity_normal(theta: np.ndarray, ellipse: Ellipse) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal pointing out of the material and into the cavity."""
    local_n = np.column_stack((np.cos(theta) / ellipse.a, np.sin(theta) / ellipse.b))
    local_n /= np.linalg.norm(local_n, axis=1, keepdims=True)
    outward_from_hole = local_n @ rotation_matrix(ellipse.angle_deg).T
    normal_from_material = -outward_from_hole
    return normal_from_material[:, 0], normal_from_material[:, 1]


def rotation_matrix(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])


def unique_rows(points: np.ndarray, decimals: int = 12) -> np.ndarray:
    """Drop duplicated coordinates, keeping the first occurrence."""
    rounded = np.round(points, decimals=decimals)
    _, indices = np.unique(rounded, axis=0, return_index=True)
    return points[np.sort(indices)]


def exact_cavity_area(ellipses: Iterable[Ellipse]) -> float:
    return sum(math.pi * ellipse.a * ellipse.b for ellipse in ellipses)


def material_area(plate_width: float, plate_height: float,
                  ellipses: Iterable[Ellipse]) -> float:
    return plate_width * plate_height - exact_cavity_area(ellipses)


def porosity(plate_width: float, plate_height: float,
             ellipses: Iterable[Ellipse]) -> float:
    return exact_cavity_area(ellipses) / (plate_width * plate_height)


def load_geometry(path: str | Path | list | None) -> list[Ellipse]:
    """Read ``{"ellipses": [...]}``, a bare list, or a list of dicts.

    An empty path gives the published defaults, so the driver can pass either a
    JSON file name or the already-serialized ``config.json`` content.
    """
    if path is None or path == "":
        return list(DEFAULT_ELLIPSES)
    if isinstance(path, (list, tuple)):
        return [Ellipse(**value) if isinstance(value, dict) else value
                for value in path]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    values = data["ellipses"] if isinstance(data, dict) else data
    return [Ellipse(**value) for value in values]


def validate_geometry(ellipses: list[Ellipse], plate_width: float,
                      plate_height: float) -> list[str]:
    """Reject degenerate or out-of-plate cavities; warn on possible overlaps.

    Returns the list of warnings.  Two rotated ellipses whose *bounding
    circles* intersect may still be disjoint, so that case is reported rather
    than refused; a centre that falls inside another cavity is unambiguous and
    raises.
    """
    warnings: list[str] = []
    for index, ellipse in enumerate(ellipses, start=1):
        if ellipse.a <= 0.0 or ellipse.b <= 0.0:
            raise ValueError(f"cavity {index}: semi-axes must be positive")
        reach = max(ellipse.a, ellipse.b)
        if not (reach <= ellipse.cx <= plate_width - reach
                and reach <= ellipse.cy <= plate_height - reach):
            raise ValueError(
                f"cavity {index}: the bounding circle of a rotated ellipse must "
                "stay inside the plate"
            )
    for first in range(len(ellipses)):
        for second in range(first + 1, len(ellipses)):
            a, b = ellipses[first], ellipses[second]
            gap = float(np.hypot(a.cx - b.cx, a.cy - b.cy))
            if ellipse_level(np.array([b.cx, b.cy]), a) < 1.0 or \
               ellipse_level(np.array([a.cx, a.cy]), b) < 1.0:
                raise ValueError(
                    f"cavities {first + 1} and {second + 1} overlap: one centre "
                    "lies inside the other ellipse"
                )
            if gap < max(a.a, a.b) + max(b.a, b.b):
                warnings.append(
                    f"cavities {first + 1} and {second + 1}: bounding circles "
                    f"intersect (centre distance {gap:.4f}); check that the "
                    "ellipses themselves stay disjoint"
                )
    return warnings


def as_dicts(ellipses: Iterable[Ellipse]) -> list[dict[str, float]]:
    return [asdict(ellipse) for ellipse in ellipses]


__all__ = [
    "DEFAULT_ELLIPSES", "Ellipse", "as_dicts", "cavity_normal", "cavity_points",
    "exact_cavity_area", "ellipse_level", "ellipse_points", "load_geometry",
    "material_area", "material_mask", "porosity", "rotation_matrix",
    "unique_rows", "validate_geometry",
]
