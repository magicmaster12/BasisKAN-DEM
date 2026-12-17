"""Geometry helpers for a square matrix containing three elliptic inclusions."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Ellipse:
    """A rotated elliptic inclusion in global coordinates."""

    cx: float
    cy: float
    a: float
    b: float
    angle_deg: float


DEFAULT_ELLIPSES = (
    Ellipse(cx=0.32, cy=0.72, a=0.135, b=0.060, angle_deg=55.0),
    Ellipse(cx=0.70, cy=0.70, a=0.105, b=0.090, angle_deg=90.0),
    Ellipse(cx=0.50, cy=0.32, a=0.160, b=0.065, angle_deg=-20.0),
)


def rotation_matrix(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])


def ellipse_level(points: np.ndarray, ellipse: Ellipse,
                  scale: float = 1.0) -> np.ndarray:
    """Return the normalized quadratic level; values below one are inside."""
    angle = np.deg2rad(ellipse.angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    dx = points[..., 0] - ellipse.cx
    dy = points[..., 1] - ellipse.cy
    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy
    return ((local_x / (scale * ellipse.a)) ** 2
            + (local_y / (scale * ellipse.b)) ** 2)


def inclusion_mask(points: np.ndarray,
                   ellipses: Iterable[Ellipse]) -> np.ndarray:
    """Boolean mask of points lying in at least one inclusion."""
    inside = np.zeros(points.shape[:-1], dtype=bool)
    for ellipse in ellipses:
        inside |= ellipse_level(points, ellipse) <= 1.0 + 1.0e-12
    return inside


def material_mask(points: np.ndarray,
                  ellipses: Iterable[Ellipse] | None = None) -> np.ndarray:
    """All points inside the square are material in the composite problem."""
    del ellipses
    return np.ones(points.shape[:-1], dtype=bool)


def ellipse_points(ellipse: Ellipse, count: int,
                   scale: float = 1.0) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    local = np.column_stack((scale * ellipse.a * np.cos(theta),
                             scale * ellipse.b * np.sin(theta)))
    return local @ rotation_matrix(ellipse.angle_deg).T + np.array(
        [ellipse.cx, ellipse.cy])


def profile_points(ellipse: Ellipse, count: int = 1001,
                   span: float = 1.8) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Points along the major axis and normalized interface locations."""
    if count < 3:
        raise ValueError("profile count must be at least three")
    if span <= 1.0:
        raise ValueError("profile span must exceed one to cross both interfaces")
    axis = rotation_matrix(ellipse.angle_deg)[:, 0]
    coordinate = np.linspace(-span * ellipse.a, span * ellipse.a, count)
    points = np.array([ellipse.cx, ellipse.cy]) + coordinate[:, None] * axis
    distance = (coordinate - coordinate[0]) / (coordinate[-1] - coordinate[0])
    interfaces = (0.5 - 0.5 / span, 0.5 + 0.5 / span)
    return points, distance, interfaces


def interface_band_mask(points: np.ndarray, ellipses: Iterable[Ellipse],
                        relative_width: float = 0.15) -> np.ndarray:
    """Mask a dimensionless narrow band on both sides of every interface."""
    if relative_width <= 0.0:
        raise ValueError("relative interface-band width must be positive")
    selected = np.zeros(points.shape[:-1], dtype=bool)
    for ellipse in ellipses:
        radial = np.sqrt(np.maximum(ellipse_level(points, ellipse), 0.0))
        selected |= np.abs(radial - 1.0) <= relative_width
    return selected


def unique_rows(points: np.ndarray, decimals: int = 12) -> np.ndarray:
    rounded = np.round(points, decimals=decimals)
    _, indices = np.unique(rounded, axis=0, return_index=True)
    return points[np.sort(indices)]


def exact_inclusion_area(ellipses: Iterable[Ellipse]) -> float:
    return sum(math.pi * ellipse.a * ellipse.b for ellipse in ellipses)


def inclusion_fraction(plate_width: float, plate_height: float,
                       ellipses: Iterable[Ellipse]) -> float:
    return exact_inclusion_area(ellipses) / (plate_width * plate_height)


def load_geometry(path: str | Path | list | None) -> list[Ellipse]:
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
    warnings: list[str] = []
    for index, ellipse in enumerate(ellipses, start=1):
        if ellipse.a <= 0.0 or ellipse.b <= 0.0:
            raise ValueError(f"inclusion {index}: semi-axes must be positive")
        boundary = ellipse_points(ellipse, 720)
        if (boundary[:, 0].min() < 0.0 or boundary[:, 0].max() > plate_width
                or boundary[:, 1].min() < 0.0
                or boundary[:, 1].max() > plate_height):
            raise ValueError(f"inclusion {index}: ellipse leaves the plate")
    for first in range(len(ellipses)):
        for second in range(first + 1, len(ellipses)):
            a, b = ellipses[first], ellipses[second]
            gap = float(np.hypot(a.cx - b.cx, a.cy - b.cy))
            if (ellipse_level(np.array([b.cx, b.cy]), a) < 1.0
                    or ellipse_level(np.array([a.cx, a.cy]), b) < 1.0):
                raise ValueError(
                    f"inclusions {first + 1} and {second + 1} overlap")
            if gap < max(a.a, a.b) + max(b.a, b.b):
                warnings.append(
                    f"inclusions {first + 1} and {second + 1}: bounding "
                    "circles intersect; verify the actual ellipses")
    return warnings


def as_dicts(ellipses: Iterable[Ellipse]) -> list[dict[str, float]]:
    return [asdict(ellipse) for ellipse in ellipses]


__all__ = [
    "DEFAULT_ELLIPSES", "Ellipse", "as_dicts", "ellipse_level",
    "ellipse_points", "exact_inclusion_area", "inclusion_fraction",
    "inclusion_mask", "interface_band_mask", "load_geometry",
    "material_mask", "profile_points", "rotation_matrix", "unique_rows",
    "validate_geometry",
]
