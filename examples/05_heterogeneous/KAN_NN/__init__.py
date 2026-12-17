"""Five clean trial spaces used by the heterogeneous deep-energy benchmark."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .bspline import BSplineKAN
from .chebyshev import ChebyshevKAN
from .gaussian_rbf import GaussianRBFKAN
from .legendre import LegendreKAN
from .mlp import MLP, matched_mlp_width

MODEL_NAMES = ("chebyshev", "legendre", "gaussian_rbf", "bspline", "mlp")
ALIASES = {"cheby": "chebyshev", "rbf": "gaussian_rbf", "spline": "bspline"}


def normalize_name(name: str) -> str:
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return key


def build_network(name: str, layers: Sequence[int], basis_count: int = 6,
                  bspline_degree: int = 3, rbf_width: float = 1.5,
                  dtype: torch.dtype | None = None) -> nn.Module:
    key = normalize_name(name)
    if key == "chebyshev":
        return ChebyshevKAN(layers, basis_count, dtype)
    if key == "legendre":
        return LegendreKAN(layers, basis_count, dtype)
    if key == "gaussian_rbf":
        return GaussianRBFKAN(layers, basis_count, rbf_width, dtype)
    if key == "bspline":
        return BSplineKAN(layers, basis_count, bspline_degree, dtype)
    return MLP(layers, dtype)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "MODEL_NAMES", "BSplineKAN", "ChebyshevKAN", "GaussianRBFKAN",
    "LegendreKAN", "MLP", "build_network", "matched_mlp_width",
    "normalize_name", "parameter_count",
]
