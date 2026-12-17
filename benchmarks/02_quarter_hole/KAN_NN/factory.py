"""One entry point for the five parameter-matched trial spaces."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .bspline import BSplineKAN
from .chebyshev import ChebyshevKAN
from .gaussian_rbf import GaussianRBFKAN
from .legendre import LegendreKAN
from .mlp import TanhMLP

NETWORK_NAMES = ("mlp", "chebyshev", "legendre", "gaussian_rbf", "bspline")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def mlp_parameter_count(layers: Sequence[int]) -> int:
    return sum((a + 1) * b for a, b in zip(layers[:-1], layers[1:]))


def matched_mlp_layers(target: int, depth: int = 3) -> list[int]:
    """Find a balanced MLP layout nearest to a requested parameter budget."""
    if depth != 3:
        width = max(2, round((target / max(depth - 1, 1)) ** 0.5))
        candidates = [[2] + [max(2, width + delta)] * depth + [2]
                      for delta in range(-8, 9)]
        return min(candidates, key=lambda item: abs(mlp_parameter_count(item) - target))
    best: tuple[tuple[int, int, int], list[int]] | None = None
    for a in range(16, 129):
        for b in range(16, 129):
            for c in range(16, 129):
                spread = max(a, b, c) - min(a, b, c)
                if spread > 12:
                    continue
                layers = [2, a, b, c, 2]
                score = (abs(mlp_parameter_count(layers) - target), spread,
                         abs(a - b) + abs(b - c))
                if best is None or score < best[0]:
                    best = (score, layers)
    if best is None:
        raise RuntimeError("could not construct a parameter-matched MLP")
    return best[1]


def build_network(name: str, kan_layers: Sequence[int], basis_count: int = 6,
                  bspline_degree: int = 3, rbf_width: float = 1.5,
                  dtype: torch.dtype | None = None) -> nn.Module:
    key = str(name).lower()
    if key not in NETWORK_NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {NETWORK_NAMES}")
    if key == "mlp":
        edge_count = sum(a * b for a, b in zip(kan_layers[:-1], kan_layers[1:]))
        target = edge_count * basis_count
        return TanhMLP(matched_mlp_layers(target, len(kan_layers) - 2), dtype)
    if key == "chebyshev":
        return ChebyshevKAN(kan_layers, basis_count, dtype)
    if key == "legendre":
        return LegendreKAN(kan_layers, basis_count, dtype)
    if key == "gaussian_rbf":
        return GaussianRBFKAN(kan_layers, basis_count, rbf_width, dtype)
    return BSplineKAN(kan_layers, basis_count, bspline_degree, dtype)


__all__ = ["NETWORK_NAMES", "build_network", "matched_mlp_layers",
           "parameter_count"]
