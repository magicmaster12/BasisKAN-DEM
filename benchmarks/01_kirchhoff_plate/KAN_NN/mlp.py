"""Tanh MLP baseline used in the five-network plate comparison."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def mlp_parameter_count(layers: Sequence[int]) -> int:
    sizes = [int(v) for v in layers]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def matched_mlp_width(depth: int, target_parameters: int,
                      input_dim: int = 2, output_dim: int = 2) -> int:
    best = None
    for width in range(2, 4097):
        count = mlp_parameter_count(
            [input_dim] + [width] * depth + [output_dim])
        if count <= target_parameters:
            best = width
        elif best is not None:
            break
    if best is None:
        raise ValueError("no MLP width fits the requested parameter budget")
    return best


class MLP(nn.Module):
    def __init__(self, layers: Sequence[int],
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(v) for v in layers)
        self.basis_count = 0
        self.degree = None
        self.network_name = "mlp"
        modules: list[nn.Module] = []
        for index, (a, b) in enumerate(zip(self.layers_config[:-1],
                                           self.layers_config[1:])):
            linear = nn.Linear(a, b, dtype=dtype)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.append(linear)
            if index < len(self.layers_config) - 2:
                modules.append(nn.Tanh())
        self.model = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.reshape(-1, self.layers_config[0]))


__all__ = ["MLP", "matched_mlp_width", "mlp_parameter_count"]
