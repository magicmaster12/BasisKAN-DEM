"""Pure Legendre KAN: trainable basis coefficients only."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def legendre_basis(z: torch.Tensor, degree: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if degree >= 1:
        values.append(z)
    for n in range(2, degree + 1):
        values.append(((2 * n - 1) * z * values[-1] -
                       (n - 1) * values[-2]) / n)
    return torch.stack(values, dim=-1)


class LegendreLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis_count: int,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if basis_count < 1:
            raise ValueError("basis_count must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_count = int(basis_count)
        self.coefficients = nn.Parameter(torch.empty(
            self.in_features, self.out_features, self.basis_count, dtype=dtype))
        nn.init.normal_(self.coefficients, mean=0.0,
                        std=1.0 / (self.in_features * self.basis_count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x.reshape(-1, self.in_features))
        basis = legendre_basis(z, self.basis_count - 1)
        return torch.einsum("bik,iok->bo", basis, self.coefficients)


class LegendreKAN(nn.Module):
    def __init__(self, layers: Sequence[int], basis_count: int = 6,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(value) for value in layers)
        self.basis_count = int(basis_count)
        self.network_name = "legendre"
        self.layers = nn.ModuleList(
            LegendreLayer(a, b, basis_count, dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["LegendreKAN", "LegendreLayer"]
