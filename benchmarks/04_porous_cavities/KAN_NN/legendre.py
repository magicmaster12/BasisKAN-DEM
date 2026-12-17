"""Pure Legendre KAN: P_k(tanh(x)) edge expansions, no bias/base branch."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class LegendreLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis_count: int,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if basis_count < 2:
            raise ValueError("basis_count K must be at least 2")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_count = int(basis_count)
        self.coefficients = nn.Parameter(torch.empty(
            self.in_features, self.out_features, self.basis_count, dtype=dtype))
        nn.init.normal_(self.coefficients, mean=0.0,
                        std=1.0 / max(self.in_features * self.basis_count, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x.reshape(-1, self.in_features))
        values = [torch.ones_like(z), z]
        for n in range(1, self.basis_count - 1):
            values.append(((2.0 * n + 1.0) * z * values[-1]
                           - n * values[-2]) / (n + 1.0))
        basis = torch.stack(values[:self.basis_count], dim=-1)
        return torch.einsum("bik,iok->bo", basis, self.coefficients)


class LegendreKAN(nn.Module):
    def __init__(self, layers: Sequence[int], basis_count: int = 6,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(v) for v in layers)
        self.basis_count = int(basis_count)
        self.degree = self.basis_count - 1
        self.network_name = "legendre"
        self.layers = nn.ModuleList(
            LegendreLayer(a, b, self.basis_count, dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["LegendreKAN", "LegendreLayer"]
