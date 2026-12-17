"""Pure Gaussian RBF-KAN with fixed centres/width and trainable edge weights."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class GaussianRBFLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis_count: int,
                 width_factor: float = 1.5,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if basis_count < 2:
            raise ValueError("basis_count K must be at least 2")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_count = int(basis_count)
        self.width_factor = float(width_factor)
        self.coefficients = nn.Parameter(torch.empty(
            self.in_features, self.out_features, self.basis_count, dtype=dtype))
        nn.init.normal_(self.coefficients, mean=0.0,
                        std=1.0 / max(self.in_features * self.basis_count, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x.reshape(-1, self.in_features))
        centres = torch.linspace(-1.0, 1.0, self.basis_count,
                                 dtype=z.dtype, device=z.device)
        spacing = 2.0 / (self.basis_count - 1)
        sigma = max(self.width_factor * spacing, 1.0e-12)
        basis = torch.exp(-0.5 * ((z.unsqueeze(-1) - centres) / sigma) ** 2)
        return torch.einsum("bik,iok->bo", basis, self.coefficients)


class GaussianRBFKAN(nn.Module):
    def __init__(self, layers: Sequence[int], basis_count: int = 6,
                 width_factor: float = 1.5,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(v) for v in layers)
        self.basis_count = int(basis_count)
        self.width_factor = float(width_factor)
        self.degree = None
        self.network_name = "gaussian_rbf"
        self.layers = nn.ModuleList(
            GaussianRBFLayer(a, b, self.basis_count, self.width_factor, dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["GaussianRBFKAN", "GaussianRBFLayer"]
