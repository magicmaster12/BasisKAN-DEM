"""Pure open-uniform B-spline KAN with fixed knots."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def open_uniform_knots(basis_count: int, degree: int,
                       dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if basis_count <= degree:
        raise ValueError("basis_count must exceed degree")
    interior_count = basis_count - degree - 1
    if interior_count:
        interior = torch.linspace(-1.0, 1.0, interior_count + 2,
                                  dtype=dtype, device=device)[1:-1]
    else:
        interior = torch.empty(0, dtype=dtype, device=device)
    return torch.cat((torch.full((degree + 1,), -1.0, dtype=dtype, device=device),
                      interior,
                      torch.full((degree + 1,), 1.0, dtype=dtype, device=device)))


def bspline_basis(z: torch.Tensor, basis_count: int, degree: int) -> torch.Tensor:
    knots = open_uniform_knots(basis_count, degree, z.dtype, z.device)
    zz = z.unsqueeze(-1)
    basis = ((zz >= knots[:-1]) & (zz < knots[1:])).to(z.dtype)
    for order in range(1, degree + 1):
        width = knots.numel() - order - 1
        next_basis = torch.zeros(*z.shape, width, dtype=z.dtype, device=z.device)
        for i in range(width):
            left_den = knots[i + order] - knots[i]
            right_den = knots[i + order + 1] - knots[i + 1]
            left = torch.zeros_like(z)
            right = torch.zeros_like(z)
            if float(abs(left_den)) > 0.0:
                left = (z - knots[i]) / left_den * basis[..., i]
            if float(abs(right_den)) > 0.0:
                right = (knots[i + order + 1] - z) / right_den * basis[..., i + 1]
            next_basis[..., i] = left + right
        basis = next_basis
    return basis[..., :basis_count]


class BSplineLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis_count: int,
                 degree: int = 3, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if basis_count <= degree:
            raise ValueError("basis_count must exceed degree")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_count = int(basis_count)
        self.degree = int(degree)
        self.coefficients = nn.Parameter(torch.empty(
            self.in_features, self.out_features, self.basis_count, dtype=dtype))
        nn.init.normal_(self.coefficients, mean=0.0,
                        std=1.0 / (self.in_features * self.basis_count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x.reshape(-1, self.in_features))
        basis = bspline_basis(z, self.basis_count, self.degree)
        return torch.einsum("bik,iok->bo", basis, self.coefficients)


class BSplineKAN(nn.Module):
    def __init__(self, layers: Sequence[int], basis_count: int = 6,
                 degree: int = 3,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(value) for value in layers)
        self.basis_count = int(basis_count)
        self.degree = int(degree)
        self.network_name = "bspline"
        self.layers = nn.ModuleList(
            BSplineLayer(a, b, basis_count, degree, dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["BSplineKAN", "BSplineLayer", "bspline_basis"]
