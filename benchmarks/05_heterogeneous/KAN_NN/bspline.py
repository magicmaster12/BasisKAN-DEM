"""Pure open-uniform B-spline KAN, evaluated by Cox--de Boor recursion."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def open_uniform_knots(count: int, degree: int, z: torch.Tensor) -> torch.Tensor:
    if count <= degree:
        raise ValueError("basis_count K must exceed the B-spline degree")
    internal_count = count - degree - 1
    internal = (torch.linspace(-1.0, 1.0, internal_count + 2,
                               dtype=z.dtype, device=z.device)[1:-1]
                if internal_count > 0 else z.new_empty(0))
    return torch.cat((-z.new_ones(degree + 1), internal,
                      z.new_ones(degree + 1)))


def bspline_basis(z: torch.Tensor, count: int, degree: int) -> torch.Tensor:
    knots = open_uniform_knots(count, degree, z)
    value = z.unsqueeze(-1)
    basis = ((value >= knots[:-1]) & (value < knots[1:])).to(z.dtype)
    at_right = torch.isclose(value, z.new_tensor(1.0))
    last = torch.zeros_like(basis)
    last[..., -1] = 1.0
    basis = torch.where(at_right, last, basis)
    for order in range(1, degree + 1):
        n_new = basis.shape[-1] - 1
        dl = knots[order:order + n_new] - knots[:n_new]
        dr = knots[order + 1:order + 1 + n_new] - knots[1:1 + n_new]
        safe_dl = torch.where(dl.abs() > 0, dl, torch.ones_like(dl))
        safe_dr = torch.where(dr.abs() > 0, dr, torch.ones_like(dr))
        left = torch.where(dl.abs() > 0,
                           (value - knots[:n_new]) / safe_dl,
                           torch.zeros_like(value))
        right = torch.where(dr.abs() > 0,
                            (knots[order + 1:order + 1 + n_new] - value) / safe_dr,
                            torch.zeros_like(value))
        basis = left * basis[..., :n_new] + right * basis[..., 1:n_new + 1]
    if basis.shape[-1] != count:
        raise RuntimeError("B-spline basis-size mismatch")
    return basis.contiguous()


class BSplineLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis_count: int,
                 degree: int = 3, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if basis_count <= degree:
            raise ValueError("basis_count K must exceed the B-spline degree")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis_count = int(basis_count)
        self.degree = int(degree)
        self.coefficients = nn.Parameter(torch.empty(
            self.in_features, self.out_features, self.basis_count, dtype=dtype))
        nn.init.normal_(self.coefficients, mean=0.0,
                        std=1.0 / max(self.in_features * self.basis_count, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x.reshape(-1, self.in_features))
        basis = bspline_basis(z, self.basis_count, self.degree)
        return torch.einsum("bik,iok->bo", basis, self.coefficients)


class BSplineKAN(nn.Module):
    def __init__(self, layers: Sequence[int], basis_count: int = 6,
                 degree: int = 3, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(v) for v in layers)
        self.basis_count = int(basis_count)
        self.degree = int(degree)
        self.network_name = "bspline"
        self.layers = nn.ModuleList(
            BSplineLayer(a, b, self.basis_count, self.degree, dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


__all__ = ["BSplineKAN", "BSplineLayer", "bspline_basis"]
