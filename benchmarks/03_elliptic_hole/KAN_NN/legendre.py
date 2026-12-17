"""Standalone Legendre-polynomial KAN.

The implementation follows the same edge-wise coefficient layout as the
Chebyshev network used in this project. ``degree=p`` gives exactly ``p+1``
basis functions on every edge.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LegendreKANLayer(nn.Module):
    """One KAN layer expanded in Legendre polynomials P_0,...,P_p."""

    def __init__(self, input_dim: int, output_dim: int, degree: int):
        super().__init__()
        if int(degree) < 0:
            raise ValueError("degree must be nonnegative")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.degree = int(degree)

        self.coefficients = nn.Parameter(
            torch.empty(self.input_dim, self.output_dim, self.degree + 1)
        )
        nn.init.normal_(
            self.coefficients,
            mean=0.0,
            std=1.0 / (self.input_dim * (self.degree + 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.input_dim)
        x = torch.tanh(x)

        # P_0(x)=1 and P_1(x)=x.
        values = [torch.ones_like(x)]
        if self.degree >= 1:
            values.append(x)

        # P_n(x)=((2n-1)xP_(n-1)(x)-(n-1)P_(n-2)(x))/n.
        for n in range(2, self.degree + 1):
            values.append(
                (
                    (2.0 * n - 1.0) * x * values[-1]
                    - (n - 1.0) * values[-2]
                )
                / n
            )

        legendre_values = torch.stack(values, dim=-1)
        output = torch.einsum(
            "bid,iod->bo",
            legendre_values,
            self.coefficients,
        )
        return output.reshape(-1, self.output_dim)


class LegendreKAN(nn.Module):
    def __init__(self, layers, degree: int):
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must contain input and output sizes")

        self.layers_config = tuple(int(value) for value in layers)
        self.degree = int(degree)
        self.layers = nn.ModuleList(
            LegendreKANLayer(
                self.layers_config[index],
                self.layers_config[index + 1],
                self.degree,
            )
            for index in range(len(self.layers_config) - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.layers_config[0])
        for layer in self.layers:
            x = layer(x)
        return x


class LegendrePINN(nn.Module):
    """Solver-facing wrapper compatible with HardConstrainedDisplacement."""

    def __init__(self, layers=None, degree: int = 4, network=None):
        super().__init__()
        if layers is None:
            layers = network
        if layers is None:
            raise ValueError("layers (or network) must be provided")

        self.model = LegendreKAN(layers, degree)
        self.layers_config = tuple(int(value) for value in layers)
        self.degree = int(degree)
        self.basis_count = self.degree + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


__all__ = ["LegendreKANLayer", "LegendreKAN", "LegendrePINN"]
