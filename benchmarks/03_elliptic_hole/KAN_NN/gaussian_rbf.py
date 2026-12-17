"""Standalone Gaussian-RBF KAN for the ellipse-plate DEM solver.

Every KAN edge is expanded in ``basis_count`` fixed Gaussian radial basis
functions.  The centres are uniformly distributed on ``[-1, 1]`` and the
width is ``width_factor`` times the centre spacing.  Only the edge-combination
coefficients are trainable, matching the original implementation previously
located in ``basis_functions.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GaussianRBFKANLayer(nn.Module):
    """One edge-wise Gaussian-RBF KAN layer."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        basis_count: int = 5,
        width_factor: float = 1.5,
    ):
        super().__init__()
        if int(basis_count) < 2:
            raise ValueError("basis_count must be at least 2")
        if float(width_factor) <= 0.0:
            raise ValueError("width_factor must be positive")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.basis_count = int(basis_count)
        self.width_factor = float(width_factor)

        centres = torch.linspace(-1.0, 1.0, self.basis_count)
        self.register_buffer("centres", centres)

        spacing = 2.0 / max(self.basis_count - 1, 1)
        sigma = max(self.width_factor * spacing, 1.0e-8)
        self.register_buffer("sigma", torch.tensor(sigma))

        self.coefficients = nn.Parameter(
            torch.empty(
                self.input_dim,
                self.output_dim,
                self.basis_count,
            )
        )
        nn.init.normal_(
            self.coefficients,
            mean=0.0,
            std=1.0 / (self.input_dim * self.basis_count),
        )

    def basis_values(self, x: torch.Tensor) -> torch.Tensor:
        q = (
            x.unsqueeze(-1)
            - self.centres.to(dtype=x.dtype)
        ) / self.sigma.to(dtype=x.dtype)
        return torch.exp(-0.5 * q.square())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.input_dim)

        # The physical coordinates and every hidden-layer input are mapped to
        # the interval occupied by the fixed RBF centres.
        x = torch.tanh(x)
        rbf_values = self.basis_values(x)

        output = torch.einsum(
            "bik,iok->bo",
            rbf_values,
            self.coefficients,
        )
        return output.reshape(-1, self.output_dim)


class GaussianRBFKAN(nn.Module):
    def __init__(
        self,
        layers,
        basis_count: int = 5,
        width_factor: float = 1.5,
    ):
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must contain input and output sizes")

        self.layers_config = tuple(int(value) for value in layers)
        self.basis_count = int(basis_count)
        self.width_factor = float(width_factor)
        self.layers = nn.ModuleList(
            GaussianRBFKANLayer(
                self.layers_config[index],
                self.layers_config[index + 1],
                basis_count=self.basis_count,
                width_factor=self.width_factor,
            )
            for index in range(len(self.layers_config) - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.layers_config[0])
        for layer in self.layers:
            x = layer(x)
        return x


class GaussianRBFPINN(nn.Module):
    """Solver-facing wrapper compatible with HardConstrainedDisplacement."""

    def __init__(
        self,
        layers=None,
        basis_count: int = 5,
        width_factor: float = 1.5,
        network=None,
    ):
        super().__init__()
        if layers is None:
            layers = network
        if layers is None:
            raise ValueError("layers (or network) must be provided")

        self.model = GaussianRBFKAN(
            layers=layers,
            basis_count=basis_count,
            width_factor=width_factor,
        )
        self.layers_config = tuple(int(value) for value in layers)
        self.basis_count = int(basis_count)
        self.width_factor = float(width_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


__all__ = [
    "GaussianRBFKANLayer",
    "GaussianRBFKAN",
    "GaussianRBFPINN",
]
