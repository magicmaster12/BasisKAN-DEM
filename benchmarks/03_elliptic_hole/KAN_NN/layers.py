"""Unified matched-capacity KAN layers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .basis_functions import basis_values, rms_scale


class BasisKANLinear(nn.Module):
    """One KAN layer with a base SiLU branch and K learned basis weights/edge."""

    def __init__(
        self, in_features: int, out_features: int, basis: str,
        basis_count: int, **basis_options: Any,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.basis = basis
        self.basis_count = int(basis_count)
        self.basis_options = dict(basis_options)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.basis_weight = nn.Parameter(
            torch.empty(out_features, in_features, basis_count)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer(
            "basis_scale", rms_scale(basis, basis_count, **basis_options),
            persistent=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5.0))
        std = 0.35 / math.sqrt(max(self.in_features * self.basis_count, 1))
        nn.init.normal_(self.basis_weight, mean=0.0, std=std)
        bound = 1.0 / math.sqrt(max(self.in_features, 1))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.in_features)
        z = torch.tanh(x)
        values = basis_values(z, self.basis, self.basis_count, **self.basis_options)
        values = values / self.basis_scale.to(dtype=x.dtype, device=x.device)
        base = F.linear(F.silu(x), self.base_weight)
        nonlinear = torch.einsum("bik,oik->bo", values, self.basis_weight)
        return base + nonlinear + self.bias


class BasisKAN(nn.Module):
    def __init__(
        self, layers: Sequence[int], basis: str, basis_count: int,
        **basis_options: Any,
    ) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must include input and output dimensions")
        self.layers_spec = list(map(int, layers))
        self.basis = basis
        self.basis_count = int(basis_count)
        self.layers = nn.ModuleList([
            BasisKANLinear(a, b, basis, basis_count, **basis_options)
            for a, b in zip(self.layers_spec[:-1], self.layers_spec[1:])
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(nn.Module):
    def __init__(self, layers: Sequence[int]) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        for index, (a, b) in enumerate(zip(layers[:-1], layers[1:])):
            modules.append(nn.Linear(a, b))
            if index < len(layers) - 2:
                modules.append(nn.Tanh())
        self.model = nn.Sequential(*modules)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

