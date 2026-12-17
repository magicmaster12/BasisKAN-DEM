"""Conventional tanh MLP baseline."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class TanhMLP(nn.Module):
    def __init__(self, layers: Sequence[int],
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layers_config = tuple(int(value) for value in layers)
        self.network_name = "mlp"
        self.layers = nn.ModuleList(
            nn.Linear(a, b, bias=True, dtype=dtype)
            for a, b in zip(self.layers_config[:-1], self.layers_config[1:]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


__all__ = ["TanhMLP"]
