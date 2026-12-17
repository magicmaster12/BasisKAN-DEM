"""Fully connected tanh MLP baseline for the ellipse-plate DEM solver."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPPINN(nn.Module):
    """A conventional MLP that honors the supplied layer configuration.

    ``degree`` is accepted only for interface compatibility with polynomial
    KAN wrappers; it has no mathematical role in an MLP.
    """

    def __init__(self, layers, degree=None):
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must contain input and output sizes")

        self.layers_config = tuple(int(value) for value in layers)
        self.layers = nn.ModuleList(
            nn.Linear(
                self.layers_config[index],
                self.layers_config[index + 1],
            )
            for index in range(len(self.layers_config) - 1)
        )

        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, self.layers_config[0])
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


__all__ = ["MLPPINN"]
