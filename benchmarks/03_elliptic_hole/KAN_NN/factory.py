"""Network factory used by solid-mechanics problem scripts."""

from __future__ import annotations

from typing import Any, Sequence

from torch import nn

from .basis_functions import BASIS_NAMES
from .layers import BasisKAN, MLP


NETWORK_NAMES = BASIS_NAMES + ("mlp",)


def build_network(
    name: str, layers: Sequence[int], basis_count: int = 6, **options: Any
) -> nn.Module:
    key = name.lower()
    if key == "mlp":
        return MLP(layers)
    if key not in BASIS_NAMES:
        raise ValueError(f"Unknown network {name}; choices are {NETWORK_NAMES}")
    return BasisKAN(layers, key, basis_count, **options)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

