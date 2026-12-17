"""Multi-basis KAN library for physics-informed solid mechanics."""

from .basis_functions import BASIS_NAMES
from .factory import NETWORK_NAMES, build_network, parameter_count
from .layers import BasisKAN, BasisKANLinear, MLP

__all__ = [
    "BASIS_NAMES", "NETWORK_NAMES", "BasisKAN", "BasisKANLinear", "MLP",
    "build_network", "parameter_count",
]

