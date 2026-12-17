"""Five trial spaces used in the quarter-hole benchmark."""

from .factory import NETWORK_NAMES, build_network, matched_mlp_layers, parameter_count

__all__ = ["NETWORK_NAMES", "build_network", "matched_mlp_layers",
           "parameter_count"]
