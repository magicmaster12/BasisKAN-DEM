"""Solid-mechanics helpers for AD- and FE-gradient BasisKAN--DEM."""

from .problem import (
    FeatureMap,
    Geometry,
    HardConstrainedDisplacement,
    Material,
    displacement_gradient,
    equilibrium_residual,
    finite_element_gradient,
    normalized_energy_density,
    normalized_stress,
    strain_from_gradient,
    von_mises,
)
from .quadrature import (
    LinearTriangleMesh,
    hole_coordinates,
    interpolate_nodal_values,
    load_linear_triangle_mesh,
    recover_nodal_values,
    sample_domain,
    sample_natural_boundary,
    triangle_geometry,
)

__all__ = [
    "FeatureMap",
    "Geometry",
    "HardConstrainedDisplacement",
    "LinearTriangleMesh",
    "Material",
    "displacement_gradient",
    "equilibrium_residual",
    "finite_element_gradient",
    "hole_coordinates",
    "interpolate_nodal_values",
    "load_linear_triangle_mesh",
    "normalized_energy_density",
    "normalized_stress",
    "recover_nodal_values",
    "sample_domain",
    "sample_natural_boundary",
    "strain_from_gradient",
    "triangle_geometry",
    "von_mises",
]
