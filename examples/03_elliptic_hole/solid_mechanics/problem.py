"""Plane-stress elasticity and hard-constrained displacement ansatz."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Geometry:
    half_width: float = 1.0
    half_height: float = 1.0
    hole_a: float = 0.5
    aspect: float = 1.0

    @property
    def hole_b(self) -> float:
        return self.hole_a * self.aspect

    @property
    def area(self) -> float:
        import math
        return 4.0 * self.half_width * self.half_height - math.pi * self.hole_a * self.hole_b


@dataclass(frozen=True)
class Material:
    young_pa: float = 1.0e6
    poisson: float = 0.3
    length_scale_m: float = 1.0
    displacement_scale_m: float = 1.0e-3

    @property
    def stress_scale_pa(self) -> float:
        return self.young_pa * self.displacement_scale_m / self.length_scale_m


class FeatureMap(nn.Module):
    def __init__(self, geometry: Geometry, mode: str = "hole_aware") -> None:
        super().__init__()
        self.geometry = geometry
        self.mode = mode
        if mode not in ("cartesian", "hole_aware", "symmetric_hole"):
            raise ValueError(f"Unknown feature mode {mode}")

    @property
    def output_dim(self) -> int:
        return {"cartesian": 2, "hole_aware": 5, "symmetric_hole": 4}[self.mode]

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x, y = xy[:, 0:1], xy[:, 1:2]
        if self.mode == "cartesian":
            return xy
        ex = x / self.geometry.hole_a
        ey = y / self.geometry.hole_b
        rho = torch.sqrt(ex.square() + ey.square() + 1.0e-12)
        if self.mode == "hole_aware":
            return torch.cat((x, y, rho - 1.0, ex / rho, ey / rho), dim=1)
        # All features are even under x and y reflection. Combined with the
        # hard factors below, this exactly enforces the known solution parity.
        return torch.cat((x.square(), y.square(), rho - 1.0, rho.reciprocal()), dim=1)


class HardConstrainedDisplacement(nn.Module):
    """Dimensionless displacement satisfying the selected essential BCs.

    ``clamped_top_bottom`` reproduces the original experiment:
    ux=0 and uy=+/-1 on y=+/-1.

    ``symmetric_uniaxial`` is the standard centered-hole tensile problem:
    uy=+/-1 on y=+/-1, while horizontal motion is free. Reflection symmetries
    remove rigid modes and are enforced by even network features.
    """

    def __init__(
        self, network: nn.Module, geometry: Geometry,
        bc_mode: str = "clamped_top_bottom", feature_mode: str = "auto",
    ) -> None:
        super().__init__()
        if bc_mode not in ("clamped_top_bottom", "symmetric_uniaxial"):
            raise ValueError(f"Unknown boundary mode {bc_mode}")
        if feature_mode == "auto":
            feature_mode = (
                "symmetric_hole" if bc_mode == "symmetric_uniaxial"
                else "hole_aware"
            )
        if bc_mode == "symmetric_uniaxial" and feature_mode != "symmetric_hole":
            raise ValueError("symmetric_uniaxial requires symmetric_hole features")
        self.network = network
        self.geometry = geometry
        self.bc_mode = bc_mode
        self.features = FeatureMap(geometry, feature_mode)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[:, 0:1] / self.geometry.half_width
        y = xy[:, 1:2] / self.geometry.half_height
        raw = self.network(self.features(xy))
        taper_y = 1.0 - y.square()
        if self.bc_mode == "clamped_top_bottom":
            ux = taper_y * raw[:, 0:1]
            uy = y + taper_y * raw[:, 1:2]
        else:
            ux = x * raw[:, 0:1]
            uy = y + y * taper_y * raw[:, 1:2]
        return torch.cat((ux, uy), dim=1)


def displacement_gradient(
    model: nn.Module, xy: torch.Tensor, create_graph: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    displacement = model(xy)
    grad_ux = torch.autograd.grad(
        displacement[:, 0].sum(), xy, create_graph=create_graph, retain_graph=True
    )[0]
    grad_uy = torch.autograd.grad(
        displacement[:, 1].sum(), xy, create_graph=create_graph, retain_graph=True
    )[0]
    gradient = torch.stack((grad_ux, grad_uy), dim=1)
    return displacement, gradient


def finite_element_gradient(
    element_displacement: torch.Tensor,
    shape_gradients: torch.Tensor,
) -> torch.Tensor:
    """Return the P1 finite-element displacement gradient in each triangle.

    Parameters
    ----------
    element_displacement:
        Dimensionless nodal displacement with shape ``(n_element, 3, 2)``.
    shape_gradients:
        Physical derivatives of the three linear shape functions with shape
        ``(n_element, 3, 2)``.  The final index contains derivatives with
        respect to ``x`` and ``y``.

    Returns
    -------
    torch.Tensor
        ``gradient[e, i, j] = d u_i / d x_j`` with shape
        ``(n_element, 2, 2)``.

    The operation remains differentiable with respect to the neural-network
    parameters through ``element_displacement``.  No spatial automatic
    differentiation is used.
    """
    if element_displacement.ndim != 3 or element_displacement.shape[1:] != (3, 2):
        raise ValueError("element_displacement must have shape (n_element, 3, 2)")
    if shape_gradients.shape != element_displacement.shape:
        raise ValueError("shape_gradients must have shape (n_element, 3, 2)")
    return torch.einsum("eai,eaj->eij", element_displacement, shape_gradients)


def strain_from_gradient(gradient: torch.Tensor) -> tuple[torch.Tensor, ...]:
    exx = gradient[:, 0, 0]
    eyy = gradient[:, 1, 1]
    gamma_xy = gradient[:, 0, 1] + gradient[:, 1, 0]
    return exx, eyy, gamma_xy


def normalized_stress(
    gradient: torch.Tensor, poisson: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exx, eyy, gamma_xy = strain_from_gradient(gradient)
    denominator = 1.0 - poisson * poisson
    sxx = (exx + poisson * eyy) / denominator
    syy = (eyy + poisson * exx) / denominator
    sxy = 0.5 * (1.0 - poisson) * gamma_xy / denominator
    return sxx, syy, sxy


def normalized_energy_density(gradient: torch.Tensor, poisson: float) -> torch.Tensor:
    exx, eyy, gamma_xy = strain_from_gradient(gradient)
    return (
        exx.square() + eyy.square() + 2.0 * poisson * exx * eyy
        + 0.5 * (1.0 - poisson) * gamma_xy.square()
    ) / (2.0 * (1.0 - poisson * poisson))


def equilibrium_residual(
    xy: torch.Tensor, gradient: torch.Tensor, poisson: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    sxx, syy, sxy = normalized_stress(gradient, poisson)
    grad_sxx = torch.autograd.grad(sxx.sum(), xy, create_graph=True, retain_graph=True)[0]
    grad_syy = torch.autograd.grad(syy.sum(), xy, create_graph=True, retain_graph=True)[0]
    grad_sxy = torch.autograd.grad(sxy.sum(), xy, create_graph=True, retain_graph=True)[0]
    return grad_sxx[:, 0] + grad_sxy[:, 1], grad_sxy[:, 0] + grad_syy[:, 1]


def von_mises(sxx: torch.Tensor, syy: torch.Tensor, sxy: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(
        sxx.square() - sxx * syy + syy.square() + 3.0 * sxy.square(), min=0.0
    ))

