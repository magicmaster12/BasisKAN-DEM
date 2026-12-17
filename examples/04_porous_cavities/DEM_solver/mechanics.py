"""Plane-stress deep-energy mechanics with exact displacement constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .geometry import Ellipse, material_mask

DTYPE = torch.float64
FIELD_NAMES = ("u1", "u2", "e11", "e22", "e12", "s11", "s22", "s12")


@dataclass(frozen=True)
class Material:
    young: float
    poisson: float

    def stress(self, e11: torch.Tensor, e22: torch.Tensor,
               e12: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        factor = self.young / (1.0 - self.poisson**2)
        s11 = factor * (e11 + self.poisson * e22)
        s22 = factor * (self.poisson * e11 + e22)
        s12 = self.young / (1.0 + self.poisson) * e12
        return s11, s22, s12


def grad(value: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        value, xy, grad_outputs=torch.ones_like(value), create_graph=True,
        retain_graph=True)[0]


class HardConstraintDisplacement(nn.Module):
    """Wrap a two-output network and impose the vertical Dirichlet BC exactly.

    u2(x,0)=0 and u2(x,h)=eps*h hold for every network parameter.  Subtracting
    N1(-1,-1) removes the horizontal rigid translation without changing strain.
    """

    def __init__(self, network: nn.Module, width: float, height: float,
                 macro_strain: float) -> None:
        super().__init__()
        self.network = network
        self.width = float(width)
        self.height = float(height)
        self.macro_strain = float(macro_strain)

    def normalized_coordinates(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.cat((2.0 * xy[:, 0:1] / self.width - 1.0,
                          2.0 * xy[:, 1:2] / self.height - 1.0), dim=1)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        raw = self.network(self.normalized_coordinates(xy))
        anchor = torch.tensor([[-1.0, -1.0]], dtype=xy.dtype, device=xy.device)
        raw_anchor = self.network(anchor)
        scale = self.macro_strain * self.height
        eta = xy[:, 1:2] / self.height
        u1 = scale * (raw[:, 0:1] - raw_anchor[:, 0:1])
        u2 = self.macro_strain * xy[:, 1:2] + (
            scale * eta * (1.0 - eta) * raw[:, 1:2])
        return torch.cat((u1, u2), dim=1)


def constitutive_fields(model: HardConstraintDisplacement, xy: torch.Tensor,
                        material: Material) -> dict[str, torch.Tensor]:
    u = model(xy)
    gu1 = grad(u[:, 0:1], xy)
    gu2 = grad(u[:, 1:2], xy)
    e11 = gu1[:, 0:1]
    e22 = gu2[:, 1:2]
    e12 = 0.5 * (gu1[:, 1:2] + gu2[:, 0:1])
    s11, s22, s12 = material.stress(e11, e22, e12)
    energy = 0.5 * (s11 * e11 + s22 * e22 + 2.0 * s12 * e12)
    return {
        "u1": u[:, 0:1], "u2": u[:, 1:2],
        "e11": e11, "e22": e22, "e12": e12,
        "s11": s11, "s22": s22, "s12": s12, "energy": energy,
    }


def normalized_energy(model: HardConstraintDisplacement, xy: torch.Tensor,
                      weights: torch.Tensor, material: Material, area: float,
                      macro_strain: float) -> torch.Tensor:
    fields = constitutive_fields(model, xy, material)
    scale = material.young * macro_strain**2 * area
    return torch.sum(weights * fields["energy"]) / scale


def evaluate_points(model: HardConstraintDisplacement, points: np.ndarray,
                    material: Material, device: torch.device,
                    chunk: int = 4096) -> dict[str, np.ndarray]:
    stores = {name: [] for name in FIELD_NAMES}
    for start in range(0, len(points), chunk):
        xy = torch.as_tensor(points[start:start + chunk], dtype=DTYPE,
                             device=device).requires_grad_(True)
        fields = constitutive_fields(model, xy, material)
        for name in FIELD_NAMES:
            stores[name].append(fields[name].detach().cpu().numpy().ravel())
    return {name: np.concatenate(values) for name, values in stores.items()}


def evaluate_grid(model: HardConstraintDisplacement, width: float, height: float,
                  ellipses: list[Ellipse], material: Material,
                  device: torch.device, grid_size: int = 301) -> dict[str, np.ndarray]:
    x = np.linspace(0.0, width, grid_size)
    y = np.linspace(0.0, height, grid_size)
    xx, yy = np.meshgrid(x, y)
    flat = np.column_stack((xx.ravel(), yy.ravel()))
    mask = material_mask(flat, ellipses).reshape(xx.shape)
    values = evaluate_points(model, np.column_stack((xx[mask], yy[mask])),
                             material, device)
    output: dict[str, np.ndarray] = {"x": xx, "y": yy, "mask": mask}
    for name in FIELD_NAMES:
        array = np.full(xx.shape, np.nan)
        array[mask] = values[name]
        output[name] = array
    return output


def relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    valid = np.isfinite(prediction) & np.isfinite(truth)
    if not np.any(valid):
        return float("nan")
    denominator = max(float(np.linalg.norm(truth[valid])), 1.0e-30)
    return float(np.linalg.norm(prediction[valid] - truth[valid]) / denominator)


def reference_field_on_grid(reference: np.lib.npyio.NpzFile, name: str,
                            x: np.ndarray, y: np.ndarray) -> np.ndarray:
    truth = np.asarray(reference[name])
    ref_x = np.asarray(reference["x"])
    ref_y = np.asarray(reference["y"])
    if truth.shape == x.shape and np.allclose(ref_x, x) and np.allclose(ref_y, y):
        return truth
    from scipy.interpolate import RegularGridInterpolator
    interpolator = RegularGridInterpolator(
        (ref_y[:, 0], ref_x[0, :]), truth, bounds_error=False,
        fill_value=np.nan)
    points = np.column_stack((y.ravel(), x.ravel()))
    return interpolator(points).reshape(x.shape)


def compare_reference(fields: dict[str, np.ndarray],
                      reference: np.lib.npyio.NpzFile) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in FIELD_NAMES:
        truth = reference_field_on_grid(reference, name, fields["x"], fields["y"])
        result[f"relative_l2_{name}"] = relative_l2(fields[name], truth)
    return result


def history_errors(model: HardConstraintDisplacement,
                   reference: np.lib.npyio.NpzFile, material: Material,
                   device: torch.device, stride: int = 4) -> dict[str, float]:
    """Eight L2 errors on a fixed subsampled FEM grid for training histories."""
    stride = max(int(stride), 1)
    x = np.asarray(reference["x"])[::stride, ::stride]
    y = np.asarray(reference["y"])[::stride, ::stride]
    mask = np.asarray(reference["mask"])[::stride, ::stride].astype(bool)
    points = np.column_stack((x[mask], y[mask]))
    prediction = evaluate_points(model, points, material, device)
    result: dict[str, float] = {}
    for name in FIELD_NAMES:
        truth = np.asarray(reference[name])[::stride, ::stride][mask]
        result[f"relative_l2_{name}"] = relative_l2(prediction[name], truth)
    return result


def hard_bc_diagnostics(model: HardConstraintDisplacement,
                        device: torch.device, points: int = 1001) -> dict[str, float]:
    x = torch.linspace(0.0, model.width, points, dtype=DTYPE, device=device)
    bottom = torch.column_stack((x, torch.zeros_like(x)))
    top = torch.column_stack((x, torch.full_like(x, model.height)))
    with torch.no_grad():
        ub = model(bottom)[:, 1]
        ut = model(top)[:, 1]
    target = model.macro_strain * model.height
    return {
        "max_bottom_u2_violation": float(ub.abs().max().cpu()),
        "max_top_u2_violation": float((ut - target).abs().max().cpu()),
    }


__all__ = [
    "DTYPE", "FIELD_NAMES", "HardConstraintDisplacement", "Material",
    "compare_reference", "constitutive_fields", "evaluate_grid",
    "evaluate_points", "hard_bc_diagnostics", "history_errors",
    "normalized_energy", "reference_field_on_grid", "relative_l2",
]
