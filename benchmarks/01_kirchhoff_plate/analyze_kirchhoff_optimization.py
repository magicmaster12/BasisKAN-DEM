#!/usr/bin/env python3
"""Optimization-mechanism diagnostics for the Kirchhoff-plate KAN runs.

This script does not retrain the networks and does not modify the ordinary
postprocessing outputs.  It loads the checkpoints immediately after Adam and
after L-BFGS, then computes the exact bending-energy Hessian with respect to
the coefficients of the final KAN layer while all preceding layers are held
fixed.

For a final-layer coefficient vector c, the plate deflection is linear in c.
Consequently, the bending energy is quadratic in c and its Hessian is

    H_E = J_kappa.T @ W_D @ J_kappa,

where J_kappa contains the sensitivities of (w_xx, w_yy, w_xy) to c.  This is
the curvature-energy geometry actually seen by a second-order optimizer; it
is more relevant than an unweighted Gram matrix of basis values.

Expected result layout (the same layout used by the paper postprocessor):

    ROOT/chebyshev_gauss_triangle/chebyshev/
    ROOT/legendre_gauss_triangle/legendre/
    ROOT/gaussian_rbf_gauss_triangle/gaussian_rbf/
    ROOT/bspline_gauss_triangle/bspline/
    ROOT/mlp_gauss_triangle/mlp/

Each KAN directory must contain model_after_adam.pt, model_final.pt and
history.csv.  common_samples.npz is read from the parent output directory of
each model directory.

The solver file and its KAN_NN directory must be available in the working
directory.  No optimizer state is required for the diagnostics implemented
here.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from torch.func import jacfwd, vmap
except ImportError as exc:  # pragma: no cover - depends on installed PyTorch
    raise RuntimeError(
        "This analysis requires torch.func.jacfwd and torch.func.vmap "
        "(PyTorch 2.0 or newer)."
    ) from exc


KAN_MODELS = ("chebyshev", "legendre", "gaussian_rbf", "bspline")
ALL_MODELS = ("mlp",) + KAN_MODELS

DISPLAY_NAMES = {
    "mlp": "MLP",
    "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF-KAN",
    "bspline": "B-spline KAN",
}

SHORT_NAMES = {
    "mlp": "MLP",
    "chebyshev": "Cheb.",
    "legendre": "Leg.",
    "gaussian_rbf": "RBF",
    "bspline": "B-spline",
}

COLORS = {
    "mlp": "#4C78A8",
    "chebyshev": "#F58518",
    "legendre": "#54A24B",
    "gaussian_rbf": "#E45756",
    "bspline": "#B279A2",
}

MARKERS = {
    "mlp": "v",
    "chebyshev": "o",
    "legendre": "s",
    "gaussian_rbf": "^",
    "bspline": "D",
}


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


def save_figure(fig: plt.Figure, output: Path, stem: str, dpi: int) -> None:
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.png", dpi=dpi)
    plt.close(fig)


def case_directories(root: Path) -> dict[str, Path]:
    return {
        "mlp": root / "mlp_gauss_triangle" / "mlp",
        "chebyshev": (
            root / "chebyshev_gauss_triangle" / "chebyshev"
        ),
        "legendre": root / "legendre_gauss_triangle" / "legendre",
        "gaussian_rbf": (
            root / "gaussian_rbf_gauss_triangle" / "gaussian_rbf"
        ),
        "bspline": root / "bspline_gauss_triangle" / "bspline",
    }


def import_solver(path: Path) -> ModuleType:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"solver script not found: {path}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(
        "kirchhoff_solver_for_mechanism", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import solver from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def torch_load(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Older PyTorch without the weights_only keyword.
        return torch.load(path, map_location=device)


def load_config(case_dir: Path, checkpoint: dict) -> dict:
    config = checkpoint.get("config")
    if config is not None:
        return dict(config)
    path = case_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"missing configuration: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def rebuild_model(
    solver: ModuleType,
    model_name: str,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch_load(checkpoint_path, device)
    config = load_config(checkpoint_path.parent, checkpoint)
    dtype = torch.float64 if config.get("dtype", "float64") == "float64" \
        else torch.float32
    args = SimpleNamespace(**config)
    # build_model only uses architecture and physical-parameter entries from
    # args; the saved output path and optimizer settings are harmless.
    model, _, _ = solver.build_model(model_name, args, dtype)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config


def chebyshev_basis(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z)
    for _ in range(2, count):
        values.append(2.0 * z * values[-1] - values[-2])
    return torch.stack(values[:count], dim=-1)


def legendre_basis(z: torch.Tensor, count: int) -> torch.Tensor:
    values = [torch.ones_like(z)]
    if count > 1:
        values.append(z)
    for degree in range(1, count - 1):
        next_value = (
            (2.0 * degree + 1.0) * z * values[-1]
            - degree * values[-2]
        ) / (degree + 1.0)
        values.append(next_value)
    return torch.stack(values[:count], dim=-1)


def gaussian_rbf_basis(
    z: torch.Tensor,
    count: int,
    width_factor: float,
) -> torch.Tensor:
    centres = torch.linspace(-1.0, 1.0, count, dtype=z.dtype, device=z.device)
    spacing = 2.0 / max(count - 1, 1)
    sigma = max(float(width_factor) * spacing, 1.0e-12)
    return torch.exp(-0.5 * ((z.unsqueeze(-1) - centres) / sigma).square())


def open_uniform_knots(
    count: int,
    degree: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    interior_count = count - degree - 1
    left = torch.full((degree + 1,), -1.0, dtype=dtype, device=device)
    right = torch.full((degree + 1,), 1.0, dtype=dtype, device=device)
    if interior_count > 0:
        interior = torch.linspace(
            -1.0, 1.0, interior_count + 2, dtype=dtype, device=device
        )[1:-1]
        return torch.cat((left, interior, right))
    return torch.cat((left, right))


def bspline_basis(z: torch.Tensor, count: int, degree: int) -> torch.Tensor:
    """Open-uniform B-spline basis matching the KAN layer implementation."""
    knots = open_uniform_knots(count, degree, z.dtype, z.device)
    z_expanded = z.unsqueeze(-1)
    basis = (
        (z_expanded >= knots[:-1]) & (z_expanded < knots[1:])
    ).to(z.dtype)
    for order in range(1, degree + 1):
        new_count = len(knots) - order - 1
        updated = []
        for index in range(new_count):
            left_denominator = knots[index + order] - knots[index]
            right_denominator = (
                knots[index + order + 1] - knots[index + 1]
            )
            left_active = (left_denominator.abs() > 0.0).to(z.dtype)
            right_active = (right_denominator.abs() > 0.0).to(z.dtype)
            safe_left = torch.where(
                left_denominator.abs() > 0.0,
                left_denominator,
                torch.ones_like(left_denominator),
            )
            safe_right = torch.where(
                right_denominator.abs() > 0.0,
                right_denominator,
                torch.ones_like(right_denominator),
            )
            left_term = left_active * (
                (z - knots[index]) / safe_left
            ) * basis[..., index]
            right_term = right_active * (
                (knots[index + order + 1] - z) / safe_right
            ) * basis[..., index + 1]
            updated.append(left_term + right_term)
        basis = torch.stack(updated, dim=-1)
    return basis[..., :count]


def basis_for_final_layer(
    model_name: str,
    layer: torch.nn.Module,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Return [batch, in_features, basis_count] final-layer basis values."""
    z = torch.tanh(hidden)
    count = int(layer.basis_count)
    if model_name == "chebyshev":
        return chebyshev_basis(z, count)
    if model_name == "legendre":
        return legendre_basis(z, count)
    if model_name == "gaussian_rbf":
        return gaussian_rbf_basis(z, count, float(layer.width_factor))
    if model_name == "bspline":
        return bspline_basis(z, count, int(layer.degree))
    raise ValueError(f"unsupported KAN model: {model_name}")


def final_layer_tangent_function(
    model: torch.nn.Module,
    model_name: str,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], int, int]:
    """Construct q(x)=dw(x)/dc for all final-layer KAN coefficients."""
    if not hasattr(model.network, "layers"):
        raise TypeError(f"{model_name} network has no KAN layer list")
    layers = model.network.layers
    if len(layers) < 1:
        raise ValueError("KAN network contains no layers")
    final_layer = layers[-1]
    if not hasattr(final_layer, "coefficients"):
        raise TypeError("final KAN layer has no coefficient tensor")
    coefficient_shape = tuple(int(v) for v in final_layer.coefficients.shape)
    if len(coefficient_shape) != 3 or coefficient_shape[1] != 1:
        raise ValueError(
            "This script currently expects a scalar-output final KAN layer; "
            f"received coefficient shape {coefficient_shape}"
        )
    input_count, _, basis_count = coefficient_shape

    def tangent_at_point(xy: torch.Tensor) -> torch.Tensor:
        # xy has shape [2] and contains physical coordinates.
        point = xy.reshape(1, 2)
        unit = point / float(model.side_length)
        xi = unit[:, 0:1]
        eta = unit[:, 1:2]
        boundary_factor = (
            16.0 * xi * (1.0 - xi) * eta * (1.0 - eta)
        )
        hidden = 2.0 * unit - 1.0
        # Use a purely functional layer evaluation.  In particular, this
        # avoids in-place Cox--de Boor work arrays in some B-spline layer
        # implementations, which are incompatible with nested vmap/jacfwd.
        for layer in layers[:-1]:
            layer_basis = basis_for_final_layer(
                model_name, layer, hidden
            )
            hidden = torch.einsum(
                "bik,iok->bo", layer_basis, layer.coefficients
            )
        basis = basis_for_final_layer(
            model_name, final_layer, hidden
        )
        # Coefficient order matches coefficients.reshape(-1) because the
        # scalar output dimension has length one: [input, output=1, basis].
        return (boundary_factor.unsqueeze(-1) * basis).reshape(-1)

    return tangent_at_point, input_count, basis_count


def curvature_tangents(
    tangent_at_point: Callable[[torch.Tensor], torch.Tensor],
    points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate d(w_xx,w_yy,w_xy)/dc at a batch of physical points."""
    second_derivative = jacfwd(jacfwd(tangent_at_point))
    # Shape: [n_points, n_parameters, 2, 2].
    hessian = vmap(second_derivative)(points)
    return (
        hessian[:, :, 0, 0],
        hessian[:, :, 1, 1],
        0.5 * (hessian[:, :, 0, 1] + hessian[:, :, 1, 0]),
    )


def select_quadrature(
    points: np.ndarray,
    weights: np.ndarray,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or max_points >= len(points):
        return points, weights
    # Deterministic coverage of the full ordered quadrature set.  The selected
    # weights are rescaled to preserve total area.  Use --max-points 0 for the
    # exact full-quadrature Hessian used in the paper.
    indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    selected_points = points[indices]
    selected_weights = weights[indices]
    selected_weights = selected_weights * (
        float(np.sum(weights)) / float(np.sum(selected_weights))
    )
    return selected_points, selected_weights


def bending_energy_hessian(
    model: torch.nn.Module,
    model_name: str,
    points: np.ndarray,
    weights: np.ndarray,
    nu: float,
    rigidity: float,
    device: torch.device,
    dtype: torch.dtype,
    chunk: int,
) -> tuple[np.ndarray, int, int]:
    tangent, input_count, basis_count = final_layer_tangent_function(
        model, model_name
    )
    parameter_count = input_count * basis_count
    energy_hessian = torch.zeros(
        (parameter_count, parameter_count), dtype=dtype, device=device
    )
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        xy = torch.as_tensor(
            points[start:stop], dtype=dtype, device=device
        )
        block_weights = torch.as_tensor(
            weights[start:stop], dtype=dtype, device=device
        )
        k_xx, k_yy, k_xy = curvature_tangents(tangent, xy)
        sqrt_weight = torch.sqrt(block_weights).unsqueeze(1)
        a_xx = sqrt_weight * k_xx
        a_yy = sqrt_weight * k_yy
        a_xy = sqrt_weight * k_xy
        block_hessian = (
            a_xx.T @ a_xx
            + a_yy.T @ a_yy
            + float(nu) * (a_xx.T @ a_yy + a_yy.T @ a_xx)
            + 2.0 * (1.0 - float(nu)) * (a_xy.T @ a_xy)
        )
        energy_hessian += float(rigidity) * block_hessian
        print(
            f"    Hessian quadrature {stop:6d}/{len(points):6d}",
            flush=True,
        )
        del xy, block_weights, k_xx, k_yy, k_xy
        del a_xx, a_yy, a_xy, block_hessian
    energy_hessian = 0.5 * (energy_hessian + energy_hessian.T)
    return energy_hessian.detach().cpu().numpy(), input_count, basis_count


def positive_spectrum(
    matrix: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, float, float]:
    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    eigenvalues = np.maximum(eigenvalues, 0.0)
    maximum = float(eigenvalues.max(initial=0.0))
    if maximum <= 0.0:
        return np.empty(0), float("inf"), 0.0
    active = eigenvalues[eigenvalues > tolerance * maximum]
    active = np.sort(active)[::-1]
    condition = float(active[0] / active[-1]) if len(active) else float("inf")
    probabilities = active / active.sum()
    effective_rank = float(np.exp(-np.sum(
        probabilities * np.log(np.maximum(probabilities, 1.0e-300))
    )))
    return active, condition, effective_rank


def normalized_energy_correlation(
    matrix: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    diagonal = np.maximum(np.diag(matrix), 0.0)
    maximum_diagonal = float(diagonal.max(initial=0.0))
    scale_threshold = tolerance * maximum_diagonal
    active = diagonal > scale_threshold
    denominator = np.sqrt(np.outer(diagonal, diagonal))
    correlation = np.zeros_like(matrix)
    np.divide(
        matrix,
        denominator,
        out=correlation,
        where=denominator > scale_threshold,
    )
    correlation = np.clip(correlation, -1.0, 1.0)
    active_matrix = correlation[np.ix_(active, active)]
    if active_matrix.shape[0] <= 1:
        return correlation, 0.0
    off_diagonal = active_matrix - np.eye(active_matrix.shape[0])
    off_diagonal_rms = float(np.sqrt(
        np.sum(off_diagonal ** 2)
        / (active_matrix.shape[0] * (active_matrix.shape[0] - 1))
    ))
    return correlation, off_diagonal_rms


def average_edge_basis_correlation(
    hessian: np.ndarray,
    input_count: int,
    basis_count: int,
    tolerance: float,
) -> np.ndarray:
    blocks = []
    for edge in range(input_count):
        start = edge * basis_count
        stop = start + basis_count
        block = hessian[start:stop, start:stop]
        correlation, _ = normalized_energy_correlation(block, tolerance)
        blocks.append(correlation)
    return np.mean(np.stack(blocks, axis=0), axis=0)


def read_history(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def finite_value(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0.0 else None


def phase_reductions(
    rows: list[dict[str, str]],
    key: str,
) -> tuple[float, float]:
    usable = [(row, finite_value(row, key)) for row in rows]
    usable = [(row, value) for row, value in usable if value is not None]
    if not usable:
        return float("nan"), float("nan")
    first_value = usable[0][1]
    adam_values = [
        value for row, value in usable if row.get("phase") == "Adam"
    ]
    final_values = [
        value for row, value in usable if row.get("phase") == "Final"
    ]
    if not adam_values:
        return float("nan"), float("nan")
    after_adam = adam_values[-1]
    final_value = final_values[-1] if final_values else usable[-1][1]
    adam_reduction = math.log10(first_value / after_adam)
    lbfgs_reduction = math.log10(after_adam / final_value)
    return adam_reduction, lbfgs_reduction


def plot_spectra(
    diagnostics: dict[str, dict[str, dict]],
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.75), constrained_layout=True)
    for axis, phase, title in zip(
        axes,
        ("after_adam", "final"),
        ("(a) After Adam", "(b) After L-BFGS"),
    ):
        for model_name in KAN_MODELS:
            spectrum = np.asarray(
                diagnostics[model_name][phase]["positive_eigenvalues"],
                dtype=float,
            )
            if not len(spectrum):
                continue
            normalized = spectrum / spectrum[0]
            axis.semilogy(
                np.arange(1, len(normalized) + 1),
                normalized,
                color=COLORS[model_name],
                marker=MARKERS[model_name],
                markevery=max(1, len(normalized) // 8),
                markersize=4.0,
                label=DISPLAY_NAMES[model_name],
            )
        axis.set_xlabel("Active eigenvalue index")
        axis.set_ylabel(r"$\lambda_i/\lambda_{\max}$")
        axis.set_title(title, fontweight="bold")
        axis.grid(True, which="both", linestyle="--", alpha=0.30, linewidth=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.08),
    )
    save_figure(fig, output, "fig_energy_hessian_spectra", dpi)


def plot_correlations(
    diagnostics: dict[str, dict[str, dict]],
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.75), constrained_layout=True)
    image_handle = None
    for axis, model_name in zip(axes, KAN_MODELS):
        correlation = np.asarray(
            diagnostics[model_name]["after_adam"]["mean_edge_correlation"],
            dtype=float,
        )
        image_handle = axis.imshow(
            correlation, vmin=-1.0, vmax=1.0, cmap="RdBu_r",
            origin="lower", interpolation="nearest",
        )
        axis.set_title(DISPLAY_NAMES[model_name], fontweight="bold")
        axis.set_xlabel("Basis index")
        axis.set_xticks(range(correlation.shape[1]))
        axis.set_yticks(range(correlation.shape[0]))
        if axis is axes[0]:
            axis.set_ylabel("Basis index")
        else:
            axis.tick_params(labelleft=False)
    if image_handle is not None:
        colorbar = fig.colorbar(image_handle, ax=axes, shrink=0.88, pad=0.02)
        colorbar.set_label("Energy-Hessian correlation")
    save_figure(fig, output, "fig_energy_hessian_correlation_after_adam", dpi)


def plot_hessian_metrics(
    diagnostics: dict[str, dict[str, dict]],
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55), constrained_layout=True)
    positions = np.arange(len(KAN_MODELS))
    width = 0.36
    for offset, phase, label, alpha in (
        (-0.5 * width, "after_adam", "After Adam", 0.85),
        (0.5 * width, "final", "After L-BFGS", 0.55),
    ):
        condition_values = [
            math.log10(diagnostics[name][phase]["condition_number"])
            for name in KAN_MODELS
        ]
        coupling_values = [
            diagnostics[name][phase]["off_diagonal_rms"]
            for name in KAN_MODELS
        ]
        axes[0].bar(
            positions + offset, condition_values, width,
            color=[COLORS[name] for name in KAN_MODELS],
            edgecolor="black", linewidth=0.7, alpha=alpha, label=label,
        )
        axes[1].bar(
            positions + offset, coupling_values, width,
            color=[COLORS[name] for name in KAN_MODELS],
            edgecolor="black", linewidth=0.7, alpha=alpha, label=label,
        )
    for axis in axes:
        axis.set_xticks(positions, [SHORT_NAMES[name] for name in KAN_MODELS])
        axis.grid(True, axis="y", linestyle="--", alpha=0.32, linewidth=0.55)
        axis.set_axisbelow(True)
    axes[0].set_ylabel(r"$\log_{10}\kappa_+(H_E)$")
    axes[0].set_title("(a) Active Hessian condition number", fontweight="bold")
    axes[1].set_ylabel(r"$\rho_{\mathrm{off}}$")
    axes[1].set_title("(b) Parameter coupling", fontweight="bold")
    axes[0].legend(frameon=False)
    save_figure(fig, output, "fig_energy_hessian_metrics", dpi)


def plot_phase_reductions(
    reductions: dict[str, dict[str, tuple[float, float]]],
    output: Path,
    dpi: int,
) -> None:
    panels = (
        ("e_v", r"Deflection error $e_w$"),
        ("e_curvature", r"Curvature error $e_\kappa$"),
        ("e_moment", r"Moment error $e_M$"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.45), constrained_layout=True)
    positions = np.arange(len(ALL_MODELS))
    width = 0.36
    for axis, (key, title) in zip(axes, panels):
        adam_values = [reductions[name][key][0] for name in ALL_MODELS]
        lbfgs_values = [reductions[name][key][1] for name in ALL_MODELS]
        axis.bar(
            positions - width / 2.0, adam_values, width,
            color=[COLORS[name] for name in ALL_MODELS],
            edgecolor="black", linewidth=0.7, alpha=0.88, label="Adam",
        )
        axis.bar(
            positions + width / 2.0, lbfgs_values, width,
            color=[COLORS[name] for name in ALL_MODELS],
            edgecolor="black", linewidth=0.7, alpha=0.48,
            hatch="//", label="L-BFGS",
        )
        axis.axhline(0.0, color="black", linewidth=0.75)
        axis.set_xticks(
            positions, [SHORT_NAMES[name] for name in ALL_MODELS], rotation=20
        )
        axis.set_title(title, fontweight="bold")
        axis.set_ylabel("Error reduction (decades)")
        axis.grid(True, axis="y", linestyle="--", alpha=0.32, linewidth=0.55)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False)
    save_figure(fig, output, "fig_optimizer_phase_reduction", dpi)


def write_summary(
    diagnostics: dict[str, dict[str, dict]],
    reductions: dict[str, dict[str, tuple[float, float]]],
    output: Path,
) -> None:
    columns = [
        "model", "checkpoint", "positive_condition_number",
        "log10_positive_condition_number", "effective_rank",
        "off_diagonal_rms", "active_eigenvalues", "total_parameters",
        "adam_reduction_e_w", "lbfgs_reduction_e_w",
        "adam_reduction_e_curvature", "lbfgs_reduction_e_curvature",
        "adam_reduction_e_moment", "lbfgs_reduction_e_moment",
    ]
    with (output / "table_kirchhoff_optimization_mechanism.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for model_name in KAN_MODELS:
            for phase in ("after_adam", "final"):
                values = diagnostics[model_name][phase]
                row = {
                    "model": DISPLAY_NAMES[model_name],
                    "checkpoint": phase,
                    "positive_condition_number": values["condition_number"],
                    "log10_positive_condition_number": math.log10(
                        values["condition_number"]
                    ),
                    "effective_rank": values["effective_rank"],
                    "off_diagonal_rms": values["off_diagonal_rms"],
                    "active_eigenvalues": len(values["positive_eigenvalues"]),
                    "total_parameters": values["parameter_count"],
                    "adam_reduction_e_w": reductions[model_name]["e_v"][0],
                    "lbfgs_reduction_e_w": reductions[model_name]["e_v"][1],
                    "adam_reduction_e_curvature": (
                        reductions[model_name]["e_curvature"][0]
                    ),
                    "lbfgs_reduction_e_curvature": (
                        reductions[model_name]["e_curvature"][1]
                    ),
                    "adam_reduction_e_moment": (
                        reductions[model_name]["e_moment"][0]
                    ),
                    "lbfgs_reduction_e_moment": (
                        reductions[model_name]["e_moment"][1]
                    ),
                }
                writer.writerow(row)
    serializable = {
        "diagnostics": diagnostics,
        "phase_reductions": {
            model: {
                key: {"Adam": value[0], "L-BFGS": value[1]}
                for key, value in model_values.items()
            }
            for model, model_values in reductions.items()
        },
    }
    (output / "kirchhoff_optimization_mechanism.json").write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results_kirchhoff")
    parser.add_argument(
        "--solver", default="solve_kirchhoff_plate_gaussian.py",
        help="path to the training solver used to reconstruct the networks",
    )
    parser.add_argument(
        "--output", default="paper_outputs_kirchhoff/mechanism",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument(
        "--max-points", type=int, default=0,
        help=(
            "0 uses the complete training quadrature; a positive value uses "
            "a deterministic area-rescaled subset for a quick diagnostic"
        ),
    )
    parser.add_argument(
        "--eigenvalue-tolerance", type=float, default=1.0e-12,
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--reuse", action="store_true",
        help="reuse previously saved per-checkpoint NPZ diagnostics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk < 1:
        raise ValueError("--chunk must be positive")
    if args.max_points < 0:
        raise ValueError("--max-points must be non-negative")
    if not (0.0 < args.eigenvalue_tolerance < 1.0):
        raise ValueError("--eigenvalue-tolerance must lie in (0,1)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    set_style()
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    solver = import_solver(Path(args.solver))
    directories = case_directories(root)

    reductions: dict[str, dict[str, tuple[float, float]]] = {}
    for model_name in ALL_MODELS:
        history_path = directories[model_name] / "history.csv"
        if not history_path.exists():
            raise FileNotFoundError(f"missing training history: {history_path}")
        rows = read_history(history_path)
        reductions[model_name] = {
            key: phase_reductions(rows, key)
            for key in ("e_v", "e_curvature", "e_moment")
        }

    diagnostics: dict[str, dict[str, dict]] = {}
    checkpoint_names = {
        "after_adam": "model_after_adam.pt",
        "final": "model_final.pt",
    }
    for model_name in KAN_MODELS:
        case_dir = directories[model_name]
        sample_path = case_dir.parent / "common_samples.npz"
        if not sample_path.exists():
            raise FileNotFoundError(f"missing common quadrature: {sample_path}")
        with np.load(sample_path) as archive:
            all_points = np.asarray(archive["train_points"], dtype=np.float64)
            all_weights = np.asarray(archive["train_weights"], dtype=np.float64)
        points, weights = select_quadrature(
            all_points, all_weights, args.max_points
        )
        diagnostics[model_name] = {}
        for phase, checkpoint_name in checkpoint_names.items():
            checkpoint_path = case_dir / checkpoint_name
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
            cache_path = output / f"{model_name}_{phase}_energy_hessian.npz"
            print(
                f"[{model_name}] {phase}: {len(points)} quadrature points",
                flush=True,
            )
            if args.reuse and cache_path.exists():
                with np.load(cache_path) as archive:
                    hessian = np.asarray(archive["hessian"], dtype=np.float64)
                    input_count = int(archive["input_count"])
                    basis_count = int(archive["basis_count"])
            else:
                model, config = rebuild_model(
                    solver, model_name, checkpoint_path, device
                )
                dtype = next(model.parameters()).dtype
                hessian, input_count, basis_count = bending_energy_hessian(
                    model=model,
                    model_name=model_name,
                    points=points,
                    weights=weights,
                    nu=float(config["nu"]),
                    rigidity=float(config["rigidity"]),
                    device=device,
                    dtype=dtype,
                    chunk=args.chunk,
                )
                np.savez_compressed(
                    cache_path,
                    hessian=hessian,
                    input_count=input_count,
                    basis_count=basis_count,
                    quadrature_points=len(points),
                    quadrature_weight_sum=float(np.sum(weights)),
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            spectrum, condition, effective_rank = positive_spectrum(
                hessian, args.eigenvalue_tolerance
            )
            _, off_diagonal_rms = normalized_energy_correlation(
                hessian, args.eigenvalue_tolerance
            )
            mean_edge_correlation = average_edge_basis_correlation(
                hessian, input_count, basis_count,
                args.eigenvalue_tolerance,
            )
            diagnostics[model_name][phase] = {
                "condition_number": condition,
                "effective_rank": effective_rank,
                "off_diagonal_rms": off_diagonal_rms,
                "positive_eigenvalues": spectrum.tolist(),
                "mean_edge_correlation": mean_edge_correlation.tolist(),
                "parameter_count": int(hessian.shape[0]),
                "input_count": input_count,
                "basis_count": basis_count,
                "quadrature_points": len(points),
            }
            print(
                f"    active cond={condition:.4e}, "
                f"effective rank={effective_rank:.2f}, "
                f"off-diagonal RMS={off_diagonal_rms:.4e}",
                flush=True,
            )

    plot_spectra(diagnostics, output, args.dpi)
    plot_correlations(diagnostics, output, args.dpi)
    plot_hessian_metrics(diagnostics, output, args.dpi)
    plot_phase_reductions(reductions, output, args.dpi)
    write_summary(diagnostics, reductions, output)
    print(f"Saved optimization-mechanism outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
