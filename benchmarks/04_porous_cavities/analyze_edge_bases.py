#!/usr/bin/env python3
"""Mechanism diagnostics for the four KAN edge bases in Example 4.

The script reads trained ``model.pt`` and ``quadrature.npz`` files.  It does
not retrain a model.  Two groups of diagnostics are produced:

1. Basis profiles B_k, dB_k/dz and d^2B_k/dz^2 on z in (-1, 1), together
   with continuous uniform-measure Gram matrices.
2. Layer-wise empirical Gram matrices evaluated at the actual pre-tanh edge
   inputs of each trained network.  Empirical derivatives are taken with
   respect to the pre-tanh variable, so the tanh chain rule is included.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from KAN_NN import build_network, normalize_name
from KAN_NN.bspline import bspline_basis


KAN_MODELS = ("chebyshev", "legendre", "gaussian_rbf", "bspline")
DISPLAY_NAMES = {
    "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF--KAN",
    "bspline": "Cubic B-spline KAN",
}
COLORS = {
    "chebyshev": "#0072B2",
    "legendre": "#D55E00",
    "gaussian_rbf": "#009E73",
    "bspline": "#CC79A7",
}
MARKERS = {
    "chebyshev": "o",
    "legendre": "s",
    "gaussian_rbf": "^",
    "bspline": "D",
}


def load_checkpoint(path: Path) -> dict:
    """Load checkpoints written by old and new PyTorch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def basis_matrix(name: str, z: torch.Tensor, basis_count: int,
                 bspline_degree: int, rbf_width: float) -> torch.Tensor:
    """Evaluate the K basis functions at a one-dimensional coordinate z."""
    z = z.reshape(-1)
    if name == "chebyshev":
        values = [torch.ones_like(z), z]
        for _ in range(2, basis_count):
            values.append(2.0 * z * values[-1] - values[-2])
        return torch.stack(values[:basis_count], dim=-1)
    if name == "legendre":
        values = [torch.ones_like(z), z]
        for n in range(1, basis_count - 1):
            values.append(
                ((2.0 * n + 1.0) * z * values[-1] - n * values[-2])
                / (n + 1.0)
            )
        return torch.stack(values[:basis_count], dim=-1)
    if name == "gaussian_rbf":
        centres = torch.linspace(-1.0, 1.0, basis_count,
                                 dtype=z.dtype, device=z.device)
        spacing = 2.0 / (basis_count - 1)
        sigma = max(float(rbf_width) * spacing, 1.0e-12)
        return torch.exp(-0.5 * ((z[:, None] - centres[None, :]) / sigma) ** 2)
    if name == "bspline":
        return bspline_basis(z, basis_count, bspline_degree)
    raise ValueError(f"unsupported edge basis: {name}")


def basis_and_derivatives(name: str, coordinate: np.ndarray,
                          basis_count: int, bspline_degree: int,
                          rbf_width: float, apply_tanh: bool) -> list[np.ndarray]:
    """Return basis values and first/second exact autograd derivatives.

    If apply_tanh is false, derivatives are with respect to z.  If it is
    true, the evaluated functions are B_k(tanh(x)) and derivatives are with
    respect to x, thereby including both tanh chain-rule factors.
    """
    x = torch.as_tensor(coordinate, dtype=torch.float64).reshape(-1).clone()
    x.requires_grad_(True)
    z = torch.tanh(x) if apply_tanh else x
    basis = basis_matrix(name, z, basis_count, bspline_degree, rbf_width)
    first: list[torch.Tensor] = []
    second: list[torch.Tensor] = []
    for k in range(basis_count):
        y = basis[:, k]
        if y.requires_grad:
            d1 = torch.autograd.grad(
                y, x, grad_outputs=torch.ones_like(y), create_graph=True,
                retain_graph=True, allow_unused=True)[0]
        else:
            d1 = None
        if d1 is None:
            d1 = torch.zeros_like(x)
        if d1.requires_grad:
            d2 = torch.autograd.grad(
                d1, x, grad_outputs=torch.ones_like(d1), create_graph=False,
                retain_graph=True, allow_unused=True)[0]
        else:
            d2 = None
        if d2 is None:
            d2 = torch.zeros_like(x)
        first.append(d1.detach())
        second.append(d2.detach())
    return [
        basis.detach().cpu().numpy(),
        torch.stack(first, dim=-1).detach().cpu().numpy(),
        torch.stack(second, dim=-1).detach().cpu().numpy(),
    ]


def weighted_gram(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / np.sum(weights)
    gram = values.T @ (weights[:, None] * values)
    return 0.5 * (gram + gram.T)


def spectral_metrics(gram: np.ndarray, relative_threshold: float) -> dict:
    """PSD spectral metrics, with structurally zero derivative modes removed."""
    gram = 0.5 * (gram + gram.T)
    eigenvalues = np.linalg.eigvalsh(gram)
    largest = max(float(np.max(eigenvalues)), 0.0)
    cutoff = relative_threshold * max(largest, np.finfo(float).tiny)
    positive = eigenvalues[eigenvalues > cutoff]
    if positive.size:
        smallest_positive = float(np.min(positive))
        condition = float(np.max(positive) / smallest_positive)
        probabilities = positive / np.sum(positive)
        effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    else:
        smallest_positive = math.nan
        condition = math.inf
        effective_rank = 0.0

    diagonal = np.diag(gram)
    active_cutoff = relative_threshold * max(
        float(np.max(diagonal)), np.finfo(float).tiny
    )
    active = diagonal > active_cutoff
    if np.count_nonzero(active):
        sub = gram[np.ix_(active, active)]
        scale = np.sqrt(np.maximum(np.diag(sub), np.finfo(float).tiny))
        correlation = sub / np.outer(scale, scale)
        correlation = 0.5 * (correlation + correlation.T)
        correlation_eigenvalues = np.linalg.eigvalsh(correlation)
        correlation_positive = correlation_eigenvalues[
            correlation_eigenvalues > relative_threshold
        ]
        correlation_condition = (
            float(np.max(correlation_positive) / np.min(correlation_positive))
            if correlation_positive.size else math.inf
        )
        off_diagonal = correlation - np.eye(correlation.shape[0])
        coherence = float(np.max(np.abs(off_diagonal))) if correlation.shape[0] > 1 else 0.0
    else:
        correlation_condition = math.inf
        coherence = math.nan

    return {
        "trace": float(np.trace(gram)),
        "eigenvalue_max": largest,
        "eigenvalue_min_positive": smallest_positive,
        "positive_rank": int(positive.size),
        "condition_positive": condition,
        "correlation_condition_positive": correlation_condition,
        "coherence": coherence,
        "effective_rank": effective_rank,
        "eigenvalues": eigenvalues,
    }


def resolve_cases(root: Path, models: Iterable[str], overrides: list[str]) -> dict[str, Path]:
    cases = {normalize_name(name): root / normalize_name(name) for name in models}
    for item in overrides:
        if "=" not in item:
            raise ValueError("--case must have the form model=/path/to/result")
        name, raw_path = item.split("=", 1)
        name = normalize_name(name)
        if name == "mlp":
            raise ValueError("MLP has no trainable edge-basis family")
        cases[name] = Path(raw_path).expanduser()
    missing = []
    for name, directory in cases.items():
        for filename in ("model.pt", "quadrature.npz"):
            if not (directory / filename).is_file():
                missing.append(str(directory / filename))
    if missing:
        joined = "\n  ".join(missing)
        raise FileNotFoundError(f"required result files are missing:\n  {joined}")
    return cases


def read_case(name: str, directory: Path, device: torch.device,
              sample_size: int, seed: int) -> dict:
    payload = load_checkpoint(directory / "model.pt")
    config = payload.get("config")
    if config is None:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    checkpoint_name = normalize_name(config.get("model", name))
    if checkpoint_name != name:
        raise ValueError(
            f"{directory}: requested {name}, but checkpoint contains {checkpoint_name}"
        )

    metrics_path = directory / "metrics.json"
    metrics = (json.loads(metrics_path.read_text(encoding="utf-8"))
               if metrics_path.is_file() else {})
    layers = metrics.get("layers")
    if layers is None:
        width = int(config["width"])
        depth = int(config["depth"])
        layers = [2] + [width] * depth + [2]
    basis_count = int(config.get("basis_count", 6))
    bspline_degree = int(config.get("bspline_degree", 3))
    rbf_width = float(config.get("rbf_width", 1.5))
    network = build_network(
        name, layers, basis_count=basis_count,
        bspline_degree=bspline_degree, rbf_width=rbf_width,
        dtype=torch.float64,
    )
    saved_state = payload.get("state_dict", payload)
    network_state = {
        key[len("network."):]: value
        for key, value in saved_state.items()
        if key.startswith("network.")
    }
    if not network_state:
        network_state = saved_state
    network.load_state_dict(network_state, strict=True)
    network.to(device=device, dtype=torch.float64).eval()

    with np.load(directory / "quadrature.npz", allow_pickle=False) as quadrature:
        points = np.column_stack((quadrature["x"], quadrature["y"]))
        point_weights = np.asarray(quadrature["weight"], dtype=np.float64)
    if sample_size > 0 and sample_size < len(points):
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(points), sample_size, replace=False))
        points = points[indices]
        point_weights = point_weights[indices]
    point_weights = point_weights / np.sum(point_weights)

    # HardConstraintDisplacement feeds normalized coordinates to the raw KAN.
    # Reproduce that mapping here before recording the input of the first layer.
    network_points = np.asarray(points, dtype=np.float64).copy()
    plate_width = float(config.get("plate_width", 1.0))
    plate_height = float(config.get("plate_height", 1.0))
    network_points[:, 0] = 2.0 * network_points[:, 0] / plate_width - 1.0
    network_points[:, 1] = 2.0 * network_points[:, 1] / plate_height - 1.0

    layer_inputs: list[np.ndarray] = []
    current = torch.as_tensor(network_points, dtype=torch.float64, device=device)
    with torch.no_grad():
        for layer in network.layers:
            layer_inputs.append(current.detach().cpu().numpy())
            current = layer(current)

    return {
        "name": name,
        "directory": directory,
        "config": config,
        "layers": list(layers),
        "basis_count": basis_count,
        "bspline_degree": bspline_degree,
        "rbf_width": rbf_width,
        "point_weights": point_weights,
        "layer_inputs": layer_inputs,
    }


def append_metric_row(rows: list[dict], scope: str, case: dict, layer: int,
                      derivative_order: int, gram: np.ndarray,
                      relative_threshold: float,
                      derivative_amplification: float = math.nan) -> None:
    metric = spectral_metrics(gram, relative_threshold)
    rows.append({
        "scope": scope,
        "model": case["name"],
        "layer": layer,
        "derivative_order": derivative_order,
        "basis_count": case["basis_count"],
        "trace": metric["trace"],
        "eigenvalue_max": metric["eigenvalue_max"],
        "eigenvalue_min_positive": metric["eigenvalue_min_positive"],
        "positive_rank": metric["positive_rank"],
        "condition_positive": metric["condition_positive"],
        "correlation_condition_positive": metric["correlation_condition_positive"],
        "coherence": metric["coherence"],
        "effective_rank": metric["effective_rank"],
        "derivative_amplification": derivative_amplification,
    })


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_number(value: float) -> str:
    if not np.isfinite(value):
        return "--"
    if value >= 1.0e4 or (0 < abs(value) < 1.0e-2):
        return f"{value:.2e}"
    return f"{value:.2f}"


def save_latex_tables(output: Path, rows: list[dict], input_rows: list[dict]) -> None:
    continuous = [row for row in rows if row["scope"] == "continuous"]
    by_key = {(row["model"], row["derivative_order"]): row for row in continuous}
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Edge basis & $\kappa_+^{(0)}$ & $\kappa_+^{(1)}$ & $\kappa_+^{(2)}$ & $A_1$ & $A_2$ \\",
        r"\midrule",
    ]
    for name in KAN_MODELS:
        if (name, 0) not in by_key:
            continue
        r0, r1, r2 = (by_key[(name, m)] for m in range(3))
        label = DISPLAY_NAMES[name].replace("--", r"--")
        lines.append(
            f"{label} & {fmt_number(r0['condition_positive'])} & "
            f"{fmt_number(r1['condition_positive'])} & "
            f"{fmt_number(r2['condition_positive'])} & "
            f"{fmt_number(r1['derivative_amplification'])} & "
            f"{fmt_number(r2['derivative_amplification'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "continuous_basis_conditioning.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    empirical = [row for row in rows if row["scope"] == "empirical"]
    by_empirical = {
        (row["model"], row["layer"], row["derivative_order"]): row
        for row in empirical
    }
    saturation = {(row["model"], row["layer"]): row for row in input_rows}
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Layer & $\widehat{\kappa}_+^{(0)}$ & $\widehat{\kappa}_+^{(1)}$ & $\widehat{\kappa}_+^{(2)}$ & $|\widehat{x}|>0.95$ (\%) \\",
        r"\midrule",
    ]
    for name in KAN_MODELS:
        layers = sorted({row["layer"] for row in empirical if row["model"] == name})
        for layer in layers:
            values = [by_empirical[(name, layer, m)]["condition_positive"] for m in range(3)]
            sat = saturation[(name, layer)]["tanh_saturation_percent"]
            lines.append(
                f"{DISPLAY_NAMES[name]} & {layer + 1} & "
                f"{fmt_number(values[0])} & {fmt_number(values[1])} & "
                f"{fmt_number(values[2])} & {sat:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "empirical_basis_conditioning.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def plot_profiles(output: Path, cases: list[dict], profile_points: int,
                  dpi: int) -> None:
    z = np.linspace(-1.0 + 1.0e-6, 1.0 - 1.0e-6, profile_points)
    fig, axes = plt.subplots(len(cases), 3, figsize=(12.2, 3.0 * len(cases)),
                             sharex=True)
    if len(cases) == 1:
        axes = axes[None, :]
    column_titles = [r"$B_k(z)$", r"$\mathrm{d}B_k/\mathrm{d}z$",
                     r"$\mathrm{d}^2B_k/\mathrm{d}z^2$"]
    for row_index, case in enumerate(cases):
        arrays = basis_and_derivatives(
            case["name"], z, case["basis_count"], case["bspline_degree"],
            case["rbf_width"], apply_tanh=False,
        )
        colours = plt.cm.viridis(np.linspace(0.05, 0.95, case["basis_count"]))
        for derivative_order, axis in enumerate(axes[row_index]):
            for k in range(case["basis_count"]):
                axis.plot(z, arrays[derivative_order][:, k], color=colours[k],
                          lw=1.35, label=fr"$k={k}$")
            axis.axhline(0.0, color="0.55", lw=0.6)
            axis.grid(True, which="both", ls=":", lw=0.55, alpha=0.7)
            if row_index == 0:
                axis.set_title(column_titles[derivative_order])
            if row_index == len(cases) - 1:
                axis.set_xlabel(r"Normalized edge coordinate $z$")
        axes[row_index, 0].set_ylabel(DISPLAY_NAMES[case["name"]])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 8),
               frameon=False, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"basis_profiles_derivatives.{suffix}", dpi=dpi,
                    bbox_inches="tight")
    plt.close(fig)


def plot_continuous_spectra(output: Path, spectra: dict, dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))
    for derivative_order, axis in enumerate(axes):
        for name in KAN_MODELS:
            key = (name, derivative_order)
            if key not in spectra:
                continue
            eigenvalues = np.sort(np.maximum(spectra[key], 0.0))[::-1]
            scale = max(float(eigenvalues[0]), np.finfo(float).tiny)
            normalized = np.maximum(eigenvalues / scale, 1.0e-16)
            axis.semilogy(np.arange(1, len(normalized) + 1), normalized,
                          color=COLORS[name], marker=MARKERS[name], ms=4.0,
                          lw=1.35, label=DISPLAY_NAMES[name])
        axis.set_title(fr"Derivative order $m={derivative_order}$")
        axis.set_xlabel("Eigenvalue index")
        axis.set_ylabel(r"$\lambda_i/\lambda_{\max}$")
        axis.grid(True, which="both", ls=":", lw=0.55, alpha=0.75)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"continuous_gram_spectra.{suffix}", dpi=dpi,
                    bbox_inches="tight")
    plt.close(fig)


def plot_empirical_spectra(output: Path, spectra: dict, cases: list[dict],
                           dpi: int) -> None:
    maximum_layers = max(len(case["layer_inputs"]) for case in cases)
    fig, axes = plt.subplots(3, maximum_layers,
                             figsize=(3.35 * maximum_layers, 8.2),
                             squeeze=False)
    for derivative_order in range(3):
        for layer_index in range(maximum_layers):
            axis = axes[derivative_order, layer_index]
            for case in cases:
                key = (case["name"], layer_index, derivative_order)
                if key not in spectra:
                    continue
                eigenvalues = np.sort(np.maximum(spectra[key], 0.0))[::-1]
                scale = max(float(eigenvalues[0]), np.finfo(float).tiny)
                normalized = np.maximum(eigenvalues / scale, 1.0e-16)
                axis.semilogy(np.arange(1, len(normalized) + 1), normalized,
                              color=COLORS[case["name"]],
                              marker=MARKERS[case["name"]], ms=3.4, lw=1.1,
                              label=DISPLAY_NAMES[case["name"]])
            if derivative_order == 0:
                axis.set_title(f"Layer {layer_index + 1}")
            if layer_index == 0:
                axis.set_ylabel(fr"$m={derivative_order}$: $\lambda_i/\lambda_{{\max}}$")
            if derivative_order == 2:
                axis.set_xlabel("Eigenvalue index")
            axis.grid(True, which="both", ls=":", lw=0.5, alpha=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"empirical_gram_spectra.{suffix}", dpi=dpi,
                    bbox_inches="tight")
    plt.close(fig)


def plot_empirical_conditions(output: Path, rows: list[dict], dpi: int) -> None:
    empirical = [row for row in rows if row["scope"] == "empirical"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))
    for derivative_order, axis in enumerate(axes):
        for name in KAN_MODELS:
            selected = sorted(
                (row for row in empirical
                 if row["model"] == name
                 and row["derivative_order"] == derivative_order),
                key=lambda row: row["layer"],
            )
            if not selected:
                continue
            layers = np.array([row["layer"] + 1 for row in selected])
            conditions = np.array([row["condition_positive"] for row in selected])
            axis.semilogy(layers, conditions, color=COLORS[name],
                          marker=MARKERS[name], ms=5.0, lw=1.35,
                          label=DISPLAY_NAMES[name])
        axis.set_title(fr"Derivative order $m={derivative_order}$")
        axis.set_xlabel("KAN layer")
        axis.set_ylabel(r"$\widehat{\kappa}_+(G^{(m)})$")
        axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        axis.grid(True, which="both", ls=":", lw=0.55, alpha=0.75)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"empirical_condition_numbers.{suffix}", dpi=dpi,
                    bbox_inches="tight")
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path("results_lbfgs3000"),
                        help="root containing one result directory per model")
    parser.add_argument("--models", nargs="+", default=list(KAN_MODELS),
                        choices=KAN_MODELS)
    parser.add_argument(
        "--case", action="append", default=[], metavar="MODEL=PATH",
        help="override one model directory; may be supplied repeatedly",
    )
    parser.add_argument("--output", type=Path,
                        default=Path("paper_outputs/basis_mechanisms"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-size", type=int, default=4096,
                        help="quadrature points used for empirical statistics; <=0 uses all")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quadrature-order", type=int, default=512,
                        help="Gauss--Legendre order for continuous Gram matrices")
    parser.add_argument("--profile-points", type=int, default=1001)
    parser.add_argument("--spectrum-threshold", type=float, default=1.0e-10,
                        help="relative cutoff for structurally zero eigenvalues")
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.quadrature_order < 32:
        raise ValueError("--quadrature-order should be at least 32")
    if args.profile_points < 101:
        raise ValueError("--profile-points should be at least 101")
    if not (0.0 < args.spectrum_threshold < 1.0):
        raise ValueError("--spectrum-threshold must lie in (0, 1)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    cases_by_name = resolve_cases(args.root, args.models, args.case)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [
        read_case(name, directory, device, args.sample_size, args.seed)
        for name, directory in cases_by_name.items()
    ]
    print("Loaded trained KAN results:")
    for case in cases:
        print(f"  {case['name']:13s} {case['directory']} "
              f"K={case['basis_count']}, layers={case['layers']}")

    plot_profiles(args.output, cases, args.profile_points, args.dpi)

    rows: list[dict] = []
    input_rows: list[dict] = []
    continuous_spectra: dict[tuple[str, int], np.ndarray] = {}
    empirical_spectra: dict[tuple[str, int, int], np.ndarray] = {}
    saved_grams: dict[str, np.ndarray] = {}

    nodes, gauss_weights = np.polynomial.legendre.leggauss(args.quadrature_order)
    for case in cases:
        print(f"Continuous basis analysis: {case['name']}", flush=True)
        values = basis_and_derivatives(
            case["name"], nodes, case["basis_count"], case["bspline_degree"],
            case["rbf_width"], apply_tanh=False,
        )
        grams = [weighted_gram(array, gauss_weights) for array in values]
        base_trace = max(float(np.trace(grams[0])), np.finfo(float).tiny)
        for derivative_order, gram in enumerate(grams):
            amplification = math.sqrt(max(float(np.trace(gram)), 0.0) / base_trace)
            append_metric_row(
                rows, "continuous", case, -1, derivative_order, gram,
                args.spectrum_threshold, amplification,
            )
            continuous_spectra[(case["name"], derivative_order)] = np.linalg.eigvalsh(gram)
            saved_grams[
                f"continuous__{case['name']}__m{derivative_order}"
            ] = gram

        for layer_index, layer_input in enumerate(case["layer_inputs"]):
            print(f"Empirical basis analysis: {case['name']}, "
                  f"layer {layer_index + 1}/{len(case['layer_inputs'])}",
                  flush=True)
            flat_input = np.asarray(layer_input, dtype=np.float64).reshape(-1)
            repeated_weights = np.repeat(case["point_weights"], layer_input.shape[1])
            z = np.tanh(flat_input)
            input_rows.append({
                "model": case["name"],
                "layer": layer_index,
                "pre_tanh_mean": float(np.mean(flat_input)),
                "pre_tanh_std": float(np.std(flat_input)),
                "tanh_mean": float(np.mean(z)),
                "tanh_std": float(np.std(z)),
                "tanh_q01": float(np.quantile(z, 0.01)),
                "tanh_q99": float(np.quantile(z, 0.99)),
                "tanh_saturation_percent": float(100.0 * np.mean(np.abs(z) > 0.95)),
            })
            arrays = basis_and_derivatives(
                case["name"], flat_input, case["basis_count"],
                case["bspline_degree"], case["rbf_width"], apply_tanh=True,
            )
            for derivative_order, array in enumerate(arrays):
                gram = weighted_gram(array, repeated_weights)
                append_metric_row(
                    rows, "empirical", case, layer_index, derivative_order,
                    gram, args.spectrum_threshold,
                )
                empirical_spectra[(case["name"], layer_index, derivative_order)] = (
                    np.linalg.eigvalsh(gram)
                )
                saved_grams[
                    f"empirical__{case['name']}__layer{layer_index + 1}__m{derivative_order}"
                ] = gram

    save_csv(args.output / "basis_conditioning_metrics.csv", rows)
    save_csv(args.output / "edge_input_statistics.csv", input_rows)
    np.savez_compressed(args.output / "gram_matrices.npz", **saved_grams)
    save_latex_tables(args.output, rows, input_rows)
    plot_continuous_spectra(args.output, continuous_spectra, args.dpi)
    plot_empirical_spectra(args.output, empirical_spectra, cases, args.dpi)
    plot_empirical_conditions(args.output, rows, args.dpi)

    summary = {
        "root": str(args.root),
        "cases": {case["name"]: str(case["directory"]) for case in cases},
        "sample_size": args.sample_size,
        "quadrature_order": args.quadrature_order,
        "spectrum_threshold": args.spectrum_threshold,
        "derivative_conventions": {
            "continuous": "derivatives of B_k(z) with respect to z",
            "empirical": "derivatives of B_k(tanh(x)) with respect to pre-tanh x",
        },
    }
    (args.output / "analysis_config.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved basis-mechanism diagnostics to {args.output}")


if __name__ == "__main__":
    main()
