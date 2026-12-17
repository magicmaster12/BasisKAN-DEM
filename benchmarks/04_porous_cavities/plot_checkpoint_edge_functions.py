#!/usr/bin/env python3
"""Visualize learned KAN edge functions over saved training checkpoints.

For every KAN layer, the edges with the largest final function RMS are selected.
The same edges are then followed through representative Adam/L-BFGS checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from KAN_NN import normalize_name
from KAN_NN.bspline import bspline_basis


KAN_MODELS = ("chebyshev", "legendre", "gaussian_rbf", "bspline")
DISPLAY = {
    "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF-KAN",
    "bspline": "Cubic B-spline KAN",
}
DEFAULT_LABELS = (
    "initial", "adam_step001500", "adam_end",
    "lbfgs_step001000", "lbfgs_end",
)


def load_torch(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def basis_matrix(model: str, z: torch.Tensor, count: int,
                 degree: int, rbf_width: float) -> torch.Tensor:
    if model == "chebyshev":
        values = [torch.ones_like(z), z]
        for _ in range(2, count):
            values.append(2.0 * z * values[-1] - values[-2])
        return torch.stack(values[:count], dim=-1)
    if model == "legendre":
        values = [torch.ones_like(z), z]
        for n in range(1, count - 1):
            values.append(((2.0 * n + 1.0) * z * values[-1]
                           - n * values[-2]) / (n + 1.0))
        return torch.stack(values[:count], dim=-1)
    if model == "gaussian_rbf":
        centres = torch.linspace(-1.0, 1.0, count, dtype=z.dtype)
        spacing = 2.0 / (count - 1)
        sigma = max(rbf_width * spacing, 1.0e-12)
        return torch.exp(-0.5 * ((z[:, None] - centres[None, :]) / sigma) ** 2)
    if model == "bspline":
        return bspline_basis(z, count, degree)
    raise ValueError(model)


def coefficient_tensors(payload: dict, layer_count: int) -> list[torch.Tensor]:
    state = payload.get("state_dict", payload)
    tensors = []
    for layer in range(layer_count):
        candidates = (
            f"network.layers.{layer}.coefficients",
            f"layers.{layer}.coefficients",
        )
        value = next((state[key] for key in candidates if key in state), None)
        if value is None:
            available = "\n  ".join(sorted(state))
            raise KeyError(
                f"coefficient tensor for layer {layer + 1} was not found; "
                f"available keys:\n  {available}"
            )
        tensors.append(value.detach().cpu().to(torch.float64))
    return tensors


def resolve_cases(root: Path, models: list[str], overrides: list[str]) -> dict[str, Path]:
    cases = {normalize_name(name): root / normalize_name(name) for name in models}
    for item in overrides:
        if "=" not in item:
            raise ValueError("--case must have the form MODEL=/path/to/result")
        name, raw = item.split("=", 1)
        name = normalize_name(name)
        if name not in KAN_MODELS:
            raise ValueError("MLP has no trainable KAN edge functions")
        cases[name] = Path(raw).expanduser()
    for name, directory in cases.items():
        manifest = directory / "checkpoints" / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{name}: missing {manifest}")
    return cases


def choose_entries(manifest: dict, requested: list[str]) -> list[dict]:
    entries = manifest["entries"]
    by_label = {entry["label"]: entry for entry in entries}
    chosen = [by_label[label] for label in requested if label in by_label]
    if len(chosen) < 2:
        available = ", ".join(by_label)
        raise ValueError(f"fewer than two requested checkpoints found; available: {available}")
    return chosen


def checkpoint_title(entry: dict) -> str:
    stage = str(entry["stage"])
    if stage == "initial":
        return "Initial"
    if entry["label"].endswith("_end"):
        return f"{stage.upper()} end\nstep {entry['global_step']}"
    return f"{stage.upper()}\nstep {entry['global_step']}"


def plot_case(name: str, directory: Path, output: Path, labels: list[str],
              edge_count: int, points: int, dpi: int) -> None:
    manifest = json.loads(
        (directory / "checkpoints" / "manifest.json").read_text(encoding="utf-8")
    )
    entries = choose_entries(manifest, labels)
    payloads = [load_torch(directory / "checkpoints" / entry["file"])
                for entry in entries]
    config = payloads[-1]["config"]
    layers = list(payloads[-1].get("layers", manifest["layers"]))
    layer_count = len(layers) - 1
    count = int(config["basis_count"])
    degree = int(config.get("bspline_degree", 3))
    rbf_width = float(config.get("rbf_width", 1.5))
    z = torch.linspace(-1.0, 1.0, points, dtype=torch.float64)
    basis = basis_matrix(name, z, count, degree, rbf_width)
    coefficients = [coefficient_tensors(payload, layer_count)
                    for payload in payloads]

    selected: list[list[tuple[int, int, float]]] = []
    curves: dict[tuple[int, int, int], np.ndarray] = {}
    final_coefficients = coefficients[-1]
    for layer, coeff in enumerate(final_coefficients):
        # coeff: input x output x basis; result: point x input x output
        final_functions = torch.einsum("pk,iok->pio", basis, coeff)
        rms = torch.sqrt(torch.mean(final_functions.square(), dim=0))
        n_select = min(edge_count, rms.numel())
        flat = torch.topk(rms.reshape(-1), k=n_select, largest=True).indices
        layer_edges = []
        for index in flat.tolist():
            i = index // rms.shape[1]
            j = index % rms.shape[1]
            layer_edges.append((i, j, float(rms[i, j])))
        selected.append(layer_edges)
        for checkpoint, checkpoint_coefficients in enumerate(coefficients):
            values = torch.einsum(
                "pk,iok->pio", basis, checkpoint_coefficients[layer]
            ).numpy()
            for i, j, _ in layer_edges:
                curves[(checkpoint, layer, i * layers[layer + 1] + j)] = values[:, i, j]

    output.mkdir(parents=True, exist_ok=True)
    colours = plt.cm.tab10(np.linspace(0.0, 0.9, edge_count))
    fig, axes = plt.subplots(
        layer_count, len(entries),
        figsize=(3.0 * len(entries), 2.35 * layer_count),
        sharex=True, squeeze=False,
    )
    for layer in range(layer_count):
        all_values = [curves[(checkpoint, layer, i * layers[layer + 1] + j)]
                      for checkpoint in range(len(entries))
                      for i, j, _ in selected[layer]]
        limit = 1.06 * max(float(np.max(np.abs(value))) for value in all_values)
        limit = max(limit, 1.0e-12)
        for checkpoint, entry in enumerate(entries):
            axis = axes[layer, checkpoint]
            for edge_index, (i, j, _) in enumerate(selected[layer]):
                axis.plot(
                    z.numpy(), curves[(checkpoint, layer, i * layers[layer + 1] + j)],
                    color=colours[edge_index], lw=1.15,
                    label=fr"$\phi_{{{i+1},{j+1}}}^{{({layer+1})}}$",
                )
            axis.axhline(0.0, color="0.35", lw=0.55)
            axis.set_ylim(-limit, limit)
            axis.grid(True, ls=":", lw=0.5, alpha=0.75)
            if layer == 0:
                axis.set_title(checkpoint_title(entry), fontsize=10)
            if checkpoint == 0:
                axis.set_ylabel(fr"Layer {layer + 1}: $\phi_{{ij}}^{{({layer+1})}}(z)$")
            if layer == layer_count - 1:
                axis.set_xlabel(r"Normalized edge coordinate $z$")
            if layer == 0 and checkpoint == len(entries) - 1:
                axis.legend(fontsize=6.6, frameon=False, ncol=2, loc="best")
    fig.suptitle(f"Evolution of learned edge functions: {DISPLAY[name]}", y=1.002)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"learned_edge_evolution_{name}.{suffix}",
                    dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    with (output / f"selected_edges_{name}.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "layer", "input_node", "output_node",
                         "final_function_rms"])
        for layer, layer_edges in enumerate(selected):
            for i, j, rms in layer_edges:
                writer.writerow([name, layer + 1, i + 1, j + 1, rms])
    print(f"Wrote learned-edge evolution for {name}: {output}", flush=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path("results_edge_checkpoints"))
    parser.add_argument("--models", nargs="+", choices=KAN_MODELS,
                        default=list(KAN_MODELS))
    parser.add_argument("--case", action="append", default=[],
                        metavar="MODEL=PATH")
    parser.add_argument("--output", type=Path,
                        default=Path("paper_outputs/learned_edges"))
    parser.add_argument("--checkpoints", nargs="+", default=list(DEFAULT_LABELS),
                        help="checkpoint labels to plot, in column order")
    parser.add_argument("--edges-per-layer", type=int, default=6)
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.edges_per_layer < 1:
        raise ValueError("--edges-per-layer must be positive")
    if args.points < 101:
        raise ValueError("--points must be at least 101")
    cases = resolve_cases(args.root, args.models, args.case)
    for name, directory in cases.items():
        plot_case(name, directory, args.output, args.checkpoints,
                  args.edges_per_layer, args.points, args.dpi)


if __name__ == "__main__":
    main()
