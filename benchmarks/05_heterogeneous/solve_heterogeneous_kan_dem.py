#!/usr/bin/env python3
"""Hard-constrained DEM solver for the three-inclusion composite benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from DEM_solver import (
    DTYPE, FIELD_NAMES, HardConstraintDisplacement, HeterogeneousMaterial,
    area_report, as_dicts, build_quadrature, compare_reference, evaluate_grid,
    evaluate_points, hard_bc_diagnostics, history_errors, inclusion_mask,
    load_geometry, normalized_energy, profile_points, validate_geometry,
)
from KAN_NN import (
    MODEL_NAMES, build_network, matched_mlp_width, normalize_name,
    parameter_count,
)


@dataclass
class Config:
    model: str
    basis_count: int
    bspline_degree: int
    rbf_width: float
    width: int
    depth: int
    mlp_width: int
    matrix_young: float
    matrix_poisson: float
    inclusion_young: float
    inclusion_poisson: float
    plate_width: float
    plate_height: float
    macro_strain: float
    ellipses: list[dict[str, float]]
    quad_nx: int
    quad_ny: int
    quad_boundary_points: int
    quad_ring_scales: list[float]
    quad_order: int
    adam_steps: int
    lbfgs_steps: int
    learning_rate: float
    seed: int
    device: str
    grid_size: int
    profile_ellipse_index: int
    profile_points: int
    profile_span: float
    reference_npz: str
    history_stride: int
    log_every: int
    save_checkpoints: bool
    checkpoint_every: int
    output: str


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_history(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy a model state to CPU for compact, portable postprocessing files."""
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def write_json_atomic(path: Path, data: object) -> None:
    """Write JSON through a temporary file so interrupted jobs keep old data."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def build_model(cfg: Config) -> HardConstraintDisplacement:
    hidden_width = cfg.width
    if cfg.model == "mlp":
        if cfg.mlp_width == -1:
            kan_layers = [2] + [cfg.width] * cfg.depth + [2]
            budget = parameter_count(build_network(
                "chebyshev", kan_layers, cfg.basis_count, dtype=DTYPE))
            hidden_width = matched_mlp_width(cfg.depth, budget)
            cfg.mlp_width = hidden_width
            print(f"Parameter-matched MLP width={hidden_width}, budget={budget}")
        elif cfg.mlp_width > 0:
            hidden_width = cfg.mlp_width
    layers = [2] + [hidden_width] * cfg.depth + [2]
    network = build_network(
        cfg.model, layers, basis_count=cfg.basis_count,
        bspline_degree=cfg.bspline_degree, rbf_width=cfg.rbf_width,
        dtype=DTYPE)
    return HardConstraintDisplacement(
        network, cfg.plate_width, cfg.plate_height, cfg.macro_strain)


def train(cfg: Config) -> dict:
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    seed_all(cfg.seed)
    ellipses = load_geometry(cfg.ellipses)
    for warning in validate_geometry(ellipses, cfg.plate_width, cfg.plate_height):
        print(f"Geometry warning: {warning}")
    material = HeterogeneousMaterial(
        cfg.matrix_young, cfg.matrix_poisson,
        cfg.inclusion_young, cfg.inclusion_poisson,
        tuple(ellipses))

    output = Path(cfg.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    output.mkdir(parents=True, exist_ok=True)

    points, weights, nodes, triangles = build_quadrature(
        cfg.plate_width, cfg.plate_height, ellipses,
        cfg.quad_nx, cfg.quad_ny, cfg.quad_boundary_points,
        tuple(cfg.quad_ring_scales), cfg.quad_order)
    area = area_report(points, weights, cfg.plate_width, cfg.plate_height, ellipses)
    if area["relative_area_error"] > 5.0e-3:
        raise RuntimeError("quadrature total-area error exceeds 0.5%")
    if area["relative_inclusion_area_error"] > 2.0e-2:
        raise RuntimeError("quadrature inclusion-area error exceeds 2%")
    print(f"Quadrature: {len(points)} points, area={area['integrated_area']:.8f}, "
          f"total error={area['relative_area_error']:.3e}, "
          f"inclusion error={area['relative_inclusion_area_error']:.3e}")

    model = build_model(cfg).to(device=device, dtype=DTYPE)
    print(f"Model={cfg.model}, layers={model.network.layers_config}, "
          f"parameters={parameter_count(model)}")
    (output / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    np.savez_compressed(
        output / "quadrature.npz", x=points[:, 0], y=points[:, 1],
        weight=weights, inclusion_mask=inclusion_mask(points, ellipses),
        nodes=nodes, triangles=triangles)

    xy = torch.as_tensor(points, dtype=DTYPE, device=device).requires_grad_(True)
    wt = torch.as_tensor(weights[:, None], dtype=DTYPE, device=device)
    reference_path = Path(cfg.reference_npz)
    if not reference_path.exists():
        raise FileNotFoundError(f"FEM reference not found: {reference_path}")
    reference = np.load(reference_path, allow_pickle=False)

    def objective() -> torch.Tensor:
        return normalized_energy(model, xy, wt, material,
                                 area["integrated_area"], cfg.macro_strain)

    history: list[dict] = []
    checkpoint_entries: list[dict] = []
    checkpoint_directory = output / "checkpoints"
    started = time.perf_counter()

    def record(stage: str, global_step: int, stage_step: int,
               learning_rate: float) -> None:
        xy.grad = None
        energy = float(objective().detach().cpu())
        errors = history_errors(model, reference, material, device,
                                stride=cfg.history_stride)
        row = {
            "stage": stage, "step": global_step, "stage_step": stage_step,
            "energy": energy, "learning_rate": learning_rate,
            "wall_time_s": time.perf_counter() - started, **errors,
        }
        history.append(row)
        l2_text = ", ".join(
            f"{name}={errors['relative_l2_' + name]:.3e}"
            for name in ("u2", "e22", "s22"))
        print(f"{stage:7s} step={global_step:5d}, energy={energy:.6e}, {l2_text}",
              flush=True)

    def save_checkpoint(label: str, stage: str, global_step: int,
                        stage_step: int, energy: float | None = None) -> None:
        """Save weights and metadata needed for learned-edge postprocessing."""
        if not cfg.save_checkpoints:
            return
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        filename = f"{label}.pt"
        destination = checkpoint_directory / filename
        temporary = checkpoint_directory / f".{filename}.tmp"
        payload = {
            "format_version": 1,
            "purpose": "learned_edge_function_postprocessing",
            "label": label,
            "stage": stage,
            "global_step": int(global_step),
            "stage_step": int(stage_step),
            "energy": (None if energy is None else float(energy)),
            "elapsed_time_s": float(time.perf_counter() - started),
            "model": cfg.model,
            "layers": list(model.network.layers_config),
            "parameters": parameter_count(model),
            "state_dict": cpu_state_dict(model),
            "config": asdict(cfg),
        }
        torch.save(payload, temporary)
        temporary.replace(destination)
        entry = {
            "label": label,
            "stage": stage,
            "global_step": int(global_step),
            "stage_step": int(stage_step),
            "energy": (None if energy is None else float(energy)),
            "elapsed_time_s": payload["elapsed_time_s"],
            "file": filename,
        }
        checkpoint_entries.append(entry)
        write_json_atomic(checkpoint_directory / "manifest.json", {
            "format_version": 1,
            "model": cfg.model,
            "layers": list(model.network.layers_config),
            "basis_count": (0 if cfg.model == "mlp" else cfg.basis_count),
            "entries": checkpoint_entries,
        })
        print(f"Saved checkpoint: {destination}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    record("initial", 0, 0, 0.0)
    save_checkpoint("initial", "initial", 0, 0, history[-1]["energy"])

    adam = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam, T_max=max(cfg.adam_steps, 1), eta_min=1.0e-6)
    for step in range(1, cfg.adam_steps + 1):
        adam.zero_grad(set_to_none=True)
        xy.grad = None
        value = objective()
        if not torch.isfinite(value):
            raise FloatingPointError(f"non-finite loss at Adam step {step}")
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        adam.step()
        scheduler.step()
        if step == 1 or step % cfg.log_every == 0 or step == cfg.adam_steps:
            record("adam", step, step, adam.param_groups[0]["lr"])
        if (cfg.checkpoint_every > 0
                and step % cfg.checkpoint_every == 0
                and step < cfg.adam_steps):
            save_checkpoint(
                f"adam_step{step:06d}", "adam", step, step, None)

    adam_energy = (history[-1]["energy"]
                   if history and history[-1]["step"] == cfg.adam_steps
                   else float(objective().detach().cpu()))
    save_checkpoint("adam_end", "adam", cfg.adam_steps,
                    cfg.adam_steps, adam_energy)

    if cfg.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=0.8, max_iter=1, max_eval=20,
            tolerance_grad=1.0e-10, tolerance_change=1.0e-12,
            history_size=50, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            xy.grad = None
            value = objective()
            if not torch.isfinite(value):
                raise FloatingPointError("non-finite loss during L-BFGS")
            value.backward()
            return value

        for step in range(1, cfg.lbfgs_steps + 1):
            lbfgs.step(closure)
            if step == 1 or step % cfg.log_every == 0 or step == cfg.lbfgs_steps:
                record("lbfgs", cfg.adam_steps + step, step, 0.8)
            if (cfg.checkpoint_every > 0
                    and step % cfg.checkpoint_every == 0
                    and step < cfg.lbfgs_steps):
                save_checkpoint(
                    f"lbfgs_step{step:06d}", "lbfgs",
                    cfg.adam_steps + step, step, None)

        lbfgs_energy = (history[-1]["energy"]
                        if history
                        and history[-1]["step"] == cfg.adam_steps + cfg.lbfgs_steps
                        else float(objective().detach().cpu()))
        save_checkpoint("lbfgs_end", "lbfgs",
                        cfg.adam_steps + cfg.lbfgs_steps,
                        cfg.lbfgs_steps, lbfgs_energy)

    synchronize(device)
    training_time = time.perf_counter() - started
    fields = evaluate_grid(model, cfg.plate_width, cfg.plate_height, ellipses,
                           material, device, cfg.grid_size)
    profile_xy, profile_distance, profile_interfaces = profile_points(
        ellipses[cfg.profile_ellipse_index], cfg.profile_points,
        cfg.profile_span)
    profile_values = evaluate_points(model, profile_xy, material, device)
    fields.update({
        "profile_x": profile_xy[:, 0],
        "profile_y": profile_xy[:, 1],
        "profile_distance": profile_distance,
        "profile_interfaces": np.asarray(profile_interfaces),
        **{f"profile_{name}": values
           for name, values in profile_values.items()},
    })
    reference_metrics = compare_reference(fields, reference)
    reference.close()

    np.savez_compressed(output / "fields.npz", **fields)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)},
               output / "model.pt")
    write_history(output / "history.csv", history)
    metrics = {
        "model": cfg.model,
        "basis_count": (0 if cfg.model == "mlp" else cfg.basis_count),
        "layers": list(model.network.layers_config),
        "parameters": parameter_count(model),
        "training_time_s": training_time,
        "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / 1024**2
                               if device.type == "cuda" else 0.0),
        "seed": cfg.seed,
        "hard_constraints": True,
        "saved_checkpoints": len(checkpoint_entries),
        "checkpoint_manifest": ("checkpoints/manifest.json"
                                if cfg.save_checkpoints else ""),
        **area,
        **hard_bc_diagnostics(model, device),
        **reference_metrics,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=MODEL_NAMES, default="chebyshev")
    parser.add_argument("--basis-count", type=int, default=6)
    parser.add_argument("--bspline-degree", type=int, default=3)
    parser.add_argument("--rbf-width", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--mlp-width", type=int, default=-1,
                        help="-1: match KAN parameter budget; >0: explicit width")
    parser.add_argument("--matrix-young", type=float, default=210000.0)
    parser.add_argument("--matrix-poisson", type=float, default=0.3)
    parser.add_argument("--inclusion-young", type=float, default=262500.0,
                        help="default is 1.25 times the matrix modulus")
    parser.add_argument("--inclusion-poisson", type=float, default=0.3)
    parser.add_argument("--plate-width", type=float, default=1.0)
    parser.add_argument("--plate-height", type=float, default=1.0)
    parser.add_argument("--macro-strain", type=float, default=1.0e-3)
    parser.add_argument("--geometry-json",
                        default="reference/geometry_heterogeneous_3ellipses.json")
    parser.add_argument("--quad-nx", type=int, default=61)
    parser.add_argument("--quad-ny", type=int, default=61)
    parser.add_argument("--quad-boundary-points", type=int, default=160)
    parser.add_argument("--quad-ring-scales", type=float, nargs="+",
                        default=(0.75, 0.90, 1.0, 1.10, 1.25, 1.50))
    parser.add_argument("--quad-order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--adam-steps", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grid-size", type=int, default=301)
    parser.add_argument("--profile-ellipse-index", type=int, default=0,
                        help="zero-based inclusion used for the line profile")
    parser.add_argument("--profile-points", type=int, default=1001)
    parser.add_argument("--profile-span", type=float, default=1.8,
                        help="profile half-length divided by ellipse semi-axis a")
    parser.add_argument("--reference-npz",
                        default="reference/heterogeneous_fem_reference.npz")
    parser.add_argument("--history-stride", type=int, default=4,
                        help="FEM-grid stride used only for history L2 curves")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="additional checkpoint interval within each optimizer; "
                             "0 saves only initial/Adam-end/L-BFGS-end")
    parser.add_argument("--no-save-checkpoints", action="store_false",
                        dest="save_checkpoints",
                        help="disable model checkpoints used for edge-function plots")
    parser.set_defaults(save_checkpoints=True)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    args.model = normalize_name(args.model)
    if args.basis_count < 2:
        raise ValueError("--basis-count must be at least 2")
    if args.basis_count <= args.bspline_degree:
        raise ValueError("--basis-count must exceed --bspline-degree")
    if args.width < 1 or args.depth < 1:
        raise ValueError("--width and --depth must be positive")
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be non-negative")
    for value in (args.matrix_poisson, args.inclusion_poisson):
        if not (-1.0 < value < 0.5):
            raise ValueError("Poisson ratios must lie in (-1, 0.5)")
    if args.matrix_young <= 0.0 or args.inclusion_young <= 0.0:
        raise ValueError("Young's moduli must be positive")
    ellipses = load_geometry(args.geometry_json)
    if not 0 <= args.profile_ellipse_index < len(ellipses):
        raise ValueError("--profile-ellipse-index is outside the ellipse list")
    output = args.output or f"results/{args.model}"
    cfg = Config(
        model=args.model, basis_count=args.basis_count,
        bspline_degree=args.bspline_degree, rbf_width=args.rbf_width,
        width=args.width, depth=args.depth, mlp_width=args.mlp_width,
        matrix_young=args.matrix_young, matrix_poisson=args.matrix_poisson,
        inclusion_young=args.inclusion_young,
        inclusion_poisson=args.inclusion_poisson,
        plate_width=args.plate_width, plate_height=args.plate_height,
        macro_strain=args.macro_strain, ellipses=as_dicts(ellipses),
        quad_nx=args.quad_nx, quad_ny=args.quad_ny,
        quad_boundary_points=args.quad_boundary_points,
        quad_ring_scales=list(args.quad_ring_scales), quad_order=args.quad_order,
        adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps,
        learning_rate=args.learning_rate, seed=args.seed, device=args.device,
        grid_size=args.grid_size,
        profile_ellipse_index=args.profile_ellipse_index,
        profile_points=args.profile_points, profile_span=args.profile_span,
        reference_npz=args.reference_npz,
        history_stride=args.history_stride, log_every=args.log_every,
        save_checkpoints=args.save_checkpoints,
        checkpoint_every=args.checkpoint_every,
        output=output)
    train(cfg)


if __name__ == "__main__":
    main()
