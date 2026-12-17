#!/usr/bin/env python3
"""Train one multi-basis KAN model for an elliptic-hole plate in tension."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from KAN_NN.chebyshev import ChebyPINN
from KAN_NN.bspline import KANPINN as BSplinePINN
from KAN_NN.mlp import MLPPINN
from KAN_NN.legendre import LegendrePINN
from KAN_NN.gaussian_rbf import GaussianRBFPINN

from solid_mechanics import (
    Geometry,
    HardConstrainedDisplacement,
    Material,
    displacement_gradient,
    equilibrium_residual,
    hole_coordinates,
    normalized_energy_density,
    normalized_stress,
    sample_domain,
    sample_natural_boundary,
    von_mises,
)

def parameter_count(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )

STRESS_NAMES = ("sxx", "syy", "sxy", "vm")


@dataclass
class Config:
    model: str
    basis: str
    basis_count: int
    degree: int
    grid_size: int
    width: int
    depth: int
    aspect: float
    bc_mode: str
    feature_mode: str
    young_pa: float
    poisson: float
    displacement_m: float
    n_points: int
    boundary_points: int
    y_power: float
    adam_steps: int
    lbfgs_steps: int
    learning_rate: float
    equilibrium_weight: float
    traction_weight: float
    rbf_count: int
    rbf_width: float
    bspline_degree: int
    laguerre_alpha: float
    wavelet_type: str
    wavelet_width: float
    seed: int
    device: str
    dtype: str
    chunk_size: int
    eval_grid: int
    eval_chunk: int
    hole_points: int
    log_every: int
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


def resolved_feature_mode(cfg: Config) -> str:
    if cfg.feature_mode != "auto":
        return cfg.feature_mode
    return "symmetric_hole" if cfg.bc_mode == "symmetric_uniaxial" else "hole_aware"


def build_model(
    cfg: Config,
    geometry: Geometry,
) -> nn.Module:
    layers = (
        [2]
        + [cfg.width] * cfg.depth
        + [2]
    )

    if cfg.model == "mlp":
        raw_network = MLPPINN(
            layers=layers,
        )

    elif cfg.model == "chebyshev":
        raw_network = ChebyPINN(
            layers=layers,
            degree=cfg.degree,
        )

    elif cfg.model == "legendre":
        raw_network = LegendrePINN(
            layers=layers,
            degree=cfg.degree,
        )
    
    elif cfg.model == "gaussian_rbf":
        raw_network = GaussianRBFPINN(
            layers=layers,
            basis_count=cfg.rbf_count,
            width_factor=cfg.rbf_width,
        )

    elif cfg.model == "bspline":
        raw_network = BSplinePINN(
            network=layers,
            grid_size=cfg.grid_size,
        )

    else:
        raise ValueError(
            f"Unknown model: {cfg.model}"
        )

    return HardConstrainedDisplacement(
        raw_network,
        geometry,
        bc_mode=cfg.bc_mode,
        feature_mode="cartesian",
    )


def relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float | None:
    valid = np.isfinite(prediction) & np.isfinite(truth)
    if not np.any(valid):
        return None
    denominator = np.linalg.norm(truth[valid])
    if denominator <= 1.0e-14:
        return None
    return float(np.linalg.norm(prediction[valid] - truth[valid]) / denominator)


def write_csv(path: Path, header: tuple[str, ...], values: np.ndarray) -> None:
    np.savetxt(path, values, delimiter=",", header=",".join(header),
               comments="", fmt="%.12e")


def load_fem_hole(path: Path | None) -> dict[float, np.ndarray]:
    if path is None:
        return {}
    data = np.loadtxt(path, comments="%", encoding="utf-8-sig", ndmin=2)
    if data.shape[1] != 7:
        raise ValueError("FEM hole file requires x,y,lambda,sxx,syy,sxy,vm")
    return {float(value): data[np.isclose(data[:, 2], value)]
            for value in np.unique(data[:, 2])}


def load_fem_tip(path: Path | None) -> dict[float, np.ndarray]:
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig") as source:
        header = next((line for line in source if line.startswith("% x")), None)
    if header is None:
        raise ValueError("FEM tip file has no '% x ...' header")
    labels = [float(value) for value in re.findall(
        r"@\s*lamda\s*=\s*([0-9.eE+-]+)", header)]
    data = np.loadtxt(path, comments="%", encoding="utf-8-sig", ndmin=2)
    if len(labels) != data.shape[1] - 2 or (data.shape[1] - 2) % 4:
        raise ValueError("FEM tip columns do not match lambda labels")
    output: dict[float, np.ndarray] = {}
    for index in range((data.shape[1] - 2) // 4):
        block = labels[4*index:4*index+4]
        if not np.allclose(block, block[0]):
            raise ValueError(f"inconsistent FEM tip group {index + 1}")
        output[block[0]] = np.column_stack(
            (data[:, 0], data[:, 1], data[:, 2+4*index:6+4*index])
        )
    return output


def matching(mapping: dict[float, np.ndarray], aspect: float) -> np.ndarray | None:
    return next((value for key, value in mapping.items()
                 if np.isclose(key, aspect, rtol=1.0e-8, atol=1.0e-12)), None)


def evaluate_field(
    model: nn.Module, points: np.ndarray, material: Material,
    device: torch.device, dtype: torch.dtype, chunk: int,
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(points), chunk):
        xy = torch.as_tensor(points[start:start+chunk], device=device, dtype=dtype)
        xy = xy.detach().requires_grad_(True)
        displacement, gradient = displacement_gradient(model, xy, create_graph=False)
        sxx, syy, sxy = normalized_stress(gradient, material.poisson)
        scale = material.stress_scale_pa
        sxx, syy, sxy = sxx*scale, syy*scale, sxy*scale
        vm = von_mises(sxx, syy, sxy)
        values = torch.stack((
            displacement[:, 0] * material.displacement_scale_m,
            displacement[:, 1] * material.displacement_scale_m,
            sxx, syy, sxy, vm,
        ), dim=1)
        outputs.append(values.detach().cpu().numpy())
    return np.vstack(outputs)


def save_fields(
    model: nn.Module, cfg: Config, geometry: Geometry, material: Material,
    output: Path, device: torch.device, dtype: torch.dtype,
) -> dict[str, float]:
    grid_x = np.linspace(-geometry.half_width, geometry.half_width, cfg.eval_grid)
    grid_y = np.linspace(-geometry.half_height, geometry.half_height, cfg.eval_grid)
    xx, yy = np.meshgrid(grid_x, grid_y)
    mask = (xx/geometry.hole_a)**2 + (yy/geometry.hole_b)**2 >= 1.0
    values = np.full((xx.size, 6), np.nan)
    points = np.column_stack((xx[mask], yy[mask]))
    values[mask.ravel()] = evaluate_field(
        model, points, material, device, dtype, cfg.eval_chunk
    )
    values = values.reshape((*xx.shape, 6))
    np.savez_compressed(
        output/"fields.npz", x_m=xx, y_m=yy, mask=mask,
        ux_m=values[..., 0], uy_m=values[..., 1],
        sxx_pa=values[..., 2], syy_pa=values[..., 3],
        sxy_pa=values[..., 4], von_mises_pa=values[..., 5],
    )

    theta, hole_xy = hole_coordinates(geometry, cfg.hole_points)
    hole_values = evaluate_field(
        model, hole_xy, material, device, dtype, cfg.eval_chunk
    )
    normal = -np.column_stack((
        np.cos(theta)/geometry.hole_a, np.sin(theta)/geometry.hole_b
    ))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    traction_x = normal[:, 0]*hole_values[:, 2] + normal[:, 1]*hole_values[:, 4]
    traction_y = normal[:, 0]*hole_values[:, 4] + normal[:, 1]*hole_values[:, 3]
    write_csv(
        output/"hole_stress.csv",
        ("theta_deg", "x_m", "y_m", "sxx_pa", "syy_pa", "sxy_pa",
         "von_mises_pa", "traction_x_pa", "traction_y_pa"),
        np.column_stack((np.degrees(theta), hole_xy, hole_values[:, 2:6],
                         traction_x, traction_y)),
    )

    distance = np.geomspace(1.0e-6, geometry.half_width-geometry.hole_a, 500)
    tip_xy = np.column_stack((geometry.hole_a+distance, np.zeros_like(distance)))
    tip_values = evaluate_field(
        model, tip_xy, material, device, dtype, cfg.eval_chunk
    )
    write_csv(
        output/"tip_path.csv",
        ("distance_from_right_tip_m", "x_m", "y_m", "sxx_pa", "syy_pa",
         "sxy_pa", "von_mises_pa"),
        np.column_stack((distance, tip_xy, tip_values[:, 2:6])),
    )

    # Essential-boundary verification.
    x = np.linspace(-geometry.half_width, geometry.half_width, 1001)
    boundary_xy = np.vstack((np.column_stack((x, np.ones_like(x)*geometry.half_height)),
                             np.column_stack((x, -np.ones_like(x)*geometry.half_height))))
    boundary = evaluate_field(
        model, boundary_xy, material, device, dtype, cfg.eval_chunk
    )[:, :2]
    target_uy = np.r_[np.ones(1001), -np.ones(1001)] * material.displacement_scale_m
    uy_error = boundary[:, 1] - target_uy
    if cfg.bc_mode == "clamped_top_bottom":
        essential = np.column_stack((boundary[:, 0], uy_error))
    else:
        essential = uy_error[:, None]
    return {
        "essential_boundary_max_error_m": float(np.max(np.abs(essential))),
        "essential_boundary_rms_error_m": float(np.sqrt(np.mean(essential**2))),
        "hole_max_traction_pa": float(np.max(np.hypot(traction_x, traction_y))),
        "hole_rms_traction_pa": float(np.sqrt(np.mean(traction_x**2+traction_y**2))),
        "dem_tip_syy_pa": float(tip_values[0, 3]),
        "dem_tip_vm_pa": float(tip_values[0, 5]),
    }


def compare_reference(
    model: nn.Module, cfg: Config, geometry: Geometry, material: Material,
    output: Path, device: torch.device, dtype: torch.dtype,
    fem_hole: dict[float, np.ndarray], fem_tip: dict[float, np.ndarray],
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {}
    hole = matching(fem_hole, cfg.aspect)
    if hole is not None:
        hole = hole[np.all(np.isfinite(hole), axis=1)]
        prediction = evaluate_field(
            model, hole[:, :2], material, device, dtype, cfg.eval_chunk
        )[:, 2:6]
        truth = hole[:, 3:7]
        theta = np.mod(np.degrees(np.arctan2(
            hole[:, 1]/geometry.hole_b, hole[:, 0]/geometry.hole_a
        )), 360.0)
        order = np.argsort(theta)
        write_csv(
            output/"hole_fem_comparison.csv",
            ("theta_deg", "x_m", "y_m", "fem_sxx_pa", "fem_syy_pa",
             "fem_sxy_pa", "fem_vm_pa", "dem_sxx_pa", "dem_syy_pa",
             "dem_sxy_pa", "dem_vm_pa"),
            np.column_stack((theta, hole[:, :2], truth, prediction))[order],
        )
        for index, name in enumerate(STRESS_NAMES):
            metrics[f"hole_relative_l2_{name}"] = relative_l2(prediction[:, index], truth[:, index])
        metrics["hole_fem_points"] = int(len(hole))

    tip = matching(fem_tip, cfg.aspect)
    if tip is not None:
        tip = tip[np.all(np.isfinite(tip), axis=1)]
        tip = tip[tip[:, 0] > geometry.hole_a]
        prediction = evaluate_field(
            model, tip[:, :2], material, device, dtype, cfg.eval_chunk
        )[:, 2:6]
        truth = tip[:, 2:6]
        distance = tip[:, 0] - geometry.hole_a
        order = np.argsort(distance)
        write_csv(
            output/"tip_fem_comparison.csv",
            ("distance_from_right_tip_m", "x_m", "y_m", "fem_sxx_pa",
             "fem_syy_pa", "fem_sxy_pa", "fem_vm_pa", "dem_sxx_pa",
             "dem_syy_pa", "dem_sxy_pa", "dem_vm_pa"),
            np.column_stack((distance, tip[:, :2], truth, prediction))[order],
        )
        for index, name in enumerate(STRESS_NAMES):
            metrics[f"tip_relative_l2_{name}"] = relative_l2(prediction[:, index], truth[:, index])
        metrics["tip_fem_points"] = int(len(tip))
    return metrics


def train(cfg: Config, fem_hole_path: Path | None, fem_tip_path: Path | None) -> None:
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/"config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable")
    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    seed_all(cfg.seed)
    geometry = Geometry(aspect=cfg.aspect)
    material = Material(young_pa=cfg.young_pa, poisson=cfg.poisson,
                        displacement_scale_m=cfg.displacement_m)
    model = build_model(cfg, geometry).to(device=device, dtype=dtype)
    number_of_parameters = parameter_count(model)
    network_layers = ( [2]+ [cfg.width] * cfg.depth + [2] )
    print("=" * 80)
    if cfg.model == "mlp":
        print("Network: tanh MLP")
        print(f"width: {cfg.width}")
        print(f"depth: {cfg.depth}")

    elif cfg.model == "chebyshev":
        print("Network: Chebyshev KAN")
        print(f"degree: {cfg.degree}")
        print(
            f"basis functions per edge: "
            f"{cfg.degree + 1}"
        )

    elif cfg.model == "legendre":
        print("Network: Legendre KAN")
        print(f"degree: {cfg.degree}")
        print(
            f"basis functions per edge: "
            f"{cfg.degree + 1}"
        )
    elif cfg.model == "gaussian_rbf":
        spacing = (
            2.0 / (cfg.rbf_count - 1)
        )
        sigma = (
            cfg.rbf_width * spacing
        )

        print("Network: Gaussian RBF KAN")
        print(f"basis count per edge: {cfg.rbf_count}")
        print(f"width factor: {cfg.rbf_width}")
        print(f"Gaussian sigma: {sigma}")

    elif cfg.model == "bspline":
        print("Network: J-PIKAN B-spline KAN")
        print(f"grid size: {cfg.grid_size}")
        print("spline order: 3")
        print(
            f"B-spline coefficients per edge: "
            f"{cfg.grid_size + 3}"
        )
    else:
        raise ValueError(
            f"Unknown model: {cfg.model}"
        )

    print(f"layers: {network_layers}")

    print(
        "parameters:",
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )

    print("=" * 80)

    points, weights = sample_domain(geometry, cfg.n_points, cfg.seed, cfg.y_power)
    b_points, b_normals, b_weights, b_masks = sample_natural_boundary(
        geometry, cfg.boundary_points, cfg.bc_mode
    )
    np.savez_compressed(output/"quadrature.npz", xy=points, weights=weights,
                        boundary_xy=b_points, boundary_normals=b_normals,
                        boundary_weights=b_weights, boundary_masks=b_masks)
    xy = torch.as_tensor(points, device=device, dtype=dtype)
    wt = torch.as_tensor(weights, device=device, dtype=dtype)
    bxy = torch.as_tensor(b_points, device=device, dtype=dtype)
    bnormal = torch.as_tensor(b_normals, device=device, dtype=dtype)
    bwt = torch.as_tensor(b_weights, device=device, dtype=dtype)
    bmask = torch.as_tensor(b_masks, device=device, dtype=dtype)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.adam_steps, 1), eta_min=1.0e-6
    )
    history: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def backward_loss() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total_energy = torch.zeros((), device=device, dtype=dtype)
        total_equilibrium = torch.zeros((), device=device, dtype=dtype)
        for chunk_xy, chunk_w in zip(xy.split(cfg.chunk_size), wt.split(cfg.chunk_size)):
            local_xy = chunk_xy.detach().requires_grad_(True)
            _, gradient = displacement_gradient(model, local_xy, create_graph=True)
            energy = (chunk_w * normalized_energy_density(
                gradient, material.poisson
            )).sum() / geometry.area
            equilibrium = torch.zeros((), device=device, dtype=dtype)
            if cfg.equilibrium_weight > 0.0:
                rx, ry = equilibrium_residual(local_xy, gradient, material.poisson)
                equilibrium = (chunk_w * (rx.square()+ry.square())).sum() / geometry.area
            (energy + cfg.equilibrium_weight*equilibrium).backward()
            total_energy += energy.detach()
            total_equilibrium += equilibrium.detach()

        traction = torch.zeros((), device=device, dtype=dtype)
        if cfg.traction_weight > 0.0:
            local_bxy = bxy.detach().requires_grad_(True)
            _, gradient = displacement_gradient(model, local_bxy, create_graph=True)
            sxx, syy, sxy = normalized_stress(gradient, material.poisson)
            tx = sxx*bnormal[:, 0] + sxy*bnormal[:, 1]
            ty = sxy*bnormal[:, 0] + syy*bnormal[:, 1]
            traction_vector = torch.stack((tx, ty), dim=1)*bmask
            traction = (bwt*traction_vector.square().sum(1)).sum()/bwt.sum()
            (cfg.traction_weight*traction).backward()
        total = total_energy + cfg.equilibrium_weight*total_equilibrium + cfg.traction_weight*traction.detach()
        return total, total_energy, total_equilibrium, traction.detach()

    def log(
        stage: str,
        step: int,
        values: tuple[torch.Tensor, ...],
        lr: float,
    ) -> None:
        total, energy, equilibrium, traction = values

        row = {
            "stage": stage,
            "step": step,
            "loss": float(total),
            "energy": float(energy),
            "equilibrium": float(equilibrium),
            "traction": float(traction),
            "learning_rate": lr,
            "wall_time_s": time.perf_counter() - started,
        }

        history.append(row)

        if cfg.model == "mlp":
            model_description = (
                f"MLP width={cfg.width}, "
                f"depth={cfg.depth}"
            )

        elif cfg.model == "chebyshev":
            model_description = (
                f"Chebyshev degree={cfg.degree}, "
                f"K={cfg.degree + 1}"
            )

        elif cfg.model == "legendre":
            model_description = (
                f"Legendre degree={cfg.degree}, "
                f"K={cfg.degree + 1}"
            )
        elif cfg.model == "gaussian_rbf":
            model_description = (
                f"Gaussian RBF KAN "
                f"K={cfg.rbf_count}, "
                f"width_factor={cfg.rbf_width:g}"
            )

        elif cfg.model == "bspline":
            model_description = (
                f"B-spline grid_size={cfg.grid_size}, "
                f"order=3, "
                f"basis_count={cfg.grid_size + 3}"
            )

        else:
            model_description = cfg.model

        print(
            f"{model_description} | "
            f"{stage.upper()} {step:6d} | "
            f"loss={float(total):.6e}, "
            f"E={float(energy):.6e}, "
            f"eq={float(equilibrium):.3e}, "
            f"tr={float(traction):.3e}, "
            f"lr={lr:.3e}",
            flush=True,
        )

    for step in range(1, cfg.adam_steps+1):
        optimizer.zero_grad(set_to_none=True)
        values = backward_loss()
        if not torch.isfinite(values[0]):
            raise FloatingPointError(f"non-finite loss at Adam step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step(); scheduler.step()
        if step == 1 or step % cfg.log_every == 0 or step == cfg.adam_steps:
            log("adam", step, values, optimizer.param_groups[0]["lr"])

    if cfg.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=0.8, max_iter=cfg.lbfgs_steps,
            max_eval=int(1.25*cfg.lbfgs_steps), history_size=75,
            tolerance_grad=1.0e-11, tolerance_change=1.0e-13,
            line_search_fn="strong_wolfe",
        )
        calls = 0
        def closure() -> torch.Tensor:
            nonlocal calls
            lbfgs.zero_grad(set_to_none=True)
            values = backward_loss(); calls += 1
            if calls == 1 or calls % cfg.log_every == 0:
                log("lbfgs", calls, values, 0.8)
            return values[0]
        lbfgs.step(closure)

    synchronize(device)
    elapsed = time.perf_counter()-started
    with (output/"history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "stage", "step", "loss", "energy", "equilibrium", "traction",
            "learning_rate", "wall_time_s",
        ))
        writer.writeheader(); writer.writerows(history)
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, output/"model.pt")

    diagnostics = save_fields(model, cfg, geometry, material, output, device, dtype)
    diagnostics.update(compare_reference(
        model, cfg, geometry, material, output, device, dtype,
        load_fem_hole(fem_hole_path), load_fem_tip(fem_tip_path),
    ))
    metrics = {
        "config": asdict(cfg), "parameters": parameter_count(model),
        "training_time_s": elapsed, "quadrature_points": int(len(points)),
        "quadrature_weight_sum_m2": float(weights.sum()),
        "exact_area_m2": geometry.area,
        "peak_cuda_memory_mib": (
            float(torch.cuda.max_memory_allocated(device)/2**20)
            if device.type == "cuda" else 0.0
        ),
        **diagnostics,
    }
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Completed {output}", flush=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model",choices=("mlp","chebyshev","legendre", "gaussian_rbf","bspline",), default="chebyshev",)
    parser.add_argument("--degree",type=int, default=4,)
    parser.add_argument("--grid-size",type=int,default=5,help="Number of B-spline grid intervals",)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--aspect", type=float, default=1.0)
    parser.add_argument("--bc-mode", choices=("clamped_top_bottom", "symmetric_uniaxial"),
                        default="clamped_top_bottom")
    parser.add_argument("--feature-mode", choices=("auto", "cartesian", "hole_aware", "symmetric_hole"),
                        default="auto")
    parser.add_argument("--young-pa", type=float, default=1.0e6)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--displacement-m", type=float, default=1.0e-3)
    parser.add_argument("--n-points", type=int, default=20000)
    parser.add_argument("--boundary-points", type=int, default=1024)
    parser.add_argument("--y-power", type=float, default=2.0)
    parser.add_argument("--adam-steps", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--equilibrium-weight", type=float, default=0.0,help="纯DEM设置为0")
    parser.add_argument("--traction-weight", type=float, default=0.0,help="纯DEM设置为0")
    parser.add_argument("--rbf-count",type=int,default=5,help="Number of Gaussian RBFs on each KAN edge",)
    parser.add_argument("--rbf-width", type=float, default=1.5)
    parser.add_argument("--bspline-degree", type=int, default=3)
    parser.add_argument("--laguerre-alpha", type=float, default=0.0)
    parser.add_argument("--wavelet-type", choices=("dog", "mexican_hat", "morlet"), default="dog")
    parser.add_argument("--wavelet-width", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--eval-grid", type=int, default=251)
    parser.add_argument("--eval-chunk", type=int, default=2048)
    parser.add_argument("--hole-points", type=int, default=2048)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--fem-hole", type=Path, default=None)
    parser.add_argument("--fem-tip", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if not (0.0 < args.aspect <= 1.0):
        raise ValueError("aspect must lie in (0,1]")

    if args.model == "chebyshev":
        if args.degree < 0:
            raise ValueError(
                "Chebyshev degree must be nonnegative"
            )
    elif args.model == "gaussian_rbf":
        basis = "gaussian_rbf"
        basis_count = args.rbf_count

        case_name = (
            f"gaussian_rbf_k{args.rbf_count}"
            f"_width{args.rbf_width:g}"
        )
    elif args.model == "bspline":
        if args.grid_size < 1:
            raise ValueError(
                "B-spline grid size must be at least 1"
            )

    if args.width < 1 or args.depth < 1:
        raise ValueError(
            "width和depth必须为正整数"
        )
    if not (-1.0 < args.poisson < 0.5):
        raise ValueError("plane-stress Poisson ratio must lie in (-1,0.5)")

    project_root = Path(__file__).resolve().parent

    if args.model == "mlp":
        basis = "mlp"
        basis_count = 0

        case_name = (
            f"mlp_width{args.width}"
            f"_depth{args.depth}"
        )

    elif args.model == "chebyshev":
        basis = "chebyshev"
        basis_count = args.degree + 1

        case_name = (
            f"chebyshev_degree{args.degree}"
        )

    elif args.model == "legendre":
        basis = "legendre"
        basis_count = args.degree + 1

        case_name = (
            f"legendre_degree{args.degree}"
        )

    elif args.model == "bspline":
        basis = "bspline"

        spline_order = 3
        basis_count = (
            args.grid_size + spline_order
        )

        case_name = (
            f"bspline_grid{args.grid_size}"
            f"_order{spline_order}"
        )

    if args.output is None:
        output = (
            project_root
            / "results"
            / f"aspect_{args.aspect:g}"
            / case_name
        )
    else:
        output = args.output.expanduser().resolve()

    config_values = vars(args).copy()

    config_values.pop("fem_hole")
    config_values.pop("fem_tip")

    config_values["basis"] = basis
    config_values["basis_count"] = basis_count
    config_values["output"] = str(output)

    cfg = Config(**config_values)

    train(
        cfg,
        args.fem_hole,
        args.fem_tip,
    )


if __name__ == "__main__":
    main()

