#!/usr/bin/env python3
"""Deep-energy solver for a quarter plate with a circular hole.

Only fixed triangular Gaussian quadrature is implemented.  The four KANs use
the same layer widths and the same number of basis coefficients per edge.
Their edge maps contain no residual/base branch and no layer bias.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import griddata
from scipy.spatial import Delaunay
from torch import nn

from KAN_NN import NETWORK_NAMES, build_network, parameter_count


@dataclass
class Config:
    model: str
    output: str
    device: str
    dtype: str
    seed: int
    width: int
    depth: int
    basis_count: int
    bspline_degree: int
    rbf_width: float
    young: float
    poisson: float
    plate_width: float
    plate_height: float
    hole_radius: float
    macro_strain: float
    quad_nx: int
    quad_ny: int
    quad_arc_points: int
    adam_steps: int
    lbfgs_steps: int
    learning_rate: float
    lbfgs_learning_rate: float
    chunk: int
    grid_size: int
    monitor_stride: int
    log_every: int
    reference_npz: str
    overwrite: bool


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False


def torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def derivative(value: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        value, xy, grad_outputs=torch.ones_like(value), create_graph=True,
        retain_graph=True)[0]


class DisplacementModel(nn.Module):
    """Network plus exact essential-boundary transformation."""

    def __init__(self, cfg: Config, dtype: torch.dtype) -> None:
        super().__init__()
        self.cfg = cfg
        kan_layers = [2] + [cfg.width] * cfg.depth + [2]
        self.network = build_network(
            cfg.model, kan_layers, cfg.basis_count, cfg.bspline_degree,
            cfg.rbf_width, dtype)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        xi = xy[:, 0:1] / cfg.plate_width
        eta = xy[:, 1:2] / cfg.plate_height
        raw = self.network(torch.cat((2.0 * xi - 1.0,
                                      2.0 * eta - 1.0), dim=1))
        scale = cfg.macro_strain * cfg.plate_height
        # u1=0 at x=0; u2=0 at y=0; u2=eps*h at y=h.
        u1 = scale * xi * raw[:, 0:1]
        u2 = (cfg.macro_strain * xy[:, 1:2] +
              scale * eta * (1.0 - eta) * raw[:, 1:2])
        return torch.cat((u1, u2), dim=1)


def constitutive_fields(model: DisplacementModel, xy: torch.Tensor,
                        cfg: Config) -> dict[str, torch.Tensor]:
    displacement = model(xy)
    grad_u1 = derivative(displacement[:, 0:1], xy)
    grad_u2 = derivative(displacement[:, 1:2], xy)
    e11 = grad_u1[:, 0:1]
    e22 = grad_u2[:, 1:2]
    e12 = 0.5 * (grad_u1[:, 1:2] + grad_u2[:, 0:1])
    factor = cfg.young / (1.0 - cfg.poisson**2)
    s11 = factor * (e11 + cfg.poisson * e22)
    s22 = factor * (cfg.poisson * e11 + e22)
    s12 = cfg.young / (1.0 + cfg.poisson) * e12
    energy = 0.5 * (s11 * e11 + s22 * e22 + 2.0 * s12 * e12)
    return {"u1": displacement[:, 0:1], "u2": displacement[:, 1:2],
            "e11": e11, "e22": e22, "e12": e12,
            "s11": s11, "s22": s22, "s12": s12,
            "energy": energy}


def build_quarter_hole_mesh(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Delaunay mesh whose curved boundary is resolved by fixed arc nodes."""
    x = np.linspace(0.0, cfg.plate_width, cfg.quad_nx)
    y = np.linspace(0.0, cfg.plate_height, cfg.quad_ny)
    xx, yy = np.meshgrid(x, y)
    keep = xx * xx + yy * yy >= cfg.hole_radius**2 - 1.0e-14
    background = np.column_stack((xx[keep], yy[keep]))
    theta = np.linspace(0.0, 0.5 * np.pi, cfg.quad_arc_points)
    arc = np.column_stack((cfg.hole_radius * np.cos(theta),
                           cfg.hole_radius * np.sin(theta)))
    nodes = np.unique(np.round(np.vstack((background, arc)), 14), axis=0)
    triangles = Delaunay(nodes).simplices
    centroids = nodes[triangles].mean(axis=1)
    inside_box = ((centroids[:, 0] >= 0.0) &
                  (centroids[:, 0] <= cfg.plate_width) &
                  (centroids[:, 1] >= 0.0) &
                  (centroids[:, 1] <= cfg.plate_height))
    outside_hole = np.sum(centroids**2, axis=1) >= cfg.hole_radius**2
    triangles = triangles[inside_box & outside_hole]
    vertices = nodes[triangles]
    signed = ((vertices[:, 1, 0] - vertices[:, 0, 0]) *
              (vertices[:, 2, 1] - vertices[:, 0, 1]) -
              (vertices[:, 1, 1] - vertices[:, 0, 1]) *
              (vertices[:, 2, 0] - vertices[:, 0, 0]))
    return nodes, triangles[np.abs(signed) > 1.0e-15]


def dunavant_degree5() -> tuple[np.ndarray, np.ndarray]:
    """Seven-point triangle rule, exact for polynomials through degree five."""
    barycentric = [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]
    weights = [0.225]
    a1, b1, w1 = 0.059715871789770, 0.470142064105115, 0.132394152788506
    a2, b2, w2 = 0.797426985353087, 0.101286507323456, 0.125939180544827
    barycentric.extend([[a1, b1, b1], [b1, a1, b1], [b1, b1, a1]])
    barycentric.extend([[a2, b2, b2], [b2, a2, b2], [b2, b2, a2]])
    weights.extend([w1] * 3 + [w2] * 3)
    return np.asarray(barycentric), np.asarray(weights)


def build_gaussian_quadrature(cfg: Config, device: torch.device,
                              dtype: torch.dtype) -> tuple[torch.Tensor,
                                                           torch.Tensor, dict]:
    nodes, triangles = build_quarter_hole_mesh(cfg)
    vertices = nodes[triangles]
    edge1 = vertices[:, 1] - vertices[:, 0]
    edge2 = vertices[:, 2] - vertices[:, 0]
    areas = 0.5 * np.abs(edge1[:, 0] * edge2[:, 1] -
                         edge1[:, 1] * edge2[:, 0])
    barycentric, rule_weights = dunavant_degree5()
    points = np.einsum("qv,tvd->tqd", barycentric, vertices).reshape(-1, 2)
    weights = (areas[:, None] * rule_weights[None, :]).reshape(-1, 1)
    exact_area = (cfg.plate_width * cfg.plate_height -
                  0.25 * np.pi * cfg.hole_radius**2)
    metadata = {
        "rule": "Dunavant degree-5, 7 points per triangle",
        "nodes": int(nodes.shape[0]),
        "triangles": int(triangles.shape[0]),
        "points": int(points.shape[0]),
        "integrated_area": float(weights.sum()),
        "exact_area": float(exact_area),
        "area_relative_error": float(abs(weights.sum() - exact_area) / exact_area),
    }
    return (torch.as_tensor(points, dtype=dtype, device=device),
            torch.as_tensor(weights, dtype=dtype, device=device), metadata)


def normalized_energy(model: DisplacementModel, points: torch.Tensor,
                      weights: torch.Tensor, cfg: Config, chunk: int,
                      backward: bool) -> torch.Tensor:
    area = (cfg.plate_width * cfg.plate_height -
            0.25 * np.pi * cfg.hole_radius**2)
    scale = cfg.young * cfg.macro_strain**2 * area
    total = torch.zeros((), dtype=points.dtype, device=points.device)
    for start in range(0, points.shape[0], chunk):
        stop = min(start + chunk, points.shape[0])
        xy = points[start:stop].detach().clone().requires_grad_(True)
        fields = constitutive_fields(model, xy, cfg)
        part = torch.sum(weights[start:stop] * fields["energy"]) / scale
        if backward:
            part.backward()
        total = total + part.detach()
    return total


FIELD_NAMES = ("u1", "u2", "e11", "e22", "e12", "s11", "s22", "s12")


def predict_points(model: DisplacementModel, points: np.ndarray, cfg: Config,
                   device: torch.device, dtype: torch.dtype,
                   chunk: int) -> dict[str, np.ndarray]:
    stores = {name: [] for name in FIELD_NAMES}
    for start in range(0, points.shape[0], chunk):
        xy = torch.as_tensor(points[start:start + chunk], dtype=dtype,
                             device=device).requires_grad_(True)
        fields = constitutive_fields(model, xy, cfg)
        for name in FIELD_NAMES:
            stores[name].append(fields[name].detach().cpu().numpy().ravel())
    return {name: np.concatenate(values) for name, values in stores.items()}


def reference_on_points(reference: np.lib.npyio.NpzFile,
                        query: np.ndarray) -> dict[str, np.ndarray]:
    source_points = np.column_stack((np.asarray(reference["x"]).ravel(),
                                     np.asarray(reference["y"]).ravel()))
    result = {}
    for name in FIELD_NAMES:
        source = np.asarray(reference[name]).ravel()
        valid = np.isfinite(source) & np.isfinite(source_points).all(axis=1)
        result[name] = griddata(source_points[valid], source[valid], query,
                                method="linear")
    return result


def relative_l2(predicted: np.ndarray, reference: np.ndarray) -> float:
    valid = np.isfinite(predicted) & np.isfinite(reference)
    return float(np.linalg.norm(predicted[valid] - reference[valid]) /
                 max(np.linalg.norm(reference[valid]), 1.0e-30))


def make_monitor(reference: np.lib.npyio.NpzFile, stride: int
                 ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = np.asarray(reference["x"])[::stride, ::stride]
    y = np.asarray(reference["y"])[::stride, ::stride]
    if "mask" in reference.files:
        mask = np.asarray(reference["mask"], dtype=bool)[::stride, ::stride]
    else:
        mask = np.isfinite(np.asarray(reference["u1"])[::stride, ::stride])
    points = np.column_stack((x[mask], y[mask]))
    values = {name: np.asarray(reference[name])[::stride, ::stride][mask]
              for name in FIELD_NAMES}
    return points, values


def monitor_errors(model: DisplacementModel, monitor: tuple[np.ndarray, dict],
                   cfg: Config, device: torch.device, dtype: torch.dtype,
                   chunk: int) -> dict[str, float]:
    points, reference = monitor
    predicted = predict_points(model, points, cfg, device, dtype, chunk)
    return {f"relative_l2_{name}": relative_l2(predicted[name], reference[name])
            for name in FIELD_NAMES}


def evaluate_grid(model: DisplacementModel, cfg: Config, device: torch.device,
                  dtype: torch.dtype, chunk: int,
                  reference: np.lib.npyio.NpzFile | None
                  ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    axis_x = np.linspace(0.0, cfg.plate_width, cfg.grid_size)
    axis_y = np.linspace(0.0, cfg.plate_height, cfg.grid_size)
    xx, yy = np.meshgrid(axis_x, axis_y)
    mask = xx * xx + yy * yy >= cfg.hole_radius**2
    query = np.column_stack((xx[mask], yy[mask]))
    predicted = predict_points(model, query, cfg, device, dtype, chunk)
    fields: dict[str, np.ndarray] = {"x": xx, "y": yy, "mask": mask}
    for name in FIELD_NAMES:
        array = np.full(xx.shape, np.nan)
        array[mask] = predicted[name]
        fields[name] = array
    metrics: dict[str, float] = {}
    if reference is not None:
        reference_values = reference_on_points(reference, query)
        for name in FIELD_NAMES:
            array = np.full(xx.shape, np.nan)
            array[mask] = reference_values[name]
            fields[f"reference_{name}"] = array
            scale = max(np.nanmax(np.abs(array)), 1.0e-30)
            fields[f"normalized_signed_error_{name}"] = (
                100.0 * (fields[name] - array) / scale)
            metrics[f"relative_l2_{name}"] = relative_l2(
                predicted[name], reference_values[name])
    return fields, metrics


def evaluate_hole(model: DisplacementModel, cfg: Config, device: torch.device,
                  dtype: torch.dtype, chunk: int,
                  reference: np.lib.npyio.NpzFile | None,
                  count: int = 1441) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    theta = np.linspace(0.0, 0.5 * np.pi, count)
    points = np.column_stack((cfg.hole_radius * np.cos(theta),
                              cfg.hole_radius * np.sin(theta)))
    predicted = predict_points(model, points, cfg, device, dtype, chunk)
    profile = {"theta": theta, "x": points[:, 0], "y": points[:, 1],
               **predicted}
    nx, ny = -np.cos(theta), -np.sin(theta)
    profile["traction_x"] = predicted["s11"] * nx + predicted["s12"] * ny
    profile["traction_y"] = predicted["s12"] * nx + predicted["s22"] * ny
    metrics: dict[str, float] = {
        "hole_traction_rms": float(np.sqrt(np.mean(
            profile["traction_x"]**2 + profile["traction_y"]**2)))
    }
    if reference is not None:
        if all(f"hole_{name}" in reference.files for name in ("x", "y")):
            source_theta = np.unwrap(np.arctan2(reference["hole_y"],
                                                reference["hole_x"]))
            for name in ("s11", "s22", "s12"):
                ref_value = np.interp(theta, source_theta,
                                      np.asarray(reference[f"hole_{name}"]))
                profile[f"reference_{name}"] = ref_value
                metrics[f"hole_relative_l2_{name}"] = relative_l2(
                    predicted[name], ref_value)
        else:
            ref_values = reference_on_points(reference, points)
            for name in ("s11", "s22", "s12"):
                profile[f"reference_{name}"] = ref_values[name]
                metrics[f"hole_relative_l2_{name}"] = relative_l2(
                    predicted[name], ref_values[name])
    return profile, metrics


def write_history(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=NETWORK_NAMES, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--basis-count", type=int, default=6)
    parser.add_argument("--bspline-degree", type=int, default=3)
    parser.add_argument("--rbf-width", type=float, default=1.5)
    parser.add_argument("--young", type=float, default=210000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--plate-width", type=float, default=1.0)
    parser.add_argument("--plate-height", type=float, default=1.0)
    parser.add_argument("--hole-radius", type=float, default=0.2)
    parser.add_argument("--macro-strain", type=float, default=1.0e-3)
    parser.add_argument("--quad-nx", type=int, default=39)
    parser.add_argument("--quad-ny", type=int, default=39)
    parser.add_argument("--quad-arc-points", type=int, default=161)
    parser.add_argument("--adam-steps", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--lbfgs-learning-rate", type=float, default=0.8)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--grid-size", type=int, default=301)
    parser.add_argument("--monitor-stride", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--reference-npz", default="reference/comsol_reference.npz")
    parser.add_argument("--overwrite", action="store_true")
    cfg = Config(**vars(parser.parse_args()))

    if cfg.basis_count < 2:
        raise ValueError("basis-count must be at least two")
    if cfg.basis_count <= cfg.bspline_degree:
        raise ValueError("basis-count must exceed bspline-degree")
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is unavailable")
    dtype = torch_dtype(cfg.dtype)
    seed_all(cfg.seed)

    output = Path(cfg.output)
    if output.exists() and any(output.iterdir()):
        if not cfg.overwrite:
            raise FileExistsError(f"{output} is not empty; add --overwrite")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2),
                                         encoding="utf-8")

    reference_path = Path(cfg.reference_npz)
    reference = np.load(reference_path) if reference_path.exists() else None
    monitor = (make_monitor(reference, cfg.monitor_stride)
               if reference is not None else None)
    model = DisplacementModel(cfg, dtype).to(device=device, dtype=dtype)
    trainable = parameter_count(model)
    print(f"Model: {cfg.model}; layers={model.network.layers_config}; "
          f"parameters={trainable:,}", flush=True)
    print("KAN rule: basis expansion only; no base branch and no layer bias",
          flush=True)

    points, weights, quadrature = build_gaussian_quadrature(cfg, device, dtype)
    print(json.dumps(quadrature, indent=2), flush=True)
    (output / "quadrature.json").write_text(json.dumps(quadrature, indent=2),
                                             encoding="utf-8")

    history: list[dict] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    def record(stage: str, step: int, energy: float) -> None:
        row: dict[str, float | int | str] = {
            "stage": stage, "optimizer_evaluation": step,
            "normalized_energy": energy,
            "wall_time_s": time.perf_counter() - started}
        if monitor is not None:
            row.update(monitor_errors(model, monitor, cfg, device, dtype,
                                      cfg.chunk))
        history.append(row)
        print(f"{stage:6s} {step:6d}: energy={energy:.8e}", flush=True)

    adam = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam, T_max=max(cfg.adam_steps, 1), eta_min=0.05 * cfg.learning_rate)
    for step in range(1, cfg.adam_steps + 1):
        adam.zero_grad(set_to_none=True)
        energy = normalized_energy(model, points, weights, cfg, cfg.chunk, True)
        if not torch.isfinite(energy):
            raise FloatingPointError(f"non-finite energy at Adam step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        adam.step()
        scheduler.step()
        if step == 1 or step % cfg.log_every == 0 or step == cfg.adam_steps:
            record("adam", step, float(energy.cpu()))
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)},
               output / "model_after_adam.pt")

    if cfg.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=cfg.lbfgs_learning_rate,
            max_iter=cfg.lbfgs_steps,
            max_eval=int(1.25 * cfg.lbfgs_steps), history_size=50,
            tolerance_grad=1.0e-10, tolerance_change=1.0e-12,
            line_search_fn="strong_wolfe")
        calls = 0

        def closure() -> torch.Tensor:
            nonlocal calls
            lbfgs.zero_grad(set_to_none=True)
            value = normalized_energy(model, points, weights, cfg,
                                      cfg.chunk, True)
            calls += 1
            if calls == 1 or calls % cfg.log_every == 0:
                record("lbfgs", calls, float(value.cpu()))
            return value

        print("Starting L-BFGS", flush=True)
        lbfgs.step(closure)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    final_energy = float(normalized_energy(
        model, points, weights, cfg, cfg.chunk, False).cpu())
    fields, full_metrics = evaluate_grid(model, cfg, device, dtype, cfg.chunk,
                                         reference)
    hole, hole_metrics = evaluate_hole(model, cfg, device, dtype, cfg.chunk,
                                       reference)
    metrics = {
        "model": cfg.model,
        "layers": list(model.network.layers_config),
        "parameters": trainable,
        "training_time_s": elapsed,
        "peak_gpu_memory_mb": (float(torch.cuda.max_memory_allocated(device)) /
                               1024.0**2 if device.type == "cuda" else 0.0),
        "final_normalized_energy": final_energy,
        "quadrature": quadrature,
        "hard_constraints": True,
        "kan_base_branch": False,
        "kan_layer_bias": False,
        **full_metrics,
        **hole_metrics,
    }
    np.savez_compressed(output / "fields.npz", **fields)
    np.savez_compressed(output / "hole_profile.npz", **hole)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg)},
               output / "model.pt")
    write_history(output / "history.csv", history)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                          encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
