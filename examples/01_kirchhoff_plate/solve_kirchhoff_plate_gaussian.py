#!/usr/bin/env python3
"""Five-network hard-constrained DEM benchmark for a Kirchhoff square plate.

Only input coordinates are normalized: X=2*x/a-1, Y=2*y/a-1.
The network outputs physical deflection w on [0,a]^2; no output scaling
by 100*D/(q0*a**4) is applied. All derivatives are taken with respect to
physical coordinates, so autograd includes the factors 2/a automatically.
The physical potential energy is U-W, with bending rigidity D and load q0.
For file-key compatibility, legacy names v, v_xx, m_xx, etc. now denote
physical w, w_xx, M_xx, etc.; files carry explicit convention metadata.

The zero normal-moment condition is natural.  The training integral uses a
fixed Dunavant degree-5 Gaussian rule on a uniform triangular subdivision;
the validation samples remain independent Latin-hypercube points. Four KANs share exactly the
same graph and coefficient count.  The tanh MLP width is selected to match
their trainable-parameter count as closely as possible without exceeding it.
FEM/reference data are never used for optimization or early stopping.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import qmc
import torch
from torch import nn

from KAN_NN import MODEL_NAMES, build_network, matched_mlp_width, parameter_count


DISPLAY_NAMES = {
    "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF-KAN",
    "bspline": "B-spline KAN",
    "mlp": "Tanh MLP",
}


@dataclass(frozen=True)
class ReferenceFields:
    v: np.ndarray
    v_xx: np.ndarray
    v_yy: np.ndarray
    v_xy: np.ndarray
    m_xx: np.ndarray
    m_yy: np.ndarray
    m_xy: np.ndarray


class HardConstrainedPlate(nn.Module):
    """Network wrapped by the exact S-S-S-S displacement transformation."""

    def __init__(self, network: nn.Module, side_length: float = 1.0,
                 rigidity: float = 1.0, load: float = 1.0) -> None:
        super().__init__()
        self.network = network
        self.side_length = side_length
        self.rigidity = rigidity
        self.load = load

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        xy = xy.reshape(-1, 2)
        unit_xy = xy / self.side_length
        xi = unit_xy[:, 0:1]
        eta = unit_xy[:, 1:2]
        boundary_factor = 16.0 * xi * (1.0 - xi) * eta * (1.0 - eta)
        return boundary_factor * self.network(2.0 * unit_xy - 1.0)


def set_seed(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def lhs_points(count: int, seed: int) -> np.ndarray:
    return qmc.LatinHypercube(d=2, seed=seed).random(count).astype(np.float64)


def gaussian_triangle_quadrature(
    cells_per_side: int,
    side_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Degree-5 Dunavant Gaussian quadrature on a uniform triangular mesh.

    The square is split into two triangles per Cartesian cell. Returned
    weights are physical area weights and therefore sum to ``side_length**2``.
    The seven-point rule is represented with barycentric coordinates; its
    normalized weights sum to one for each triangle.
    """
    if cells_per_side < 1:
        raise ValueError("cells_per_side must be positive")

    # Degree-5 Dunavant rule. These weights sum to one because they are
    # normalized by the physical triangle area in the assembly below.
    rule = (
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.225000000000000),
        (0.059715871789770, 0.470142064105115,
         0.470142064105115, 0.132394152788506),
        (0.470142064105115, 0.059715871789770,
         0.470142064105115, 0.132394152788506),
        (0.470142064105115, 0.470142064105115,
         0.059715871789770, 0.132394152788506),
        (0.797426985353087, 0.101286507323456,
         0.101286507323456, 0.125939180544827),
        (0.101286507323456, 0.797426985353087,
         0.101286507323456, 0.125939180544827),
        (0.101286507323456, 0.101286507323456,
         0.797426985353087, 0.125939180544827),
    )

    h = side_length / cells_per_side
    points: list[tuple[float, float]] = []
    weights: list[float] = []

    for i in range(cells_per_side):
        for j in range(cells_per_side):
            p00 = np.array([i * h, j * h], dtype=np.float64)
            p10 = np.array([(i + 1) * h, j * h], dtype=np.float64)
            p01 = np.array([i * h, (j + 1) * h], dtype=np.float64)
            p11 = np.array([(i + 1) * h, (j + 1) * h], dtype=np.float64)

            for a, b, c in ((p00, p10, p01), (p10, p11, p01)):
                ab = b - a
                ac = c - a
                area = 0.5 * abs(ab[0] * ac[1] - ab[1] * ac[0])
                for l1, l2, l3, normalized_weight in rule:
                    point = l1 * a + l2 * b + l3 * c
                    points.append((float(point[0]), float(point[1])))
                    weights.append(area * normalized_weight)

    points_array = np.asarray(points, dtype=np.float64)
    weights_array = np.asarray(weights, dtype=np.float64)
    expected_area = side_length ** 2
    if not np.isclose(weights_array.sum(), expected_area,
                      rtol=1.0e-12, atol=1.0e-14):
        raise RuntimeError(
            f"Gaussian triangle weights sum to {weights_array.sum()}, "
            f"expected {expected_area}")
    return points_array, weights_array


def boundary_points(count_per_edge: int) -> np.ndarray:
    t = (np.arange(count_per_edge, dtype=np.float64) + 0.5) / count_per_edge
    zero = np.zeros_like(t)
    one = np.ones_like(t)
    return np.concatenate((
        np.column_stack((zero, t)), np.column_stack((one, t)),
        np.column_stack((t, zero)), np.column_stack((t, one)),
    ))


def navier_fields(x: np.ndarray, y: np.ndarray, nu: float,
                  terms: int, side_length: float = 1.0,
                  rigidity: float = 1.0, load: float = 1.0) -> ReferenceFields:
    """Navier series and its analytical second derivatives.

    ``terms`` is the number of odd indices retained in each direction.
    Inputs and all returned fields are physical quantities.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    v = np.zeros_like(x)
    v_xx = np.zeros_like(x)
    v_yy = np.zeros_like(x)
    v_xy = np.zeros_like(x)
    for m in range(1, 2 * terms, 2):
        mx = np.pi * m / side_length
        sin_x = np.sin(mx * x)
        cos_x = np.cos(mx * x)
        for n in range(1, 2 * terms, 2):
            ny = np.pi * n / side_length
            coefficient = 16.0 * load * side_length**4 / rigidity / (
                np.pi**6 * m * n * (m * m + n * n) ** 2)
            sin_y = np.sin(ny * y)
            cos_y = np.cos(ny * y)
            mode = coefficient * sin_x * sin_y
            v += mode
            v_xx -= mx * mx * mode
            v_yy -= ny * ny * mode
            v_xy += mx * ny * coefficient * cos_x * cos_y
    m_xx = -rigidity * (v_xx + nu * v_yy)
    m_yy = -rigidity * (v_yy + nu * v_xx)
    m_xy = -rigidity * (1.0 - nu) * v_xy
    return ReferenceFields(v, v_xx, v_yy, v_xy, m_xx, m_yy, m_xy)


def differential_fields(model: nn.Module, xy: torch.Tensor,
                        create_graph: bool) -> dict[str, torch.Tensor]:
    """Evaluate physical deflection and physical-coordinate curvatures."""
    if not xy.requires_grad:
        raise ValueError("xy must require gradients")
    v = model(xy)
    first = torch.autograd.grad(
        v, xy, grad_outputs=torch.ones_like(v), create_graph=True,
        retain_graph=True)[0]
    derivative_x = torch.autograd.grad(
        first[:, 0:1], xy, grad_outputs=torch.ones_like(first[:, 0:1]),
        create_graph=create_graph, retain_graph=True)[0]
    derivative_y = torch.autograd.grad(
        first[:, 1:2], xy, grad_outputs=torch.ones_like(first[:, 1:2]),
        create_graph=create_graph, retain_graph=create_graph)[0]
    v_xx = derivative_x[:, 0:1]
    # Averaging the two AD paths makes the reported mixed derivative symmetric.
    v_xy = 0.5 * (derivative_x[:, 1:2] + derivative_y[:, 0:1])
    v_yy = derivative_y[:, 1:2]
    return {"v": v, "v_xx": v_xx, "v_yy": v_yy, "v_xy": v_xy}


def energy_terms(model: nn.Module, xy: torch.Tensor,
                 weights: torch.Tensor,
                 nu: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fields = differential_fields(model, xy, create_graph=True)
    v_xx, v_yy, v_xy = fields["v_xx"], fields["v_yy"], fields["v_xy"]
    density = (
        v_xx.square() + v_yy.square() + 2.0 * nu * v_xx * v_yy
        + 2.0 * (1.0 - nu) * v_xy.square()) * (0.5 * model.rigidity)
    weights = weights.reshape(-1, 1)
    internal = (density * weights).sum()
    external = model.load * (fields["v"] * weights).sum()
    return internal, external, internal - external


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.linalg.norm(reference.ravel())
    if denominator == 0.0:
        return float("nan")
    return float(np.linalg.norm((prediction - reference).ravel()) / denominator)


def aggregate_relative_l2(predictions: Iterable[np.ndarray],
                          references: Iterable[np.ndarray],
                          weights: Iterable[float] | None = None) -> float:
    predictions = tuple(predictions)
    references = tuple(references)
    if weights is None:
        weights = (1.0,) * len(predictions)
    numerator = 0.0
    denominator = 0.0
    for prediction, reference, weight in zip(predictions, references, weights):
        numerator += float(weight) * float(np.sum((prediction - reference) ** 2))
        denominator += float(weight) * float(np.sum(reference ** 2))
    return math.sqrt(numerator / denominator)


def evaluate_fields(model: nn.Module, points: np.ndarray, nu: float,
                    dtype: torch.dtype, device: torch.device,
                    batch_size: int) -> dict[str, np.ndarray]:
    model.eval()
    output = {key: [] for key in
              ("v", "v_xx", "v_yy", "v_xy", "m_xx", "m_yy", "m_xy")}
    for start in range(0, len(points), batch_size):
        xy = torch.as_tensor(points[start:start + batch_size], dtype=dtype,
                             device=device).requires_grad_(True)
        fields = differential_fields(model, xy, create_graph=False)
        v_xx, v_yy, v_xy = fields["v_xx"], fields["v_yy"], fields["v_xy"]
        fields["m_xx"] = -model.rigidity * (v_xx + nu * v_yy)
        fields["m_yy"] = -model.rigidity * (v_yy + nu * v_xx)
        fields["m_xy"] = -model.rigidity * (1.0 - nu) * v_xy
        for key in output:
            output[key].append(fields[key].detach().cpu().numpy().ravel())
        del xy, fields
    return {key: np.concatenate(value) for key, value in output.items()}


def evaluate_energy(model: nn.Module, points: np.ndarray, nu: float,
                    dtype: torch.dtype, device: torch.device,
                    batch_size: int,
                    weights: np.ndarray | None = None
                    ) -> tuple[float, float, float]:
    fields = evaluate_fields(model, points, nu, dtype, device, batch_size)
    density = (
        fields["v_xx"] ** 2 + fields["v_yy"] ** 2
        + 2.0 * nu * fields["v_xx"] * fields["v_yy"]
        + 2.0 * (1.0 - nu) * fields["v_xy"] ** 2) * (0.5 * model.rigidity)
    if weights is None:
        internal = float(np.mean(density)) * model.side_length**2
        external = model.load * float(np.mean(fields["v"])) * model.side_length**2
    else:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        internal = float(np.sum(density * weights))
        external = model.load * float(np.sum(fields["v"] * weights))
    return internal, external, internal - external


def errors_from_fields(fields: dict[str, np.ndarray],
                       reference: ReferenceFields) -> dict[str, float]:
    errors = {
        "e_v": relative_l2(fields["v"], reference.v),
        "e_v_xx": relative_l2(fields["v_xx"], reference.v_xx),
        "e_v_yy": relative_l2(fields["v_yy"], reference.v_yy),
        "e_v_xy": relative_l2(fields["v_xy"], reference.v_xy),
        "e_m_xx": relative_l2(fields["m_xx"], reference.m_xx),
        "e_m_yy": relative_l2(fields["m_yy"], reference.m_yy),
        "e_m_xy": relative_l2(fields["m_xy"], reference.m_xy),
    }
    errors["e_curvature"] = aggregate_relative_l2(
        (fields["v_xx"], fields["v_yy"], fields["v_xy"]),
        (reference.v_xx, reference.v_yy, reference.v_xy), weights=(1, 1, 2))
    errors["e_moment"] = aggregate_relative_l2(
        (fields["m_xx"], fields["m_yy"], fields["m_xy"]),
        (reference.m_xx, reference.m_yy, reference.m_xy), weights=(1, 1, 2))
    return errors


def reference_energy(reference: ReferenceFields, nu: float,
                     side_length: float = 1.0, rigidity: float = 1.0,
                     load: float = 1.0,
                     weights: np.ndarray | None = None) -> tuple[float, float, float]:
    density = (
        reference.v_xx**2 + reference.v_yy**2
        + 2.0 * nu * reference.v_xx * reference.v_yy
        + 2.0 * (1.0 - nu) * reference.v_xy**2) * (0.5 * rigidity)
    if weights is None:
        internal = float(np.mean(density)) * side_length**2
        external = load * float(np.mean(reference.v)) * side_length**2
    else:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        internal = float(np.sum(density * weights))
        external = load * float(np.sum(reference.v * weights))
    return internal, external, internal - external


def build_model(model_name: str, args: argparse.Namespace,
                dtype: torch.dtype) -> tuple[HardConstrainedPlate, list[int], int]:
    kan_layers = [2] + [args.width] * args.depth + [1]
    reference_kan = build_network("chebyshev", kan_layers, args.basis_count,
                                  args.bspline_degree, args.rbf_width, dtype)
    target_parameters = parameter_count(reference_kan)
    del reference_kan
    if model_name == "mlp":
        mlp_width = args.mlp_width or matched_mlp_width(
            args.depth, target_parameters, input_dim=2, output_dim=1)
        layers = [2] + [mlp_width] * args.depth + [1]
    else:
        layers = kan_layers
    network = build_network(model_name, layers, args.basis_count,
                            args.bspline_degree, args.rbf_width, dtype)
    return HardConstrainedPlate(network, args.side_length, args.rigidity,
                                args.load), layers, target_parameters


def write_history(path: Path, rows: list[dict[str, object]]) -> None:
    columns = [
        "optimizer_eval", "phase", "internal_energy", "external_work",
        "potential_energy", "validation_internal", "validation_work",
        "validation_potential", "relative_energy_gap", "e_v",
        "e_curvature", "e_moment", "time_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def train_one(model_name: str, args: argparse.Namespace,
              train_points: np.ndarray, train_weights: np.ndarray,
              validation_points: np.ndarray,
              history_points: np.ndarray,
              history_reference: ReferenceFields,
              reference_pi: float) -> dict[str, object]:
    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    set_seed(args.seed, device)
    model, layers, target_parameters = build_model(model_name, args, dtype)
    model = model.to(device=device, dtype=dtype)
    parameters = parameter_count(model)

    case_dir = Path(args.output) / model_name
    if case_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{case_dir} exists; use --overwrite or choose another --output")
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    config = vars(args).copy()
    config.update({
        "model": model_name,
        "display_name": DISPLAY_NAMES[model_name],
        "layers": layers,
        "parameters": parameters,
        "target_kan_parameters": target_parameters,
        "parameter_difference_from_kan": parameters - target_parameters,
        "torch_version": torch.__version__,
        "gpu_name": (torch.cuda.get_device_name(device)
                     if device.type == "cuda" else "CPU"),
        "hard_constraint": "16*xi*(1-xi)*eta*(1-eta)",
        "coordinate_normalization": "X=2*x/a-1; Y=2*y/a-1",
        "output_convention": "physical; legacy v keys denote w, m keys denote M",
        "energy_convention": "physical U-W, integrated over area a^2",
    })
    (case_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")

    train_tensor = torch.as_tensor(train_points, dtype=dtype, device=device)
    train_weights_tensor = torch.as_tensor(
        train_weights, dtype=dtype, device=device)
    history_rows: list[dict[str, object]] = []
    optimizer_eval = 0
    start_time = time.perf_counter()

    def validation_record(phase: str, internal: float, external: float,
                          potential: float) -> dict[str, object]:
        fields = evaluate_fields(model, history_points, args.nu, dtype, device,
                                 args.eval_batch)
        errors = errors_from_fields(fields, history_reference)
        val_u, val_w, val_pi = evaluate_energy(
            model, validation_points[:args.history_validation_points], args.nu,
            dtype, device, args.eval_batch)
        return {
            "optimizer_eval": optimizer_eval,
            "phase": phase,
            "internal_energy": internal,
            "external_work": external,
            "potential_energy": potential,
            "validation_internal": val_u,
            "validation_work": val_w,
            "validation_potential": val_pi,
            "relative_energy_gap": abs(val_pi - reference_pi) / abs(reference_pi),
            **errors,
            "time_s": time.perf_counter() - start_time,
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)

    # Adam uses reproducible mini-batches drawn from the fixed Gaussian rule.
    adam = torch.optim.Adam(model.parameters(), lr=args.adam_lr)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1009)
    for step in range(1, args.adam_steps + 1):
        model.train()
        if args.adam_batch <= 0 or args.adam_batch >= len(train_tensor):
            batch = train_tensor
            batch_weights = train_weights_tensor
        else:
            indices = torch.randint(
                len(train_tensor), (args.adam_batch,), generator=generator)
            indices = indices.to(device)
            batch = train_tensor[indices]
            # Importance correction: a uniformly sampled subset estimates the
            # full fixed-quadrature sum after multiplying by N / batch_size.
            batch_weights = (
                train_weights_tensor[indices]
                * (len(train_tensor) / len(batch))
            )
        xy = batch.detach().requires_grad_(True)
        adam.zero_grad(set_to_none=True)
        internal, external, potential = energy_terms(
            model, xy, batch_weights, args.nu)
        potential.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        adam.step()
        optimizer_eval += 1
        if step == 1 or step % args.log_every == 0 or step == args.adam_steps:
            print(
                f"[{model_name:12s}] Adam {step:5d}/{args.adam_steps}: "
                f"Pi={potential.item(): .7e}, U={internal.item():.7e}, "
                f"W={external.item():.7e}", flush=True)
        if (step == 1 or step % args.history_stride == 0
                or step == args.adam_steps):
            history_rows.append(validation_record(
                "Adam", float(internal.detach()), float(external.detach()),
                float(potential.detach())))

    torch.save({"model_state": model.state_dict(), "config": config},
               case_dir / "model_after_adam.pt")

    # Full fixed quadrature for L-BFGS; chunking controls second-AD memory.
    lbfgs_calls = 0
    if args.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=args.lbfgs_lr, max_iter=args.lbfgs_steps,
            max_eval=args.lbfgs_max_eval or int(1.25 * args.lbfgs_steps),
            history_size=args.lbfgs_history,
            tolerance_grad=args.tolerance_grad,
            tolerance_change=args.tolerance_change,
            line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            nonlocal optimizer_eval, lbfgs_calls
            model.train()
            lbfgs.zero_grad(set_to_none=True)
            total_u = 0.0
            total_w = 0.0
            total_pi = 0.0
            for start in range(0, len(train_tensor), args.chunk):
                block = train_tensor[start:start + args.chunk]
                block_weights = train_weights_tensor[start:start + args.chunk]
                xy = block.detach().requires_grad_(True)
                internal, external, potential = energy_terms(
                    model, xy, block_weights, args.nu)
                potential.backward()
                total_u += float(internal.detach())
                total_w += float(external.detach())
                total_pi += float(potential.detach())
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            lbfgs_calls += 1
            optimizer_eval += 1
            if (lbfgs_calls == 1 or lbfgs_calls % args.log_every == 0):
                print(
                    f"[{model_name:12s}] L-BFGS eval {lbfgs_calls:5d}: "
                    f"Pi={total_pi: .7e}, U={total_u:.7e}, W={total_w:.7e}",
                    flush=True)
            if (lbfgs_calls == 1
                    or lbfgs_calls % args.history_stride == 0):
                history_rows.append(validation_record(
                    "L-BFGS", total_u, total_w, total_pi))
            return torch.tensor(total_pi, dtype=dtype, device=device)

        lbfgs.step(closure)

    synchronize(device)
    training_time = time.perf_counter() - start_time
    # Always append the actual final state (the last line-search closure may not
    # correspond to the accepted parameters).
    final_u, final_w, final_pi = evaluate_energy(
        model, train_points, args.nu, dtype, device, args.eval_batch,
        weights=train_weights)
    history_rows.append(validation_record("Final", final_u, final_w, final_pi))
    write_history(case_dir / "history.csv", history_rows)

    grid = np.linspace(0.0, args.side_length, args.eval_grid)
    grid_x, grid_y = np.meshgrid(grid, grid, indexing="xy")
    evaluation_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    reference = navier_fields(
        evaluation_points[:, 0], evaluation_points[:, 1], args.nu,
        args.navier_terms, args.side_length, args.rigidity, args.load)
    fields = evaluate_fields(model, evaluation_points, args.nu, dtype, device,
                             args.eval_batch)
    errors = errors_from_fields(fields, reference)
    validation_u, validation_w, validation_pi = evaluate_energy(
        model, train_points, args.nu, dtype, device, args.eval_batch,
        weights=train_weights)

    boundary = torch.as_tensor(
        args.side_length * boundary_points(args.boundary_points),
        dtype=dtype, device=device)
    with torch.no_grad():
        boundary_max = float(model(boundary).abs().max().cpu())
        center_value = float(model(torch.tensor(
            [[0.5 * args.side_length, 0.5 * args.side_length]],
            dtype=dtype, device=device)).cpu())
    reference_center = float(navier_fields(
        np.array([0.5 * args.side_length]),
        np.array([0.5 * args.side_length]), args.nu,
        args.navier_terms, args.side_length, args.rigidity, args.load).v[0])
    reference_max = float(reference.v.max())
    predicted_max = float(fields["v"].max())

    metrics: dict[str, object] = {
        "model": model_name,
        "display_name": DISPLAY_NAMES[model_name],
        "parameters": parameters,
        "target_kan_parameters": target_parameters,
        "parameter_difference_from_kan": parameters - target_parameters,
        "training_time_s": training_time,
        "peak_memory_MB": (torch.cuda.max_memory_allocated(device) / 2**20
                           if device.type == "cuda" else 0.0),
        "adam_steps": args.adam_steps,
        "lbfgs_function_evaluations": lbfgs_calls,
        "optimizer_evaluations": optimizer_eval,
        "field_convention": "physical; v=w, m=M",
        "validation_U": validation_u,
        "validation_W": validation_w,
        "validation_Pi": validation_pi,
        "reference_Pi": reference_pi,
        "relative_energy_error": abs(validation_pi - reference_pi) / abs(reference_pi),
        "w_center": center_value,
        "w_center_reference": reference_center,
        "w_max": predicted_max,
        "w_max_reference": reference_max,
        "relative_max_deflection_error": abs(predicted_max-reference_max)/abs(reference_max),
        "max_boundary_abs": boundary_max,
        **errors,
    }
    np.savez_compressed(
        case_dir / "fields.npz", xy=evaluation_points,
        grid_shape=np.asarray(grid_x.shape),
        field_convention=np.asarray("physical; v=w, m=M"),
        side_length=args.side_length, rigidity=args.rigidity, load=args.load,
        **fields,
        v_ref=reference.v, v_xx_ref=reference.v_xx,
        v_yy_ref=reference.v_yy, v_xy_ref=reference.v_xy,
        m_xx_ref=reference.m_xx, m_yy_ref=reference.m_yy,
        m_xy_ref=reference.m_xy)
    torch.save({"model_state": model.state_dict(), "config": config},
               case_dir / "model_final.pt")
    (case_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fair five-network DEM comparison for an S-S-S-S Kirchhoff plate")
    parser.add_argument("--model", choices=("all",) + MODEL_NAMES, default="all")
    parser.add_argument("--output", default="results_kirchhoff_plate")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--side-length", type=float, default=1.0,
                        help="physical square-plate side length a")
    parser.add_argument("--rigidity", type=float, default=1.0,
                        help="physical D=E*h^3/[12*(1-nu^2)] in consistent units")
    parser.add_argument("--load", type=float, default=1.0,
                        help="positive uniform transverse pressure q0")
    parser.add_argument("--width", type=int, default=24,
                        help="common KAN hidden width")
    parser.add_argument("--depth", type=int, default=3,
                        help="common number of hidden layers")
    parser.add_argument("--basis-count", type=int, default=6)
    parser.add_argument("--bspline-degree", type=int, default=3)
    parser.add_argument("--rbf-width", type=float, default=1.5)
    parser.add_argument("--mlp-width", type=int, default=0,
                        help="0 selects the closest width under the KAN budget")
    parser.add_argument("--train-points", type=int, default=20000)
    parser.add_argument(
        "--quad-cells", type=int, default=0,
        help=("triangular cells per side; 0 derives this from --train-points "
              "using a 7-point Dunavant rule"),
    )
    parser.add_argument("--validation-points", type=int, default=20000)
    parser.add_argument("--history-validation-points", type=int, default=2048)
    parser.add_argument("--history-grid", type=int, default=31)
    parser.add_argument("--eval-grid", type=int, default=121)
    parser.add_argument("--eval-batch", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--boundary-points", type=int, default=200)
    parser.add_argument("--navier-terms", type=int, default=35)
    parser.add_argument("--adam-steps", type=int, default=3000)
    parser.add_argument("--adam-lr", type=float, default=5.0e-4)
    parser.add_argument("--adam-batch", type=int, default=4096)
    parser.add_argument("--lbfgs-steps", type=int, default=2000)
    parser.add_argument("--lbfgs-max-eval", type=int, default=0)
    parser.add_argument("--lbfgs-lr", type=float, default=0.5)
    parser.add_argument("--lbfgs-history", type=int, default=50)
    parser.add_argument("--tolerance-grad", type=float, default=1.0e-10)
    parser.add_argument("--tolerance-change", type=float, default=1.0e-12)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--history-stride", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not (-1.0 < args.nu < 0.5):
        parser.error("--nu must satisfy -1 < nu < 0.5")
    for name in ("side_length", "rigidity", "load"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("width", "depth", "basis_count", "train_points",
                 "validation_points", "history_validation_points",
                 "history_grid", "eval_grid", "eval_batch", "chunk"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.quad_cells < 0:
        parser.error("--quad-cells must be non-negative")
    if args.basis_count <= args.bspline_degree:
        parser.error("--basis-count must exceed --bspline-degree")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # The training integral uses fixed Gaussian points and physical area
    # weights. With seven points per triangle and two triangles per cell,
    # quad_cells=38 gives 20,216 training points.
    cells_per_side = args.quad_cells
    if cells_per_side == 0:
        cells_per_side = max(
            1,
            int(round(math.sqrt(args.train_points / 14.0))),
        )
    train_points, train_weights = gaussian_triangle_quadrature(
        cells_per_side,
        args.side_length,
    )
    validation_points = args.side_length * lhs_points(args.validation_points, args.seed + 1)
    history_axis = np.linspace(0.0, args.side_length, args.history_grid)
    hx, hy = np.meshgrid(history_axis, history_axis, indexing="xy")
    history_points = np.column_stack((hx.ravel(), hy.ravel()))
    history_reference = navier_fields(
        history_points[:, 0], history_points[:, 1], args.nu,
        args.navier_terms, args.side_length, args.rigidity, args.load)
    validation_reference = navier_fields(
        validation_points[:, 0], validation_points[:, 1], args.nu,
        args.navier_terms, args.side_length, args.rigidity, args.load)
    quadrature_reference = navier_fields(
        train_points[:, 0], train_points[:, 1], args.nu,
        args.navier_terms, args.side_length, args.rigidity, args.load)
    ref_u, ref_w, ref_pi = reference_energy(
        quadrature_reference, args.nu, args.side_length, args.rigidity,
        args.load, train_weights)
    np.savez_compressed(
        output / "common_samples.npz", train_points=train_points,
        train_weights=train_weights,
        validation_points=validation_points, history_points=history_points)
    (output / "reference_energy.json").write_text(json.dumps({
        "U": ref_u, "W": ref_w, "Pi": ref_pi,
        "field_convention": "physical; v=w, m=M",
        "side_length": args.side_length,
        "rigidity": args.rigidity,
        "load": args.load,
        "navier_terms": args.navier_terms,
        "quadrature": "7-point Dunavant degree-5 Gaussian rule on two triangles per square cell",
        "quadrature_cells_per_side": cells_per_side,
        "quadrature_points": len(train_points),
        "quadrature_weight_sum": float(train_weights.sum()),
        "validation_points": args.validation_points,
    }, indent=2), encoding="utf-8")

    selected = MODEL_NAMES if args.model == "all" else (args.model,)
    all_metrics = []
    for model_name in selected:
        all_metrics.append(train_one(
            model_name, args, train_points, train_weights, validation_points,
            history_points, history_reference, ref_pi))
    (output / "all_metrics.json").write_text(
        json.dumps(all_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
