#!/usr/bin/env python3
"""Plot full-field normalized signed errors for one DEM result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.interpolate import RegularGridInterpolator


FIELDS = (
    ("sxx_pa", r"$e_{xx}$"),
    ("syy_pa", r"$e_{yy}$"),
    ("sxy_pa", r"$e_{xy}$"),
    ("von_mises_pa", r"$e_{\mathrm{vM}}$"),
)


def axes_and_fields(data: np.lib.npyio.NpzFile):
    x = np.asarray(data["x_m"], dtype=float)
    y = np.asarray(data["y_m"], dtype=float)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x_m and y_m must be two-dimensional structured grids")
    x_axis = x[0, :].copy()
    y_axis = y[:, 0].copy()
    reverse_x = x_axis[0] > x_axis[-1]
    reverse_y = y_axis[0] > y_axis[-1]
    if reverse_x:
        x_axis = x_axis[::-1]
    if reverse_y:
        y_axis = y_axis[::-1]
    return x, y, x_axis, y_axis, reverse_x, reverse_y


def interpolate_to_fem_grid(
    prediction: np.lib.npyio.NpzFile,
    field: str,
    fem_x: np.ndarray,
    fem_y: np.ndarray,
) -> np.ndarray:
    _, _, x_axis, y_axis, reverse_x, reverse_y = axes_and_fields(prediction)
    values = np.asarray(prediction[field], dtype=float)
    if reverse_x:
        values = values[:, ::-1]
    if reverse_y:
        values = values[::-1, :]
    interpolator = RegularGridInterpolator(
        (y_axis, x_axis), values,
        method="linear", bounds_error=False, fill_value=np.nan,
    )
    query = np.column_stack((fem_y.ravel(), fem_x.ravel()))
    return interpolator(query).reshape(fem_x.shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--fem-fields", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--error-percentile", type=float, default=99.0)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--hole-a", type=float, default=0.5)
    args = parser.parse_args()

    result_dir = args.result_dir.expanduser().resolve()
    prediction_path = result_dir / "fields.npz"
    config_path = result_dir / "config.json"
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    prediction = np.load(prediction_path)
    fem = np.load(args.fem_fields.expanduser().resolve())
    config = json.loads(config_path.read_text(encoding="utf-8"))
    aspect = float(config["aspect"])

    fem_x = np.asarray(fem["x_m"], dtype=float)
    fem_y = np.asarray(fem["y_m"], dtype=float)
    fem_mask = np.asarray(fem["mask"], dtype=bool)

    fig, axes = plt.subplots(4, 1, figsize=(6.4, 18), layout="constrained")
    reported = []

    for ax, (field, symbol) in zip(axes, FIELDS):
        truth = np.asarray(fem[field], dtype=float)
        pred = interpolate_to_fem_grid(prediction, field, fem_x, fem_y)
        valid = fem_mask & np.isfinite(truth) & np.isfinite(pred)
        denominator = np.max(np.abs(truth[valid]))
        if not np.isfinite(denominator) or denominator <= 1.0e-14:
            raise ValueError(f"invalid FEM normalization for {field}")

        error = np.full_like(truth, np.nan)
        error[valid] = 100.0*(pred[valid]-truth[valid])/denominator
        relative_l2 = np.linalg.norm(pred[valid]-truth[valid])/np.linalg.norm(truth[valid])
        reported.append((field, relative_l2, denominator, int(valid.sum())))

        limit = np.percentile(np.abs(error[valid]), args.error_percentile)
        limit = max(float(limit), 1.0e-12)
        image = ax.pcolormesh(
            fem_x, fem_y, error, shading="auto", cmap="RdBu_r",
            vmin=-limit, vmax=limit, rasterized=True,
        )
        ax.add_patch(Ellipse(
            (0.0, 0.0), width=2.0*args.hole_a,
            height=2.0*args.hole_a*aspect,
            facecolor="white", edgecolor="black", linewidth=1.0, zorder=5,
        ))
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("normalized signed error (%)")
        ax.set_aspect("equal")
        ax.set_xlim(float(np.nanmin(fem_x)), float(np.nanmax(fem_x)))
        ax.set_ylim(float(np.nanmin(fem_y)), float(np.nanmax(fem_y)))
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")
        ax.set_title(
            rf"{symbol}, full-field relative $L_2$={100.0*relative_l2:.3f}\%"
        )

    fig.suptitle(
        rf"ChebyKAN--DEM normalized signed errors, $\lambda={aspect:g}$",
        fontsize=15,
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output}")
    print("Normalization: 100*(prediction-FEM)/max(abs(FEM))")
    for field, error_l2, scale, count in reported:
        print(
            f"{field:20s}: full-field relative L2={100*error_l2:10.6f}%  "
            f"FEM scale={scale:12.6g} Pa  valid points={count}"
        )


if __name__ == "__main__":
    main()
