#!/usr/bin/env python3
"""Paper-ready postprocessing for the plate-with-an-elliptical-hole benchmark.

The script deliberately selects exactly five final models and produces:

1. A 4 x 6 field figure.  Column 1 is the full-field FEM reference and
   columns 2--6 are signed globally normalized-error fields for the five
   neural solvers.  The normalized error is reported in percent as
   100 * (prediction - FEM) / max(abs(FEM)).
2. A 2 x 2 hole-boundary stress figure.  Every panel contains FEM plus the
   same five neural solvers.
3. CSV, JSON and LaTeX tables containing parameter count, training time, four
   hole-boundary relative L2 errors and three tip-path relative L2 errors.

The FEM full-field NPZ must contain the same named arrays as ``fields.npz``:
``x_m``, ``y_m``, optional ``mask``, ``sxx_pa``, ``syy_pa``, ``sxy_pa`` and
``von_mises_pa``.  Different structured grids are allowed when SciPy is
installed; model fields are then linearly interpolated onto the FEM grid.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIELD_SPECS = (
    ("sxx_pa", "sxx", r"$\sigma_{xx}$"),
    ("syy_pa", "syy", r"$\sigma_{yy}$"),
    ("sxy_pa", "sxy", r"$\sigma_{xy}$"),
    ("von_mises_pa", "vm", r"$\sigma_{\rm vM}$"),
)

HOLE_CURVE_SPECS = (
    ("fem_sxx_pa", "dem_sxx_pa", r"$\sigma_{xx}$"),
    ("fem_syy_pa", "dem_syy_pa", r"$\sigma_{yy}$"),
    ("fem_sxy_pa", "dem_sxy_pa", r"$\sigma_{xy}$"),
    ("fem_vm_pa", "dem_vm_pa", r"$\sigma_{\rm vM}$"),
)

METHOD_COLORS = {
    "MLP": "#7f7f7f",
    "Chebyshev KAN": "#d62728",
    "Legendre KAN": "#2ca02c",
    "Gaussian RBF-KAN": "#1f77b4",
    "B-spline KAN": "#9467bd",
}

METHOD_MARKERS = {
    "MLP": "o",                # 圆形
    "Chebyshev KAN": "s",      # 方形
    "Legendre KAN": "^",       # 上三角
    "Gaussian RBF-KAN": "D",   # 菱形
    "B-spline KAN": "v",       # 下三角
}

METHOD_MARKER_OFFSETS = {
    "MLP": 0,
    "Chebyshev KAN": 5,
    "Legendre KAN": 10,
    "Gaussian RBF-KAN": 15,
    "B-spline KAN": 20,
}

# These defaults are used only when no --case arguments are supplied.
DEFAULT_CASES = (
    ("MLP", "mlp_width67_depth4"),
    ("Chebyshev KAN", "chebyshev_degree4"),
    ("Legendre KAN", "legendre_degree4"),
    ("Gaussian RBF-KAN", "gaussian_rbf_k5_width1.5"),
    ("B-spline KAN", "bspline_grid5_lbfgs400"),
)


def finite_percentile(values: np.ndarray, percentile: float) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    result = float(np.percentile(finite, percentile))
    return max(result, np.finfo(float).eps)


def latex_escape(value: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    output = str(value)
    for source, target in replacements.items():
        output = output.replace(source, target)
    return output


def case_setting(config: dict) -> str:
    model = config.get("model", config.get("basis", "unknown"))
    if model == "mlp":
        return "w={}, d={}".format(config.get("width"), config.get("depth"))
    if model in ("chebyshev", "legendre"):
        degree = int(config.get("degree", int(config.get("basis_count", 1)) - 1))
        return "degree={}, K={}".format(degree, degree + 1)
    if model == "gaussian_rbf":
        count = int(config.get("rbf_count", config.get("basis_count", 0)))
        width = float(config.get("rbf_width", 1.5))
        return "K={}, gamma={:g}".format(count, width)
    if model == "bspline":
        grid = int(config.get("grid_size", 0))
        order = int(config.get("bspline_degree", 3))
        return "G={}, p={}, K={}".format(grid, order, grid + order)
    return str(model)


def load_case(label: str, folder: Path) -> dict:
    folder = folder.expanduser().resolve()
    required = (
        folder / "metrics.json",
        folder / "fields.npz",
        folder / "hole_fem_comparison.csv",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Case {!r} is incomplete. Missing:\n{}".format(
                label, "\n".join(missing)
            )
        )

    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    config = metrics.get("config", {})
    hole = np.genfromtxt(
        folder / "hole_fem_comparison.csv", delimiter=",", names=True
    )
    return {
        "label": label,
        "folder": folder,
        "metrics": metrics,
        "config": config,
        "setting": case_setting(config),
        "hole": np.atleast_1d(hole),
    }


def resolve_cases(args: argparse.Namespace) -> List[dict]:
    if args.case:
        specifications = [(label, Path(path)) for label, path in args.case]
    else:
        aspect_root = args.root.expanduser().resolve() / "aspect_{:g}".format(args.aspect)
        specifications = [
            (label, aspect_root / folder_name)
            for label, folder_name in DEFAULT_CASES
        ]

    if len(specifications) != 5:
        raise ValueError(
            "Exactly five --case entries are required; received {}".format(
                len(specifications)
            )
        )

    labels = [label for label, _ in specifications]
    if len(set(labels)) != len(labels):
        raise ValueError("Every --case label must be unique")
    return [load_case(label, folder) for label, folder in specifications]


def load_field_npz(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as source:
        output = {name: np.asarray(source[name]) for name in source.files}

    required = {"x_m", "y_m"} | {spec[0] for spec in FIELD_SPECS}
    missing = sorted(required - set(output))
    if missing:
        raise ValueError("{} is missing arrays: {}".format(path, missing))

    shape = output["x_m"].shape
    if output["y_m"].shape != shape:
        raise ValueError("x_m and y_m must have identical shapes")
    for field, _, _ in FIELD_SPECS:
        if output[field].shape != shape:
            raise ValueError("{} has a mismatched shape".format(field))

    if "mask" not in output:
        output["mask"] = np.isfinite(output["von_mises_pa"])
    else:
        output["mask"] = output["mask"].astype(bool)
    return output


def same_grid(source: Dict[str, np.ndarray], reference: Dict[str, np.ndarray]) -> bool:
    if source["x_m"].shape != reference["x_m"].shape:
        return False
    return bool(
        np.allclose(source["x_m"], reference["x_m"], rtol=0.0, atol=1.0e-12)
        and np.allclose(source["y_m"], reference["y_m"], rtol=0.0, atol=1.0e-12)
    )


def interpolate_field(
    source: Dict[str, np.ndarray],
    field: str,
    reference: Dict[str, np.ndarray],
) -> np.ndarray:
    if same_grid(source, reference):
        return np.asarray(source[field], dtype=float).copy()

    try:
        from scipy.interpolate import griddata
    except ImportError as error:
        raise RuntimeError(
            "The model and FEM grids differ; install scipy or export FEM on the "
            "same structured grid as fields.npz"
        ) from error

    values = np.asarray(source[field], dtype=float)
    valid = source["mask"] & np.isfinite(values)
    points = np.column_stack((source["x_m"][valid], source["y_m"][valid]))
    query = (reference["x_m"], reference["y_m"])
    interpolated = griddata(points, values[valid], query, method="linear")
    return np.asarray(interpolated, dtype=float)


def add_hole_outline(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> None:
    try:
        ax.contour(
            x,
            y,
            mask.astype(float),
            levels=[0.5],
            colors="black",
            linewidths=0.65,
        )
    except ValueError:
        pass
        
def fem_color_limits(
    values: np.ndarray,
    mask: np.ndarray,
    field_name: str,
    percentile: float,
) -> tuple[float, float]:
    valid = (
        mask
        & np.isfinite(values)
    )
    data = values[valid]

    if data.size == 0:
        raise ValueError(
            f"No valid FEM values for {field_name}"
        )

    percentile = float(
        np.clip(percentile, 0.0, 100.0)
    )

    if field_name == "von_mises_pa":
        upper = np.percentile(
            data,
            percentile,
        )
        upper = max(float(upper), 1.0e-12)
        return 0.0, upper

    limit = np.percentile(
        np.abs(data),
        percentile,
    )
    limit = max(float(limit), 1.0e-12)

    return -limit, limit


def plot_fields_and_errors(
    cases: Sequence[dict],
    fem_path: Path,
    output: Path,
    dpi: int,
    aspect: float,
    error_percentile: float,
    fem_percentile: float,
) -> None:
    reference = load_field_npz(fem_path.expanduser().resolve())
    model_fields = [load_field_npz(case["folder"] / "fields.npz") for case in cases]

    x = reference["x_m"]
    y = reference["y_m"]
    mask = reference["mask"].astype(bool)

    fig, axes = plt.subplots(
        4,
        6,
        figsize=(19.0, 12.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    column_titles = ["FEM reference"] + [case["label"] for case in cases]

    for row, (field, _, symbol) in enumerate(FIELD_SPECS):
        truth = np.asarray(reference[field], dtype=float).copy()
        truth[~mask] = np.nan

        predictions = []
        errors = []
        reference_scale = finite_percentile(np.abs(truth), 100.0)
        for source in model_fields:
            prediction = interpolate_field(source, field, reference)
            prediction[~mask] = np.nan
            error = 100.0 * (prediction - truth) / reference_scale
            error[~mask] = np.nan
            predictions.append(prediction)
            errors.append(error)

        reference_vmin, reference_vmax = fem_color_limits(
            truth,
            mask,
            field,
            fem_percentile,
        )

        combined_abs_error = np.concatenate(
            [np.abs(error[np.isfinite(error)]).ravel() for error in errors]
        )
        error_vmax = finite_percentile(combined_abs_error, error_percentile)

        reference_image = axes[row, 0].pcolormesh(
            x,
            y,
            truth,
            shading="auto",
            cmap="jet",
            vmin=reference_vmin,
            vmax=reference_vmax,
            rasterized=True,
        )
        add_hole_outline(axes[row, 0], x, y, mask)

        error_images = []
        for column, error in enumerate(errors, start=1):
            image = axes[row, column].pcolormesh(
                x,
                y,
                error,
                shading="auto",
                cmap="RdBu_r",
                vmin=-error_vmax,
                vmax=error_vmax,
                rasterized=True,
            )
            error_images.append(image)
            add_hole_outline(axes[row, column], x, y, mask)

        fig.colorbar(
            reference_image,
            ax=axes[row, 0],
            fraction=0.046,
            pad=0.025,
            label="Pa",
        )
        fig.colorbar(
            error_images[-1],
            ax=list(axes[row, 1:]),
            fraction=0.012,
            pad=0.012,
            label="normalized signed error (%)",
        )

        for column in range(6):
            ax = axes[row, column]
            ax.set_aspect("equal")
            ax.set_facecolor("white")
            if column == 0:
                ax.set_ylabel(symbol + "\n" + r"$y$ (m)")
            if row == 3:
                ax.set_xlabel(r"$x$ (m)")
            if row == 0:
                ax.set_title(column_titles[column], fontsize=10)

    fig.suptitle(
        r"FEM stress fields and normalized signed errors, $\lambda={:g}$".format(aspect),
        fontsize=15,
    )
    stem = output / "paper_fields_normalized_errors_lambda_{:g}".format(aspect)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved: {}.[png,pdf]".format(stem), flush=True)


def plot_hole_curves(
    cases: Sequence[dict], output: Path, dpi: int, aspect: float
) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 8.2),
        sharex=True,
        constrained_layout=True,
    )
    axes = axes.ravel()

    for index, (fem_field, model_field, symbol) in enumerate(HOLE_CURVE_SPECS):
        ax = axes[index]
        first = cases[0]["hole"]
        first_order = np.argsort(first["theta_deg"])
        ax.plot(
            first["theta_deg"][first_order],
            first[fem_field][first_order],
            color="black",
            linestyle="--",
            linewidth=2.1,
            label="FEM",
            zorder=10,
        )

        for case in cases:
            data = case["hole"]
            order = np.argsort(data["theta_deg"])
            label = case["label"]

            ax.plot(
                data["theta_deg"][order],
                data[model_field][order],
                color=METHOD_COLORS.get(label),
                linewidth=1.35,
                linestyle="-",
                marker=METHOD_MARKERS.get(label, "o"),
                markevery=(METHOD_MARKER_OFFSETS.get(label, 0), 25),
                markersize=4.5,
                markerfacecolor="white",
                markeredgecolor=METHOD_COLORS.get(label),
                markeredgewidth=0.9,
                label=label,
            )

        ax.set_xlim(0.0, 360.0)
        ax.set_xticks((0, 90, 180, 270, 360))
        ax.set_ylabel(symbol + " (Pa)")
        ax.grid(alpha=0.25)
        ax.set_title(symbol)
        if index >= 2:
            ax.set_xlabel(r"Hole angle $\theta$ (deg)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.6,
        handletextpad=0.6,
    )

    fig.suptitle(
        r"Hole-boundary stresses, $\lambda={:g}$".format(aspect),
        y=1.035,
        fontsize=14,
    )
    stem = output / "paper_hole_curves_lambda_{:g}".format(aspect)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved: {}.[png,pdf]".format(stem), flush=True)


def table_rows(cases: Sequence[dict]) -> List[dict]:
    rows = []
    for case in cases:
        metrics = case["metrics"]
        row = {
            "method": case["label"],
            "setting": case["setting"],
            "parameters": int(metrics["parameters"]),
            "training_time_s": float(metrics["training_time_s"]),
        }
        for region, names in (
            ("hole", ("sxx", "syy", "sxy", "vm")),
            ("tip", ("sxx", "syy", "vm")),
        ):
            for name in names:
                key = "{}_relative_l2_{}".format(region, name)
                value = metrics.get(key)
                row[key + "_percent"] = (
                    100.0 * float(value) if value is not None else float("nan")
                )
        rows.append(row)
    return rows


def write_csv_json(rows: Sequence[dict], output: Path, aspect: float) -> None:
    csv_path = output / "paper_metrics_lambda_{:g}.csv".format(aspect)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output / "paper_metrics_lambda_{:g}.json".format(aspect)
    json_path.write_text(json.dumps(list(rows), indent=2), encoding="utf-8")
    print("Saved: {}".format(csv_path), flush=True)
    print("Saved: {}".format(json_path), flush=True)


def format_value(value: float, best: float, digits: int = 2) -> str:
    formatted = ("{:,." + str(digits) + "f}").format(value)
    if np.isfinite(value) and np.isclose(value, best, rtol=1.0e-10, atol=1.0e-12):
        return r"\textbf{" + formatted + "}"
    return formatted


def write_latex(rows: Sequence[dict], output: Path, aspect: float) -> None:
    aspect_tag = "{:g}".format(aspect).replace("-", "m").replace(".", "p")
    numeric_keys = (
        "training_time_s",
        "hole_relative_l2_sxx_percent",
        "hole_relative_l2_syy_percent",
        "hole_relative_l2_sxy_percent",
        "hole_relative_l2_vm_percent",
        "tip_relative_l2_sxx_percent",
        "tip_relative_l2_syy_percent",
        "tip_relative_l2_vm_percent",
    )
    best = {
        key: min(float(row[key]) for row in rows if np.isfinite(float(row[key])))
        for key in numeric_keys
    }

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        (
            r"\caption{Accuracy and computational cost for the "
            r"high-stress-gradient plate-with-a-hole problem at "
            r"$\lambda=" + "{:g}".format(aspect)
            + r"$. Relative $L_2$ errors are reported in percent.}"
        ),
        r"\label{tab:lambda" + aspect_tag + r"_main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"& & & & \multicolumn{4}{c}{Hole-boundary error (\%)} & \multicolumn{3}{c}{Tip-path error (\%)} \\",
        r"\cmidrule(lr){5-8}\cmidrule(lr){9-11}",
        r"Method & Setting & Params. & Time (s) & $e_{xx}$ & $e_{yy}$ & $e_{xy}$ & $e_{\rm vM}$ & $e_{xx}$ & $e_{yy}$ & $e_{\rm vM}$ \\",
        r"\midrule",
    ]

    for row in rows:
        cells = [
            latex_escape(row["method"]),
            latex_escape(row["setting"]),
            "{:,d}".format(int(row["parameters"])),
            format_value(float(row["training_time_s"]), best["training_time_s"], 1),
            format_value(float(row["hole_relative_l2_sxx_percent"]), best["hole_relative_l2_sxx_percent"]),
            format_value(float(row["hole_relative_l2_syy_percent"]), best["hole_relative_l2_syy_percent"]),
            format_value(float(row["hole_relative_l2_sxy_percent"]), best["hole_relative_l2_sxy_percent"]),
            format_value(float(row["hole_relative_l2_vm_percent"]), best["hole_relative_l2_vm_percent"]),
            format_value(float(row["tip_relative_l2_sxx_percent"]), best["tip_relative_l2_sxx_percent"]),
            format_value(float(row["tip_relative_l2_syy_percent"]), best["tip_relative_l2_syy_percent"]),
            format_value(float(row["tip_relative_l2_vm_percent"]), best["tip_relative_l2_vm_percent"]),
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\begin{flushleft}",
            r"\footnotesize The tip-path $\sigma_{xy}$ relative error is omitted because the FEM reference is close to zero on the symmetry line. Bold values indicate the best result in each column.",
            r"\end{flushleft}",
            r"\end{table*}",
        ]
    )
    path = output / "paper_metrics_lambda_{:g}.tex".format(aspect)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved: {}".format(path), flush=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("figures_paper"))
    parser.add_argument("--aspect", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument(
        "--error-percentile",
        type=float,
        default=99.0,
        help=(
            "Shared row-wise symmetric colour-limit percentile for signed "
            "normalized-error fields"
        ),
    )
    parser.add_argument(
        "--fem-fields",
        type=Path,
        default=None,
        help="Full-field FEM NPZ; omit to generate only curves and tables",
    )
    parser.add_argument(
        "--fem-percentile",
        type=float,
        default=99.5,
        help=(
            "Percentile used for FEM reference colour limits. Values outside "
            "the displayed range are clipped only in the figure"
        ),
    )

    parser.add_argument(
        "--case",
        nargs=2,
        action="append",
        metavar=("LABEL", "DIRECTORY"),
        help="Repeat exactly five times to override the default case selection",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if not 0.0 < args.error_percentile <= 100.0:
        raise ValueError("error-percentile must lie in (0,100]")
    if not 0.0 < args.fem_percentile <= 100.0:
        raise ValueError("fem-percentile must lie in (0,100]")

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = resolve_cases(args)

    selected = [
        {
            "label": case["label"],
            "folder": str(case["folder"]),
            "setting": case["setting"],
        }
        for case in cases
    ]
    (output / "selected_cases.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )

    plot_hole_curves(cases, output, args.dpi, args.aspect)
    rows = table_rows(cases)
    write_csv_json(rows, output, args.aspect)
    write_latex(rows, output, args.aspect)

    if args.fem_fields is None:
        print(
            "Skipped the 4x6 field/error figure: supply --fem-fields with a "
            "full-field FEM NPZ.",
            flush=True,
        )
    else:
        plot_fields_and_errors(
            cases,
            args.fem_fields,
            output,
            args.dpi,
            args.aspect,
            args.error_percentile,
            args.fem_percentile,
        )

    print("Completed paper postprocessing in {}".format(output), flush=True)


if __name__ == "__main__":
    main()
