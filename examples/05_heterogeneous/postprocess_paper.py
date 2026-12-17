#!/usr/bin/env python3
"""One-shot paper postprocessing for heterogeneous Example 5."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse as EllipsePatch, Rectangle
from matplotlib.ticker import LogLocator
import numpy as np

MODEL_NAMES = ("chebyshev", "legendre", "gaussian_rbf", "bspline", "mlp")
FIELDS = (
    ("u1", r"$u_1$"), ("u2", r"$u_2$"),
    ("e11", r"$\varepsilon_{11}$"), ("e22", r"$\varepsilon_{22}$"),
    ("e12", r"$\varepsilon_{12}$"), ("s11", r"$\sigma_{11}$"),
    ("s22", r"$\sigma_{22}$"), ("s12", r"$\sigma_{12}$"),
)
SELECTED = (("u2", r"$u_2$"), ("e22", r"$\varepsilon_{22}$"),
            ("s22", r"$\sigma_{22}$"))
DISPLAY = {
    "chebyshev": "Chebyshev KAN", "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF-KAN", "bspline": "Cubic B-spline KAN",
    "mlp": "MLP",
}
COLORS = {
    "chebyshev": "#0072B2", "legendre": "#D55E00",
    "gaussian_rbf": "#009E73", "bspline": "#CC79A7", "mlp": "#222222",
}
MARKERS = {"chebyshev": "o", "legendre": "s", "gaussian_rbf": "^",
           "bspline": "D", "mlp": "v"}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.linewidth": 0.8, "lines.linewidth": 1.45,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load_geometry(path: Path) -> tuple[float, float, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return (float(data.get("plate_width", 1.0)),
            float(data.get("plate_height", 1.0)), list(data["ellipses"]))


def ellipse_level(points: np.ndarray, ellipse: dict) -> np.ndarray:
    angle = np.deg2rad(ellipse["angle_deg"])
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = points[..., 0] - ellipse["cx"], points[..., 1] - ellipse["cy"]
    local_x, local_y = c * dx + s * dy, -s * dx + c * dy
    return (local_x / ellipse["a"])**2 + (local_y / ellipse["b"])**2


def interface_band(x: np.ndarray, y: np.ndarray, ellipses: list[dict],
                   width: float) -> np.ndarray:
    points = np.stack((x, y), axis=-1)
    mask = np.zeros(x.shape, dtype=bool)
    for ellipse in ellipses:
        mask |= np.abs(np.sqrt(np.maximum(ellipse_level(points, ellipse), 0.0))
                       - 1.0) <= width
    return mask


def draw_interfaces(axis, ellipses: list[dict], color="k", linewidth=0.55,
                    alpha=0.9) -> None:
    for ellipse in ellipses:
        axis.add_patch(EllipsePatch(
            (ellipse["cx"], ellipse["cy"]), 2.0 * ellipse["a"],
            2.0 * ellipse["b"], angle=ellipse["angle_deg"], fill=False,
            edgecolor=color, linewidth=linewidth, alpha=alpha))


def resolve_case_paths(root: Path, models: list[str],
                       overrides: list[str]) -> dict[str, Path]:
    paths = {model: root / model for model in models}
    for item in overrides:
        if "=" not in item:
            raise ValueError("--case must have the form MODEL=/path/to/result")
        model, raw_path = item.split("=", 1)
        model = model.strip()
        if model not in models:
            raise ValueError(f"case override supplied for inactive model {model}")
        paths[model] = Path(raw_path).expanduser()
    return paths


def load_cases(paths: dict[str, Path]) -> list[dict]:
    cases = []
    for model, folder in paths.items():
        required = [folder / "config.json", folder / "metrics.json",
                    folder / "history.csv", folder / "fields.npz"]
        missing = [path.name for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"{folder}: missing {', '.join(missing)}")
        with (folder / "history.csv").open(encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        cases.append({
            "model": model, "path": folder,
            "config": json.loads((folder / "config.json").read_text()),
            "metrics": json.loads((folder / "metrics.json").read_text()),
            "history": history,
        })
    return cases


def save_figure(fig, out: Path, stem: str, dpi: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", dpi=min(dpi, 300), bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_setup(width: float, height: float, ellipses: list[dict],
               out: Path, dpi: int) -> None:
    fig, axis = plt.subplots(figsize=(4.6, 4.8))
    axis.add_patch(Rectangle((0.0, 0.0), width, height,
                             facecolor="#ECECEC", edgecolor="k", lw=1.2))
    for ellipse in ellipses:
        axis.add_patch(EllipsePatch(
            (ellipse["cx"], ellipse["cy"]), 2 * ellipse["a"],
            2 * ellipse["b"], angle=ellipse["angle_deg"],
            facecolor="#8EC9E8", edgecolor="#174A6E", lw=1.2))
    arrow_x = np.linspace(0.08 * width, 0.92 * width, 8)
    for x in arrow_x:
        axis.arrow(x, height, 0.0, 0.10 * height, width=0.0018,
                   head_width=0.022, head_length=0.025, color="k",
                   length_includes_head=True, clip_on=False)
    axis.text(0.5 * width, 1.15 * height,
              r"$u_2=\bar{\varepsilon}h,\quad t_1=0$", ha="center")
    axis.text(0.5 * width, -0.10 * height,
              r"$u_2=0,\quad t_1=0$", ha="center")
    axis.text(-0.10 * width, 0.50 * height, "traction free",
              ha="center", va="center", rotation=90)
    axis.text(1.10 * width, 0.50 * height, "traction free",
              ha="center", va="center", rotation=-90)
    axis.text(0.03, 0.03, r"$u_1=0$", transform=axis.transData,
              ha="left", va="bottom")
    axis.text(0.76 * width, 0.10 * height, "matrix", color="0.25")
    axis.text(ellipses[1]["cx"], ellipses[1]["cy"], "inclusion",
              ha="center", va="center", fontsize=8)
    axis.set_xlim(-0.18 * width, 1.18 * width)
    axis.set_ylim(-0.14 * height, 1.20 * height)
    axis.set_aspect("equal")
    axis.axis("off")
    save_figure(fig, out, "figure_example5_setup", dpi)


def plot_l2_history(cases: list[dict], out: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.2), sharex=True)
    axes = axes.ravel()
    adam_end = max(int(case["config"]["adam_steps"]) for case in cases)
    for axis, (name, symbol) in zip(axes, FIELDS):
        key = f"relative_l2_{name}"
        for case in cases:
            rows = [row for row in case["history"] if row.get(key, "") != ""]
            steps = np.asarray([float(row["step"]) for row in rows])
            values = np.asarray([float(row[key]) for row in rows])
            axis.plot(steps, values, color=COLORS[case["model"]],
                      marker=MARKERS[case["model"]], ms=3.0,
                      markevery=max(1, len(steps) // 10),
                      label=DISPLAY[case["model"]])
        axis.axvline(adam_end, color="0.35", ls="--", lw=1.0)
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10))
        axis.grid(True, which="both", ls=":", color="0.78")
        axis.set_title(symbol, fontsize=13)
        axis.set_xlabel("Optimization step")
        axis.set_ylabel(r"Relative $L_2$ error")
    axes[0].legend(frameon=False, fontsize=7.7, loc="best")
    fig.tight_layout()
    save_figure(fig, out, "figure_example5_l2_history", dpi)


def finite_limits(arrays: list[np.ndarray], quantile: float = 1.0,
                  symmetric: bool = False) -> tuple[float, float]:
    values = np.concatenate([array[np.isfinite(array)] for array in arrays])
    if values.size == 0:
        return -1.0, 1.0
    if quantile < 1.0:
        low, high = np.quantile(values, [1.0 - quantile, quantile])
    else:
        low, high = values.min(), values.max()
    if symmetric:
        limit = max(abs(low), abs(high), 1.0e-30)
        return -limit, limit
    return float(low), float(high)


def resample(data, name: str, ref_x: np.ndarray,
             ref_y: np.ndarray) -> np.ndarray:
    value = np.asarray(data[name])
    x, y = np.asarray(data["x"]), np.asarray(data["y"])
    if value.shape == ref_x.shape and np.allclose(x, ref_x) and np.allclose(y, ref_y):
        return value
    from scipy.interpolate import RegularGridInterpolator
    interpolator = RegularGridInterpolator(
        (y[:, 0], x[0, :]), value, bounds_error=False, fill_value=np.nan)
    points = np.column_stack((ref_y.ravel(), ref_x.ravel()))
    return interpolator(points).reshape(ref_x.shape)


def load_fields(cases: list[dict], reference_path: Path):
    with np.load(reference_path, allow_pickle=False) as reference:
        ref = {key: np.asarray(reference[key]) for key in reference.files}
    predictions = {}
    for case in cases:
        with np.load(case["path"] / "fields.npz", allow_pickle=False) as data:
            predictions[case["model"]] = {
                name: resample(data, name, ref["x"], ref["y"])
                for name, _ in FIELDS}
            for key in data.files:
                if key.startswith("profile_"):
                    predictions[case["model"]][key] = np.asarray(data[key])
    return ref, predictions


def plot_selected_fields(cases: list[dict], reference: dict,
                         predictions: dict, ellipses: list[dict], out: Path,
                         dpi: int, error_quantile: float) -> None:
    ref_x, ref_y = reference["x"], reference["y"]
    columns = ["reference", *[case["model"] for case in cases]]
    fig, axes = plt.subplots(2 * len(SELECTED), len(columns),
                             figsize=(16.0, 14.5), constrained_layout=True)
    for field_index, (name, symbol) in enumerate(SELECTED):
        field_row, error_row = 2 * field_index, 2 * field_index + 1
        field_arrays = [reference[name]] + [predictions[m][name]
                                            for m in columns[1:]]
        field_limits = finite_limits(field_arrays)
        errors = [100.0 * (predictions[m][name] - reference[name])
                  / max(float(np.nanmax(np.abs(reference[name]))), 1.0e-30)
                  for m in columns[1:]]
        error_limits = finite_limits(errors, quantile=error_quantile,
                                     symmetric=True)
        field_mesh = None
        for column, key in enumerate(columns):
            axis = axes[field_row, column]
            values = reference[name] if key == "reference" else predictions[key][name]
            field_mesh = axis.imshow(
                values, origin="lower",
                extent=(float(ref_x.min()), float(ref_x.max()),
                        float(ref_y.min()), float(ref_y.max())),
                interpolation="bilinear", cmap="turbo",
                vmin=field_limits[0], vmax=field_limits[1], rasterized=True)
            draw_interfaces(axis, ellipses)
            if name == "s22" and key == "reference" and "profile_x" in reference:
                axis.plot(reference["profile_x"], reference["profile_y"],
                          color="k", lw=1.5)
            axis.set_aspect("equal"); axis.set_xticks([]); axis.set_yticks([])
            if field_index == 0:
                axis.set_title("FEM reference" if key == "reference"
                               else DISPLAY[key], fontsize=9.5)
            if column == 0:
                axis.set_ylabel(symbol + " field", fontsize=10)
        axes[error_row, 0].axis("off")
        axes[error_row, 0].text(0.5, 0.5, "Normalized\nerror (%)",
                                ha="center", va="center", fontsize=9,
                                transform=axes[error_row, 0].transAxes)
        error_mesh = None
        for column, key in enumerate(columns[1:], start=1):
            axis = axes[error_row, column]
            error_mesh = axis.imshow(
                errors[column - 1], origin="lower",
                extent=(float(ref_x.min()), float(ref_x.max()),
                        float(ref_y.min()), float(ref_y.max())),
                interpolation="bilinear", cmap="RdBu_r",
                vmin=error_limits[0], vmax=error_limits[1], rasterized=True)
            draw_interfaces(axis, ellipses, linewidth=0.45)
            axis.set_aspect("equal"); axis.set_xticks([]); axis.set_yticks([])
            if column == 1:
                axis.set_ylabel(symbol + " error", fontsize=10)
        field_bar = fig.colorbar(field_mesh, ax=axes[field_row, :],
                                 location="right", shrink=0.82, pad=0.01)
        field_bar.ax.tick_params(labelsize=7)
        error_bar = fig.colorbar(error_mesh, ax=axes[error_row, 1:],
                                 location="right", shrink=0.82, pad=0.01)
        error_bar.set_label("%", fontsize=8)
        error_bar.ax.tick_params(labelsize=7)
    save_figure(fig, out, "figure_example5_selected_fields_and_errors", dpi)


def profile_values(dataset: dict, name: str, reference: dict) -> tuple[np.ndarray, np.ndarray]:
    key = f"profile_{name}"
    if key in dataset and "profile_distance" in dataset:
        return np.asarray(dataset["profile_distance"]), np.asarray(dataset[key])
    from scipy.interpolate import RegularGridInterpolator
    interpolator = RegularGridInterpolator(
        (reference["y"][:, 0], reference["x"][0, :]), dataset[name],
        bounds_error=False, fill_value=np.nan)
    points = np.column_stack((reference["profile_y"], reference["profile_x"]))
    return reference["profile_distance"], interpolator(points)


def plot_profiles(cases: list[dict], reference: dict, predictions: dict,
                  out: Path, tables: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), sharex=True)
    columns: dict[str, np.ndarray] = {
        "relative_distance": np.asarray(reference["profile_distance"])}
    interfaces = np.asarray(reference["profile_interfaces"])
    for axis, (name, symbol) in zip(
            axes, (("e22", r"$\varepsilon_{22}$"),
                   ("s22", r"$\sigma_{22}$ (MPa)"))):
        distance, truth = profile_values(reference, name, reference)
        axis.plot(distance, truth, color="k", ls="--", lw=1.8,
                  label="FEM reference")
        columns[f"fem_{name}"] = truth
        for case in cases:
            model = case["model"]
            model_distance, value = profile_values(
                predictions[model], name, reference)
            if not np.allclose(model_distance, distance):
                value = np.interp(distance, model_distance, value)
            axis.plot(distance, value, color=COLORS[model],
                      label=DISPLAY[model])
            columns[f"{model}_{name}"] = value
        for location in interfaces:
            axis.axvline(location, color="#D62728", ls=":", lw=1.2)
        axis.set_xlabel("Relative distance along the major-axis profile")
        axis.set_ylabel(symbol)
        axis.grid(True, ls=":", color="0.82")
    axes[0].legend(frameon=False, fontsize=7.2, ncol=2)
    fig.tight_layout()
    save_figure(fig, out, "figure_example5_interface_profiles", dpi)

    tables.mkdir(parents=True, exist_ok=True)
    with (tables / "example5_interface_profiles.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values()))


def relative_l2(prediction: np.ndarray, truth: np.ndarray,
                mask: np.ndarray | None = None) -> float:
    valid = np.isfinite(prediction) & np.isfinite(truth)
    if mask is not None:
        valid &= mask
    denominator = max(float(np.linalg.norm(truth[valid])), 1.0e-30)
    return float(np.linalg.norm(prediction[valid] - truth[valid]) / denominator)


def compute_metrics(cases: list[dict], reference: dict, predictions: dict,
                    band: np.ndarray) -> dict[str, dict]:
    output = {}
    for case in cases:
        model = case["model"]
        metrics = {
            "model": model,
            "basis_count": case["metrics"].get("basis_count", 0),
            "parameters": case["metrics"]["parameters"],
            "training_time_s": case["metrics"]["training_time_s"],
        }
        for name, _ in FIELDS:
            metrics[f"relative_l2_{name}"] = relative_l2(
                predictions[model][name], reference[name])
            metrics[f"interface_l2_{name}"] = relative_l2(
                predictions[model][name], reference[name], band)
        output[model] = metrics
    return output


def error_cell(model: str, key: str, metrics: dict[str, dict]) -> str:
    value = 100.0 * metrics[model][key]
    best = min(100.0 * item[key] for item in metrics.values())
    text = f"{value:.3f}"
    return f"\\textbf{{{text}}}" if np.isclose(value, best) else text


def write_tables(cases: list[dict], metrics: dict[str, dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    keys = ([f"relative_l2_{name}" for name, _ in FIELDS]
            + [f"interface_l2_{name}" for name, _ in FIELDS])
    with (out / "example5_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "basis_count", "parameters", "time_s", *keys])
        for case in cases:
            item = metrics[case["model"]]
            writer.writerow([case["model"], item["basis_count"],
                             item["parameters"], item["training_time_s"],
                             *[item[key] for key in keys]])

    def make_table(columns, caption, label):
        lines = [
            "% Generated by postprocess_paper.py.",
            "\\begin{table*}[htbp]", "  \\centering",
            f"  \\caption{{{caption}}}", f"  \\label{{{label}}}",
            "  \\resizebox{\\textwidth}{!}{%",
            "  \\begin{tabular}{lccc" + "c" * len(columns) + "}",
            "    \\toprule",
            "    Network & $K$ & Parameters & Time (s) & "
            + " & ".join(symbol for _, symbol in columns) + " \\\\",
            "    \\midrule",
        ]
        for case in cases:
            model = case["model"]
            item = metrics[model]
            k = "--" if model == "mlp" else str(item["basis_count"])
            cells = " & ".join(error_cell(model, key, metrics)
                               for key, _ in columns)
            lines.append(
                f"    {DISPLAY[model]} & {k} & {item['parameters']} & "
                f"{item['training_time_s']:.1f} & {cells} \\\\")
        lines += ["    \\bottomrule", "  \\end{tabular}}%", "\\end{table*}"]
        return "\n".join(lines) + "\n"

    compact_columns = (
        ("relative_l2_u2", r"$e_{u_2}^{\Omega}$"),
        ("relative_l2_e22", r"$e_{\varepsilon_{22}}^{\Omega}$"),
        ("relative_l2_s22", r"$e_{\sigma_{22}}^{\Omega}$"),
        ("interface_l2_e22", r"$e_{\varepsilon_{22}}^{\Omega_\Gamma}$"),
        ("interface_l2_s22", r"$e_{\sigma_{22}}^{\Omega_\Gamma}$"),
    )
    full_columns = tuple(
        (f"relative_l2_{name}", symbol) for name, symbol in FIELDS)
    (out / "example5_metrics_compact.tex").write_text(make_table(
        compact_columns,
        "Heterogeneous plate: full-field and interface-band relative "
        "$L_2$ errors (\\%).", "tab:example5_compact"), encoding="utf-8")
    (out / "example5_metrics_full.tex").write_text(make_table(
        full_columns,
        "Heterogeneous plate: full-field relative $L_2$ errors (\\%).",
        "tab:example5_full"), encoding="utf-8")
    (out / "example5_metrics_summary.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", default="results")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES),
                        choices=MODEL_NAMES)
    parser.add_argument("--case", action="append", default=[],
                        metavar="MODEL=PATH")
    parser.add_argument("--reference",
                        default="reference/heterogeneous_fem_reference.npz")
    parser.add_argument("--geometry-json",
                        default="reference/geometry_heterogeneous_3ellipses.json")
    parser.add_argument("--figures", default="paper_outputs/figures")
    parser.add_argument("--tables", default="paper_outputs/tables")
    parser.add_argument("--interface-band", type=float, default=0.15,
                        help="band half-width in normalized ellipse radius")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--error-quantile", type=float, default=0.995)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    setup_style()
    width, height, ellipses = load_geometry(Path(args.geometry_json))
    cases = load_cases(resolve_case_paths(Path(args.root), args.models, args.case))
    reference, predictions = load_fields(cases, Path(args.reference))
    band = interface_band(reference["x"], reference["y"], ellipses,
                          args.interface_band)
    metrics = compute_metrics(cases, reference, predictions, band)
    figures, tables = Path(args.figures), Path(args.tables)
    plot_setup(width, height, ellipses, figures, args.dpi)
    plot_l2_history(cases, figures, args.dpi)
    plot_selected_fields(cases, reference, predictions, ellipses, figures,
                         args.dpi, args.error_quantile)
    plot_profiles(cases, reference, predictions, figures, tables, args.dpi)
    write_tables(cases, metrics, tables)
    print(f"All Example 5 paper outputs written to {figures} and {tables}")


if __name__ == "__main__":
    main()
