#!/usr/bin/env python3
"""Paper outputs for Example 4: tables, L2 histories and selected field maps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        "axes.linewidth": 0.8, "lines.linewidth": 1.4,
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def resolve_case_paths(root: Path, models: list[str],
                       overrides: list[str]) -> dict[str, Path]:
    paths = {model: root / model for model in models}
    for item in overrides:
        if "=" not in item:
            raise ValueError("--case must have the form MODEL=/path/to/result")
        model, raw_path = item.split("=", 1)
        model = model.strip()
        if model not in MODEL_NAMES:
            raise ValueError(
                f"unknown model {model!r}; choose from {', '.join(MODEL_NAMES)}"
            )
        if model not in models:
            raise ValueError(
                f"--case supplied for {model!r}, but it is absent from --models"
            )
        paths[model] = Path(raw_path).expanduser()
    return paths


def load_cases(paths: dict[str, Path]) -> list[dict]:
    cases = []
    for model, folder in paths.items():
        required = [folder / "config.json", folder / "metrics.json",
                    folder / "history.csv", folder / "fields.npz"]
        missing = [p.name for p in required if not p.exists()]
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
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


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
                      marker=MARKERS[case["model"]], ms=3.1,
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
    save_figure(fig, out, "figure_example4_l2_history", dpi)


def finite_limits(arrays: list[np.ndarray], quantile: float = 1.0,
                  symmetric: bool = False) -> tuple[float, float]:
    values = np.concatenate([a[np.isfinite(a)] for a in arrays])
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


def resample_prediction(data: np.lib.npyio.NpzFile, name: str,
                        ref_x: np.ndarray, ref_y: np.ndarray) -> np.ndarray:
    value = np.asarray(data[name])
    x, y = np.asarray(data["x"]), np.asarray(data["y"])
    if value.shape == ref_x.shape and np.allclose(x, ref_x) and np.allclose(y, ref_y):
        return value
    from scipy.interpolate import RegularGridInterpolator
    interpolator = RegularGridInterpolator(
        (y[:, 0], x[0, :]), value, bounds_error=False, fill_value=np.nan)
    points = np.column_stack((ref_y.ravel(), ref_x.ravel()))
    return interpolator(points).reshape(ref_x.shape)


def plot_selected_fields(cases: list[dict], reference_path: Path,
                         out: Path, dpi: int, error_quantile: float) -> None:
    with np.load(reference_path, allow_pickle=False) as reference:
        ref_x, ref_y = np.asarray(reference["x"]), np.asarray(reference["y"])
        truth = {name: np.asarray(reference[name]) for name, _ in SELECTED}
        predictions: dict[str, dict[str, np.ndarray]] = {}
        for case in cases:
            with np.load(case["path"] / "fields.npz", allow_pickle=False) as data:
                predictions[case["model"]] = {
                    name: resample_prediction(data, name, ref_x, ref_y)
                    for name, _ in SELECTED}

    columns = ["reference", *[case["model"] for case in cases]]
    fig, axes = plt.subplots(2 * len(SELECTED), len(columns),
                             figsize=(16.0, 14.5), constrained_layout=True)
    field_meshes, error_meshes = [], []
    for field_index, (name, symbol) in enumerate(SELECTED):
        field_row, error_row = 2 * field_index, 2 * field_index + 1
        field_arrays = [truth[name]] + [predictions[m][name] for m in columns[1:]]
        field_limits = finite_limits(field_arrays)
        errors = [100.0 * (predictions[m][name] - truth[name])
                  / max(float(np.nanmax(np.abs(truth[name]))), 1.0e-30)
                  for m in columns[1:]]
        error_limits = finite_limits(errors, quantile=error_quantile, symmetric=True)
        for column, key in enumerate(columns):
            ax = axes[field_row, column]
            values = truth[name] if key == "reference" else predictions[key][name]
            mesh = ax.pcolormesh(ref_x, ref_y, values, shading="auto", cmap="turbo",
                                 vmin=field_limits[0], vmax=field_limits[1])
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if field_index == 0:
                ax.set_title("FEM reference" if key == "reference" else DISPLAY[key],
                             fontsize=9.5)
            if column == 0:
                ax.set_ylabel(symbol + " field", fontsize=10)
        field_meshes.append(mesh)

        axes[error_row, 0].axis("off")
        axes[error_row, 0].text(0.5, 0.5, "Normalized\nerror (%)",
                                ha="center", va="center", fontsize=9,
                                transform=axes[error_row, 0].transAxes)
        for column, key in enumerate(columns[1:], start=1):
            ax = axes[error_row, column]
            mesh = ax.pcolormesh(ref_x, ref_y, errors[column - 1], shading="auto",
                                 cmap="RdBu_r", vmin=error_limits[0],
                                 vmax=error_limits[1])
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if column == 1:
                ax.set_ylabel(symbol + " error", fontsize=10)
        error_meshes.append(mesh)

        field_bar = fig.colorbar(field_meshes[-1], ax=axes[field_row, :],
                                 location="right", shrink=0.82, pad=0.01)
        field_bar.ax.tick_params(labelsize=7)
        error_bar = fig.colorbar(error_meshes[-1], ax=axes[error_row, 1:],
                                 location="right", shrink=0.82, pad=0.01)
        error_bar.set_label("%", fontsize=8)
        error_bar.ax.tick_params(labelsize=7)
    save_figure(fig, out, "figure_example4_selected_fields_and_errors", dpi)


def best_value(cases: list[dict], field: str) -> float:
    return min(float(case["metrics"][f"relative_l2_{field}"]) for case in cases)


def error_cell(case: dict, field: str, cases: list[dict]) -> str:
    value = 100.0 * float(case["metrics"][f"relative_l2_{field}"])
    best = 100.0 * best_value(cases, field)
    text = f"{value:.3f}"
    return f"\\textbf{{{text}}}" if np.isclose(value, best) else text


def write_tables(cases: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    csv_fields = [name for name, _ in FIELDS]
    with (out / "example4_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "basis_count", "parameters", "time_s",
                         *[f"relative_l2_{name}" for name in csv_fields]])
        for case in cases:
            m = case["metrics"]
            writer.writerow([case["model"], m.get("basis_count", 0),
                             m["parameters"], m["training_time_s"],
                             *[m[f"relative_l2_{name}"] for name in csv_fields]])

    def table(fields: tuple[tuple[str, str], ...], caption: str,
              label: str) -> list[str]:
        lines = [
            "% Generated by postprocess_paper.py.",
            "\\begin{table}[htbp]", "  \\centering",
            f"  \\caption{{{caption}}}", f"  \\label{{{label}}}",
            "  \\resizebox{\\textwidth}{!}{%",
            "  \\begin{tabular}{lccc" + "c" * len(fields) + "}",
            "    \\toprule",
            "    Network & $K$ & Parameters & Time (s) & "
            + " & ".join(symbol for _, symbol in fields) + " \\\\",
            "    \\midrule",
        ]
        for case in cases:
            m = case["metrics"]
            k = "--" if case["model"] == "mlp" else str(m["basis_count"])
            cells = " & ".join(error_cell(case, name, cases) for name, _ in fields)
            lines.append(f"    {DISPLAY[case['model']]} & {k} & {m['parameters']} & "
                         f"{m['training_time_s']:.1f} & {cells} \\\\")
        lines += ["    \\bottomrule", "  \\end{tabular}}%", "\\end{table}"]
        return lines

    compact = table(
        SELECTED,
        "Porous plate with three elliptic cavities: full-field relative "
        "$L_2$ errors (\\%) for the three representative quantities.",
        "tab:example4_compact")
    full = table(
        FIELDS,
        "Porous plate with three elliptic cavities: full-field relative "
        "$L_2$ errors (\\%) for all displacement, strain and stress components.",
        "tab:example4_full")
    (out / "example4_metrics_compact.tex").write_text(
        "\n".join(compact) + "\n", encoding="utf-8")
    (out / "example4_metrics_full.tex").write_text(
        "\n".join(full) + "\n", encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", default="results")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES),
                        choices=MODEL_NAMES,
                        help="models included in figures and tables")
    parser.add_argument(
        "--case", action="append", default=[], metavar="MODEL=PATH",
        help="override one result directory; may be supplied repeatedly",
    )
    parser.add_argument("--reference", default="reference/porous_comsol_reference.npz")
    parser.add_argument("--figures", default="paper_outputs/figures")
    parser.add_argument("--tables", default="paper_outputs/tables")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--error-quantile", type=float, default=0.995)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    setup_style()
    paths = resolve_case_paths(Path(args.root), args.models, args.case)
    cases = load_cases(paths)
    write_tables(cases, Path(args.tables))
    plot_l2_history(cases, Path(args.figures), args.dpi)
    plot_selected_fields(cases, Path(args.reference), Path(args.figures),
                         args.dpi, args.error_quantile)
    print(f"Paper outputs written to {args.figures} and {args.tables}")


if __name__ == "__main__":
    main()
