#!/usr/bin/env python3
"""Publication postprocessing for the five-network Kirchhoff plate study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = ("mlp", "chebyshev", "legendre", "gaussian_rbf", "bspline")
DISPLAY_NAMES = {
    "mlp": "Tanh MLP",
    "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN",
    "gaussian_rbf": "Gaussian RBF-KAN",
    "bspline": "B-spline KAN",
}
SHORT_NAMES = {
    "mlp": "MLP",
    "chebyshev": "Cheb.",
    "legendre": "Leg.",
    "gaussian_rbf": "RBF",
    "bspline": "B-spline",
}
COLORS = {
    "mlp": "#4C78A8",
    "chebyshev": "#F58518",
    "legendre": "#54A24B",
    "gaussian_rbf": "#E45756",
    "bspline": "#B279A2",
}


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.45,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_results(root: Path, allow_missing: bool):
    models = []
    metrics = {}
    fields = {}
    histories = {}

    case_map = {
        "mlp": root / "mlp_gauss_triangle" / "mlp",
        "chebyshev": root / "chebyshev_gauss_triangle" / "chebyshev",
        "legendre": root / "legendre_gauss_triangle" / "legendre",
        "gaussian_rbf": root / "gaussian_rbf_gauss_triangle" / "gaussian_rbf",
        "bspline": root / "bspline_gauss_triangle" / "bspline",
    }

    for model in MODEL_ORDER:
        case = case_map[model]

        required = (
            case / "metrics.json",
            case / "fields.npz",
            case / "history.csv",
        )

        if not all(path.exists() for path in required):
            if allow_missing:
                continue

            missing = [
                str(path)
                for path in required
                if not path.exists()
            ]

            raise FileNotFoundError(
                f"missing outputs for {model}: {missing}"
            )

        models.append(model)

        metrics[model] = json.loads(
            (case / "metrics.json").read_text(
                encoding="utf-8"
            )
        )

        with np.load(case / "fields.npz") as archive:
            fields[model] = {
                key: archive[key]
                for key in archive.files
            }

        with (
            case / "history.csv"
        ).open(
            encoding="utf-8",
            newline=""
        ) as handle:
            histories[model] = list(
                csv.DictReader(handle)
            )

    if not models:
        raise FileNotFoundError(
            f"no complete result folders found below {root}"
        )

    return models, metrics, fields, histories


def numeric_history(rows: list[dict[str, str]], key: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for row in rows:
        try:
            value = float(row[key])
            step = float(row["optimizer_eval"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(value) and np.isfinite(step):
            x.append(step)
            y.append(value)
    return np.asarray(x), np.asarray(y)


def set_colorbar_scientific(cbar) -> None:
    """Display every colorbar using a common scientific-notation style."""
    formatter = mpl.ticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    formatter.set_useOffset(False)
    cbar.formatter = formatter
    cbar.update_ticks()
    cbar.ax.yaxis.get_offset_text().set_fontsize(8)


def save_figure(fig: plt.Figure, output: Path, stem: str, dpi: int) -> None:
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.png", dpi=dpi)
    plt.close(fig)


def plot_training(models: list[str], histories: dict, output: Path, dpi: int) -> None:
    panels = (
        ("relative_energy_gap", r"Relative energy error"),
        ("e_v", r"Relative $L_2$ error of $\widehat w$"),
        ("e_m_xx", r"Relative $L_2$ error of $\widehat M_{xx}$"),
        ("e_m_yy", r"Relative $L_2$ error of $\widehat M_{yy}$"),
        ("e_m_xy", r"Relative $L_2$ error of $\widehat M_{xy}$"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.8), constrained_layout=True)
    axes = axes.ravel()
    for model in models:
        for axis, (key, ylabel) in zip(axes, panels):
            x, y = numeric_history(histories[model], key)
            if len(x):
                axis.semilogy(x, np.maximum(y, 1.0e-16), color=COLORS[model],
                              label=DISPLAY_NAMES[model])
            axis.set_xlabel("Optimizer evaluation")
            axis.set_ylabel(ylabel)
            axis.grid(True, which="both", alpha=0.22, linewidth=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].set_axis_off()
    fig.legend(handles, labels, loc="upper center", ncol=len(models),
               frameon=False, bbox_to_anchor=(0.5, 1.04), columnspacing=1.1)
    save_figure(fig, output, "fig_training_history", dpi)


def field_shape(data: dict[str, np.ndarray]) -> tuple[int, int]:
    shape = tuple(int(v) for v in np.asarray(data["grid_shape"]).ravel())
    if len(shape) != 2:
        raise ValueError(f"invalid grid_shape {shape}")
    return shape


def plot_combined_fields(models: list[str], fields: dict,
                         output: Path, dpi: int) -> None:
    """Plot four reference fields and the five normalized signed-error fields.

    The two reported quantities follow the paper definitions exactly:

        e_q = ||q_theta - q_ref||_2 / ||q_ref||_2,
        e_q^n(x) = (q_theta(x)-q_ref(x))/max_Omega|q_ref| * 100%.

    The relative L2 error is written inside each panel, whereas the contour
    itself displays the signed normalized error.
    """
    first = fields[models[0]]
    shape = field_shape(first)
    xy = first["xy"]
    x = xy[:, 0].reshape(shape)
    y = xy[:, 1].reshape(shape)

    quantities = (
        ("v", "v_ref", r"\widehat w", "w"),
        ("m_xx", "m_xx_ref", r"\widehat M_{xx}", "M_{xx}"),
        ("m_yy", "m_yy_ref", r"\widehat M_{yy}", "M_{yy}"),
        ("m_xy", "m_xy_ref", r"\widehat M_{xy}", "M_{xy}"),
    )

    # Reference | reference colorbar | spacer | five models | error colorbar.
    fig = plt.figure(figsize=(16.2, 10.0), constrained_layout=True)
    grid = fig.add_gridspec(
        4, 9,
        width_ratios=(1.0, 0.045, 0.16, 1.0, 1.0, 1.0, 1.0, 1.0, 0.045),
        wspace=0.05, hspace=0.08,
    )

    reference_axes = [fig.add_subplot(grid[row, 0]) for row in range(4)]
    reference_caxes = [fig.add_subplot(grid[row, 1]) for row in range(4)]
    error_axes = [
        [fig.add_subplot(grid[row, column + 3]) for column in range(5)]
        for row in range(4)
    ]
    error_caxes = [fig.add_subplot(grid[row, 8]) for row in range(4)]

    for row, (key, reference_key, symbol, metric_symbol) in enumerate(quantities):
        reference = first[reference_key].reshape(shape)
        reference_norm = max(float(np.linalg.norm(reference.ravel())), 1.0e-15)
        reference_scale = max(float(np.max(np.abs(reference))), 1.0e-15)

        predictions = {
            model: fields[model][key].reshape(shape) for model in models
        }
        signed_errors = {
            model: 100.0 * (predictions[model] - reference) / reference_scale
            for model in models
        }
        relative_l2 = {
            model: float(np.linalg.norm(
                (predictions[model] - reference).ravel()) / reference_norm)
            for model in models
        }

        ref_min = float(np.min(reference))
        ref_max = float(np.max(reference))
        if np.isclose(ref_min, ref_max):
            padding = max(abs(ref_min), 1.0) * 1.0e-12
            ref_min -= padding
            ref_max += padding
        ref_levels = np.linspace(ref_min, ref_max, 81)
        ref_plot = reference_axes[row].contourf(
            x, y, reference, levels=ref_levels, cmap="turbo")
        ref_cbar = fig.colorbar(ref_plot, cax=reference_caxes[row])
        ref_cbar.set_label(rf"${symbol}^{{\mathrm{{ref}}}}$")
        set_colorbar_scientific(ref_cbar)

        error_limit = max(
            float(np.max(np.abs(signed_errors[model]))) for model in models)
        error_limit = max(error_limit, 1.0e-15)
        error_levels = np.linspace(-error_limit, error_limit, 81)
        error_plot = None
        for column, model in enumerate(models):
            axis = error_axes[row][column]
            error_plot = axis.contourf(
                x, y, signed_errors[model], levels=error_levels,
                cmap="RdBu_r")

        if error_plot is not None:
            error_cbar = fig.colorbar(error_plot, cax=error_caxes[row])
            error_cbar.set_label(rf"$e_{{{metric_symbol}}}^n$ (\%)")
            set_colorbar_scientific(error_cbar)

        reference_axes[row].set_ylabel(r"$\eta$")
        for axis in [reference_axes[row], *error_axes[row]]:
            axis.set_aspect("equal")
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            if row == 3:
                axis.set_xlabel(r"$\xi$")
            else:
                axis.tick_params(labelbottom=False)
        for axis in error_axes[row]:
            axis.tick_params(labelleft=False)

    reference_axes[0].set_title("Navier reference", fontweight="bold")
    for column, model in enumerate(models):
        error_axes[0][column].set_title(
            DISPLAY_NAMES[model], fontweight="bold")
    save_figure(fig, output, "fig_reference_and_normalized_errors", dpi)


def plot_centerlines(models: list[str], fields: dict, output: Path, dpi: int) -> None:
    first = fields[models[0]]
    shape = field_shape(first)
    xy = first["xy"]
    x_grid = xy[:, 0].reshape(shape)
    y_grid = xy[:, 1].reshape(shape)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.35), constrained_layout=True)
    axes = axes.ravel()
    panels = (
        ("v", "v_ref", 0.50, r"$\widehat w(\xi,0.5)$"),
        ("m_xx", "m_xx_ref", 0.50, r"$\widehat M_{xx}(\xi,0.5)$"),
        ("m_yy", "m_yy_ref", 0.50, r"$\widehat M_{yy}(\xi,0.5)$"),
        # M_xy is identically zero on eta=0.5 by symmetry, so eta=0.25
        # provides a meaningful comparison of the twisting-moment profile.
        ("m_xy", "m_xy_ref", 0.25, r"$\widehat M_{xy}(\xi,0.25)$"),
    )
    panel_labels = ("(a)", "(b)", "(c)", "(d)")
    for axis, (key, reference_key, eta, ylabel), panel_label in zip(
            axes, panels, panel_labels):
        row = int(np.argmin(np.abs(y_grid[:, 0] - eta)))
        x = x_grid[row, :]
        reference = first[reference_key].reshape(shape)[row, :]
        axis.plot(x, reference, "k--", linewidth=2.0, label="Navier reference")
        for model in models:
            value = fields[model][key].reshape(shape)[row, :]
            axis.plot(x, value, color=COLORS[model], label=DISPLAY_NAMES[model])
        axis.set_xlabel(r"$\xi$")
        axis.set_ylabel(ylabel)
        axis.set_title(panel_label, loc="left", fontweight="bold")
        axis.grid(True, linestyle="--", alpha=0.28, linewidth=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07), columnspacing=1.2)
    save_figure(fig, output, "fig_field_profile_comparison", dpi)


def scientific_label(value: float) -> str:
    if value == 0.0:
        return r"$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    return rf"${mantissa:.2f}\times10^{{{exponent}}}$"


def plot_summary(models: list[str], metrics: dict, output: Path, dpi: int) -> None:
    panels = (
        ("e_v", r"$e_{w}$", r"(a) Deflection"),
        ("e_m_xx", r"$e_{M_{xx}}$", r"(b) Bending moment $M_{xx}$"),
        ("e_m_yy", r"$e_{M_{yy}}$", r"(c) Bending moment $M_{yy}$"),
        ("e_m_xy", r"$e_{M_{xy}}$", r"(d) Twisting moment $M_{xy}$"),
    )
    labels = [SHORT_NAMES[model] for model in models]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.0), constrained_layout=True)
    axes = axes.ravel()
    for axis, (key, ylabel, title) in zip(axes, panels):
        values = np.asarray([float(metrics[model][key]) for model in models])
        bars = axis.bar(np.arange(len(models)), values,
                        color=[COLORS[model] for model in models],
                        edgecolor="black", linewidth=0.7, alpha=0.96)
        axis.set_yscale("log")
        axis.set_ylabel(ylabel)
        axis.set_title(title, fontweight="bold")
        axis.set_xticks(np.arange(len(models)), labels, rotation=0)
        axis.grid(True, axis="y", which="both", linestyle="--",
                  alpha=0.38, linewidth=0.65)
        axis.set_axisbelow(True)
        positive = values[values > 0]
        if len(positive):
            axis.set_ylim(max(float(positive.min()) * 0.65, 1.0e-16),
                          float(positive.max()) * 4.0)
        for bar, value in zip(bars, values):
            axis.annotate(scientific_label(float(value)),
                          (bar.get_x() + bar.get_width()/2.0, value),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=7.0, rotation=90)
    save_figure(fig, output, "fig_summary_errors", dpi)


def write_tables(models: list[str], metrics: dict, output: Path) -> None:
    detailed_columns = [
        "model", "parameters", "training_time_s", "peak_memory_MB",
        "relative_energy_error", "e_v", "e_m_xx", "e_m_yy", "e_m_xy",
        "relative_max_deflection_error", "max_boundary_abs",
    ]
    with (output / "summary_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=detailed_columns)
        writer.writeheader()
        for model in models:
            row = {key: metrics[model].get(key, "") for key in detailed_columns}
            row["model"] = DISPLAY_NAMES[model]
            writer.writerow(row)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Performance of the five trial spaces for the simply supported Kirchhoff plate. The errors are relative $L_2$ norms.}",
        r"  \label{tab:kirchhoff_five_models}",
        r"  \begin{tabular}{lrrrrrrr}",
        r"    \toprule",
        r"    Trial space & $e_w$ & $e_{M_{xx}}$ & $e_{M_{yy}}$ & $e_{M_{xy}}$ & Time (s) & Parameters & Memory (MB) \\",
        r"    \midrule",
    ]
    for model in models:
        value = metrics[model]
        lines.append(
            f"    {DISPLAY_NAMES[model]} & "
            f"{float(value['e_v']):.4e} & "
            f"{float(value['e_m_xx']):.4e} & "
            f"{float(value['e_m_yy']):.4e} & "
            f"{float(value['e_m_xy']):.4e} & "
            f"{float(value['training_time_s']):.1f} & "
            f"{int(value['parameters']):,} & "
            f"{float(value['peak_memory_MB']):.1f} \\\\")
    lines.extend((r"    \bottomrule", r"  \end{tabular}", r"\end{table}"))
    (output / "table_kirchhoff_five_models.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results_kirchhoff_plate")
    parser.add_argument("--output", default="paper_outputs_kirchhoff_plate")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_style()
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # Remove the obsolete curvature-error figure from previous postprocessing.
    for stale in (
        "fig_curvature_xx_error_fields.png",
        "fig_curvature_xx_error_fields.pdf",
        "fig_deflection_error_fields.png",
        "fig_deflection_error_fields.pdf",
        "fig_moment_xx_error_fields.png",
        "fig_moment_xx_error_fields.pdf",
        "fig_moment_yy_error_fields.png",
        "fig_moment_yy_error_fields.pdf",
        "fig_moment_xy_error_fields.png",
        "fig_moment_xy_error_fields.pdf",
        "fig_training_history.png",
        "fig_training_history.pdf",
        "fig_centerline_comparison.png",
        "fig_centerline_comparison.pdf",
    ):
        (output / stale).unlink(missing_ok=True)
    models, metrics, fields, _histories = load_results(root, args.allow_missing)
    plot_combined_fields(models, fields, output, args.dpi)
    plot_summary(models, metrics, output, args.dpi)
    plot_centerlines(models, fields, output, args.dpi)
    write_tables(models, metrics, output)
    print(f"Saved paper outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
