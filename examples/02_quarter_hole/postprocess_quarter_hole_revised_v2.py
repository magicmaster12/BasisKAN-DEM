#!/usr/bin/env python3
"""Unified paper post-processing for all five quarter-hole runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.0,
    "axes.labelsize": 11,
    "axes.titlesize": 15,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.facecolor": "white",
})


MODELS = ("mlp", "chebyshev", "legendre", "gaussian_rbf", "bspline")
DISPLAY = {
    "mlp": "MLP", "chebyshev": "Chebyshev KAN",
    "legendre": "Legendre KAN", "gaussian_rbf": "Gaussian RBF-KAN",
    "bspline": "B-spline KAN"}
COLORS = {name: color for name, color in zip(
    MODELS, ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"))}
MARKERS = {
    "mlp": "v", "chebyshev": "o", "legendre": "s",
    "gaussian_rbf": "^", "bspline": "D"}
FIELDS = ("u1", "u2", "e11", "e22", "e12", "s11", "s22", "s12")
SYMBOLS = {
    "u1": r"$u_1$", "u2": r"$u_2$", "e11": r"$\varepsilon_{11}$",
    "e22": r"$\varepsilon_{22}$", "e12": r"$\varepsilon_{12}$",
    "s11": r"$\sigma_{11}$", "s22": r"$\sigma_{22}$",
    "s12": r"$\sigma_{12}$"}


def load_results(root: Path) -> tuple[dict, dict, dict, dict]:
    metrics, fields, holes, histories = {}, {}, {}, {}
    for model in MODELS:
        folder = root / model
        required = [folder / "metrics.json", folder / "fields.npz",
                    folder / "hole_profile.npz", folder / "history.csv"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"missing outputs for {model}: {missing}")
        metrics[model] = json.loads(required[0].read_text(encoding="utf-8"))
        fields[model] = dict(np.load(required[1]))
        holes[model] = dict(np.load(required[2]))
        with required[3].open(encoding="utf-8") as handle:
            histories[model] = list(csv.DictReader(handle))
    return metrics, fields, holes, histories


def scientific_colorbar(colorbar, vmin: float, vmax: float,
                        tick_count: int = 6) -> None:
    """Use complete, evenly spaced physical-value ticks on a colorbar."""
    ticks = np.linspace(vmin, vmax, tick_count)
    colorbar.set_ticks(ticks)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-2, 2))
    formatter.set_useOffset(False)
    colorbar.formatter = formatter
    colorbar.update_ticks()


def plot_fields(fields: dict, output: Path, dpi: int,
                error_percentile: float) -> None:
    """Plot FEM references and normalized signed errors.

    The reported error definition is unchanged.  Only the displayed colour
    range is clipped symmetrically at a robust percentile so a few boundary
    outliers cannot wash out the interior error pattern.
    """
    figure = plt.figure(figsize=(18.2, 20.0))
    grid = figure.add_gridspec(
        len(FIELDS), 9,
        width_ratios=[1, 0.048, 0.20, 1, 1, 1, 1, 1, 0.048],
        hspace=0.20, wspace=0.16)
    first = fields[MODELS[0]]
    x, y, mask = first["x"], first["y"], first["mask"].astype(bool)
    for row, name in enumerate(FIELDS):
        reference = np.ma.masked_where(~mask, first[f"reference_{name}"])
        ref_min, ref_max = float(reference.min()), float(reference.max())
        if np.isclose(ref_min, ref_max):
            padding = max(abs(ref_min), 1.0) * 1.0e-12
            ref_min, ref_max = ref_min - padding, ref_max + padding
        # A linear normalization keeps equal data increments equally spaced.
        # TwoSlopeNorm is reserved for the signed-error maps below.
        ref_norm = Normalize(vmin=ref_min, vmax=ref_max)
        ax_ref = figure.add_subplot(grid[row, 0])
        image_ref = ax_ref.pcolormesh(x, y, reference, shading="auto",
                                      cmap="turbo", norm=ref_norm)
        cax_ref = figure.add_subplot(grid[row, 1])
        ref_colorbar = figure.colorbar(image_ref, cax=cax_ref)
        scientific_colorbar(ref_colorbar, ref_min, ref_max, tick_count=6)
        cax_ref.tick_params(labelsize=7, pad=2)
        cax_ref.yaxis.get_offset_text().set_fontsize(7)
        cax_ref.set_ylabel(SYMBOLS[name] + " reference", fontsize=8,
                           labelpad=3)

        error_arrays = [np.ma.masked_where(
            ~mask, fields[model][f"normalized_signed_error_{name}"])
                        for model in MODELS]
        finite_absolute = np.concatenate([
            np.abs(np.asarray(array.compressed(), dtype=float))
            for array in error_arrays if array.count()])
        limit = float(np.nanpercentile(finite_absolute, error_percentile))
        limit = max(limit, 1.0e-12)
        error_norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        image_error = None
        for column, (model, error) in enumerate(zip(MODELS, error_arrays), start=3):
            axis = figure.add_subplot(grid[row, column])
            image_error = axis.pcolormesh(x, y, error, shading="auto",
                                           cmap="RdBu_r", norm=error_norm)
            axis.set_aspect("equal")
            axis.set_xlim(x.min(), x.max())
            axis.set_ylim(y.min(), y.max())
            if row == 0:
                axis.set_title(DISPLAY[model], fontsize=12,
                               fontweight="bold", pad=7)
            if column != 3:
                axis.set_yticklabels([])
            if row != len(FIELDS) - 1:
                axis.set_xticklabels([])
            else:
                axis.set_xlabel(r"$x$")
        ax_ref.set_aspect("equal")
        ax_ref.set_ylabel(r"$y$" + "\n" + SYMBOLS[name])
        if row != len(FIELDS) - 1:
            ax_ref.set_xticklabels([])
        else:
            ax_ref.set_xlabel(r"$x$")
        if row == 0:
            ax_ref.set_title("FEM reference", fontsize=12,
                             fontweight="bold", pad=7)
        cax_error = figure.add_subplot(grid[row, 8])
        colorbar = figure.colorbar(image_error, cax=cax_error)
        colorbar.ax.tick_params(labelsize=7, pad=2)
        colorbar.set_label("normalized signed error (%)", fontsize=8)
    figure.savefig(output / "fig_reference_and_normalized_errors.png",
                   dpi=dpi, bbox_inches="tight")
    figure.savefig(output / "fig_reference_and_normalized_errors.pdf",
                   bbox_inches="tight")
    plt.close(figure)


def plot_summary(metrics: dict, output: Path, dpi: int) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(14.8, 7.6),
                               constrained_layout=True)
    for axis, name in zip(axes.flat, FIELDS):
        values = [metrics[model][f"relative_l2_{name}"] for model in MODELS]
        bars = axis.bar(range(len(MODELS)), values,
                        color=[COLORS[model] for model in MODELS],
                        edgecolor="black", linewidth=0.9, alpha=0.82,
                        zorder=3)
        axis.set_yscale("log")
        axis.set_title(SYMBOLS[name], fontsize=15, fontweight="bold", pad=8)
        axis.set_xticks(range(len(MODELS)), ["MLP", "Cheb.", "Leg.", "RBF", "B-spl."],
                        rotation=25, ha="right")
        for label in axis.get_xticklabels():
            label.set_fontweight("bold")
        axis.set_ylabel(r"Relative $L_2$ error", fontweight="bold")
        axis.grid(axis="y", color="0.78", linestyle="--", linewidth=0.65,
                  alpha=0.7, which="both", zorder=0)
        positive = np.asarray(values)[np.asarray(values) > 0.0]
        lower = float(positive.min()) / 1.65
        upper = float(positive.max()) * 2.8
        axis.set_ylim(lower, upper)
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.2e}",
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", rotation=0,
                fontsize=7.5, fontweight="bold", clip_on=True)
    figure.savefig(output / "fig_summary_errors.png", dpi=dpi,
                   bbox_inches="tight")
    figure.savefig(output / "fig_summary_errors.pdf", bbox_inches="tight")
    plt.close(figure)


def history_xy(rows: list[dict], field: str) -> tuple[np.ndarray, np.ndarray]:
    x_values, y_values = [], []
    adam_max = max((int(float(row["optimizer_evaluation"])) for row in rows
                    if row["stage"] == "adam"), default=0)
    for row in rows:
        raw = row.get(f"relative_l2_{field}", "")
        if raw == "":
            continue
        x = int(float(row["optimizer_evaluation"]))
        if row["stage"] == "lbfgs":
            x += adam_max
        x_values.append(x)
        y_values.append(float(raw))
    return np.asarray(x_values), np.asarray(y_values)


def adam_switch(rows: list[dict]) -> int:
    return max((int(float(row["optimizer_evaluation"])) for row in rows
                if row.get("stage", "").lower() == "adam"), default=0)


def plot_histories(histories: dict, output: Path, dpi: int) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(15.2, 7.8),
                               constrained_layout=True)
    switches = [adam_switch(histories[model]) for model in MODELS]
    switch = int(round(float(np.median([value for value in switches if value]))))
    common_max_step = 0

    for model in MODELS:
        x_reference, _ = history_xy(
            histories[model],
            FIELDS[0],
        )

        if x_reference.size:
            common_max_step = max(
                common_max_step,
                int(x_reference[-1]),
            )

    for panel, (axis, name) in enumerate(zip(axes.flat, FIELDS)):
        for model in MODELS:
            x, y = history_xy(histories[model], name)
            if x.size:
                markevery = max(1, x.size // 10)
                axis.plot(
                    x, y, color=COLORS[model], lw=1.65,
                    marker=MARKERS[model], markersize=4.2,
                    markerfacecolor=COLORS[model],
                    markeredgecolor="white", markeredgewidth=0.35,
                    markevery=markevery, label=DISPLAY[model], zorder=3)

                if model == "bspline" and x[-1] < common_max_step:
                    axis.plot(
                        [x[-1], common_max_step],
                        [y[-1], y[-1]],
                        color=COLORS[model],
                        linestyle="--",
                        linewidth=1.45,
                        alpha=0.90,
                        zorder=3,
                    )
        if switch:
            axis.axvline(switch, color="0.35", linestyle="--",
                         linewidth=1.25, zorder=2)
        axis.set_yscale("log")
        axis.set_title(SYMBOLS[name], fontsize=15, fontweight="bold", pad=7)
        axis.set_xlabel("Optimization step", fontweight="bold")
        axis.set_ylabel(r"Relative $L_2$ error", fontweight="bold")
        axis.grid(which="major", color="0.72", linestyle="--",
                  linewidth=0.65, alpha=0.70)
        if common_max_step:
            axis.set_xlim(right=common_max_step)
            
        axis.grid(which="minor", color="0.82", linestyle=":",
                  linewidth=0.55, alpha=0.65)
        if panel == 0:
            axis.legend(loc="upper right", frameon=True, fancybox=False,
                        framealpha=0.90, edgecolor="0.55", borderpad=0.35,
                        handlelength=2.2, labelspacing=0.30)
    figure.savefig(output / "fig_error_histories.png", dpi=dpi,
                   bbox_inches="tight")
    figure.savefig(output / "fig_error_histories.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_hole_profiles(holes: dict, output: Path, dpi: int) -> None:
    stress_fields = ("s11", "s22", "s12")
    figure, axes = plt.subplots(3, 5, figsize=(16.0, 8.7),
                               sharex=True, constrained_layout=True)
    for row, name in enumerate(stress_fields):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            profile = holes[model]
            angle = profile["theta"] * 180.0 / np.pi
            markevery = max(1, angle.size // 12)
            axis.plot(
                angle, profile[f"reference_{name}"], color="black",
                linestyle="--", linewidth=1.8, marker="o", markersize=3.7,
                markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=0.7, markevery=markevery,
                label="FEM", zorder=3)
            axis.plot(
                angle, profile[name], color=COLORS[model], linewidth=1.65,
                marker=MARKERS[model], markersize=4.0,
                markerfacecolor=COLORS[model], markeredgecolor="white",
                markeredgewidth=0.35, markevery=markevery,
                label="Prediction", zorder=4)
            if row == 0:
                axis.set_title(DISPLAY[model], fontsize=12,
                               fontweight="bold", pad=7)
            if column == 0:
                axis.set_ylabel(SYMBOLS[name], fontsize=12,
                                fontweight="bold")
            if row == len(stress_fields) - 1:
                axis.set_xlabel(r"Hole angle $\theta$ (deg)",
                                fontweight="bold")
            axis.set_xlim(0.0, 90.0)
            axis.grid(which="major", color="0.76", linestyle="--",
                      linewidth=0.65, alpha=0.7)
            axis.grid(which="minor", color="0.86", linestyle=":",
                      linewidth=0.5, alpha=0.6)
            axis.minorticks_on()
            if row == 0 and column == 0:
                axis.legend(loc="best", frameon=True, fancybox=False,
                            framealpha=0.90, edgecolor="0.55")
    figure.savefig(output / "fig_hole_stress_profiles.png", dpi=dpi,
                   bbox_inches="tight")
    figure.savefig(output / "fig_hole_stress_profiles.pdf", bbox_inches="tight")
    plt.close(figure)


def write_tables(metrics: dict, output: Path) -> None:
    columns = ["model", *[f"relative_l2_{name}" for name in FIELDS],
               "training_time_s", "parameters", "peak_gpu_memory_mb"]
    with (output / "summary_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for model in MODELS:
            writer.writerow({"model": DISPLAY[model],
                             **{key: metrics[model][key] for key in columns[1:]}})

    header = (r"Trial space & $e_{u_1}$ & $e_{u_2}$ & $e_{\varepsilon_{11}}$ & "
              r"$e_{\varepsilon_{22}}$ & $e_{\varepsilon_{12}}$ & "
              r"$e_{\sigma_{11}}$ & $e_{\sigma_{22}}$ & $e_{\sigma_{12}}$ & "
              r"Time (s) & Params & Memory (MB) \\")
    lines = [r"\begin{table}[htbp]", r"  \centering",
             r"  \caption{Performance of the five trial spaces for the quarter plate with a circular hole.}",
             r"  \label{tab:quarter_hole_five_models}",
             r"  \resizebox{\textwidth}{!}{%",
             r"  \begin{tabular}{lrrrrrrrrrrr}", r"    \toprule",
             "    " + header, r"    \midrule"]
    for model in MODELS:
        item = metrics[model]
        values = [item[f"relative_l2_{name}"] for name in FIELDS]
        row = (f"    {DISPLAY[model]} & " + " & ".join(f"{v:.3e}" for v in values) +
               f" & {item['training_time_s']:.1f} & {item['parameters']:,} & "
               f"{item['peak_gpu_memory_mb']:.1f} " + r"\\")
        lines.append(row)
    lines.extend([r"    \bottomrule", r"  \end{tabular}%", r"  }",
                  r"\end{table}", ""])
    (output / "table_quarter_hole_five_models.tex").write_text(
        "\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", default="results_quarter_hole")
    parser.add_argument("--output", default="paper_outputs_quarter_hole")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--error-percentile", type=float, default=99.0,
        help=("symmetric colour limit percentile for normalized signed-error "
              "maps; this changes display clipping only, not the error data"))
    args = parser.parse_args()
    if not 90.0 <= args.error_percentile <= 100.0:
        raise ValueError("--error-percentile must lie between 90 and 100")
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metrics, fields, holes, histories = load_results(root)
    plot_fields(fields, output, args.dpi, args.error_percentile)
    plot_summary(metrics, output, args.dpi)
    plot_histories(histories, output, args.dpi)
    plot_hole_profiles(holes, output, args.dpi)
    write_tables(metrics, output)
    print(f"Saved paper outputs to {output}")


if __name__ == "__main__":
    main()
