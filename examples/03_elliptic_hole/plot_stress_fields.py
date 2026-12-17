from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


FIELDS = (
    ("sxx_pa", r"$\sigma_{xx}$", "RdBu_r", True),
    ("syy_pa", r"$\sigma_{yy}$", "RdBu_r", True),
    ("sxy_pa", r"$\sigma_{xy}$", "RdBu_r", True),
    ("von_mises_pa", r"$\sigma_{\rm vM}$", "turbo", False),
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=350,
    )
    parser.add_argument(
        "--clip-percentile",
        type=float,
        default=100.0,
        help="100表示不截断；99.5可抑制极少数异常峰值",
    )

    args = parser.parse_args()

    result_dir = args.result_dir.expanduser().resolve()
    field_path = result_dir / "fields.npz"
    config_path = result_dir / "config.json"

    if not field_path.is_file():
        raise FileNotFoundError(field_path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    data = np.load(field_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    x = data["x_m"]
    y = data["y_m"]
    mask = data["mask"].astype(bool)

    aspect = float(config["aspect"])
    basis_count = int(
        config.get(
            "basis_count",
            int(config.get("degree", 4)) + 1,
        )
    )
    degree = int(config.get("degree", basis_count - 1))

    # 根据保存网格范围确定板尺寸
    half_width = max(
        abs(np.nanmin(x)),
        abs(np.nanmax(x)),
    )
    half_height = max(
        abs(np.nanmin(y)),
        abs(np.nanmax(y)),
    )

    # 从mask估计孔的长短半轴
    inside_hole = ~mask

    if np.any(inside_hole):
        hole_x = x[inside_hole]
        hole_y = y[inside_hole]

        hole_a = np.max(np.abs(hole_x))
        hole_b = np.max(np.abs(hole_y))
    else:
        # 仅作为备用值
        hole_a = 0.5 * half_width
        hole_b = hole_a * aspect

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(6.4, 18),
        layout="constrained",
    )

    for ax, (field_name, symbol, cmap_name, symmetric) in zip(
        axes,
        FIELDS,
    ):
        values = np.asarray(
            data[field_name],
            dtype=float,
        ).copy()

        values[~mask] = np.nan

        finite = values[np.isfinite(values)]

        if finite.size == 0:
            raise ValueError(
                f"No finite values in {field_name}"
            )

        if symmetric:
            limit = np.percentile(
                np.abs(finite),
                args.clip_percentile,
            )

            vmin = -limit
            vmax = limit
        else:
            vmin = 0.0
            vmax = np.percentile(
                finite,
                args.clip_percentile,
            )

        contour = ax.pcolormesh(
            x,
            y,
            values,
            shading="auto",
            cmap=cmap_name,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )

        hole = Ellipse(
            (0.0, 0.0),
            width=2.0 * hole_a,
            height=2.0 * hole_b,
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(hole)

        colorbar = fig.colorbar(
            contour,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )
        colorbar.set_label("Pa")

        ax.set_aspect("equal")
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_height, half_height)

        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$y$ (m)")
        ax.set_title(symbol)

    fig.suptitle(
        rf"ChebyKAN-DEM stress fields, "
        rf"$\lambda={aspect:g}$, "
        rf"degree={degree}, $K={basis_count}$",
        fontsize=15,
    )

    save_path = (
        result_dir
        / "stress_fields_chebyshev.png"
    )

    fig.savefig(
        save_path,
        dpi=args.dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {save_path}", flush=True)


if __name__ == "__main__":
    main()