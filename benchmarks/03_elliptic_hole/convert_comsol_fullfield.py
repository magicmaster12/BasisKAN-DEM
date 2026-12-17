from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    data = np.genfromtxt(
        args.input,
        delimiter=",",
        comments="%",
        dtype=float,
    )

    data = np.atleast_2d(data)

    if data.shape[1] < 6:
        raise ValueError(
            "COMSOL file must contain at least six columns: "
            "x,y,sxx,syy,sxy,von_mises"
        )

    # 只取需要的前六列
    data = data[:, :6]

    # 坐标必须有效；孔内应力可以是NaN
    valid_coordinates = (
        np.isfinite(data[:, 0])
        & np.isfinite(data[:, 1])
    )
    data = data[valid_coordinates]

    x_data = data[:, 0]
    y_data = data[:, 1]

    unique_x = np.unique(x_data)
    unique_y = np.unique(y_data)

    nx = len(unique_x)
    ny = len(unique_y)

    print(f"Grid size: nx={nx}, ny={ny}")
    print(f"Rows: {len(data)}")

    # 检查是否误导出了多个lambda
    coordinate_pairs = np.column_stack(
        (x_data, y_data)
    )

    unique_pairs = np.unique(
        coordinate_pairs,
        axis=0,
    )

    if len(unique_pairs) != len(data):
        raise ValueError(
            "Repeated coordinates detected. "
            "You probably exported multiple lambda values. "
            "Select only lambda=1 in COMSOL."
        )

    x_grid, y_grid = np.meshgrid(
        unique_x,
        unique_y,
    )

    shape = (ny, nx)

    sxx = np.full(shape, np.nan)
    syy = np.full(shape, np.nan)
    sxy = np.full(shape, np.nan)
    von_mises = np.full(shape, np.nan)

    ix = np.searchsorted(
        unique_x,
        x_data,
    )
    iy = np.searchsorted(
        unique_y,
        y_data,
    )

    sxx[iy, ix] = data[:, 2]
    syy[iy, ix] = data[:, 3]
    sxy[iy, ix] = data[:, 4]
    von_mises[iy, ix] = data[:, 5]

    mask = (
        np.isfinite(sxx)
        & np.isfinite(syy)
        & np.isfinite(sxy)
        & np.isfinite(von_mises)
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        args.output,
        x_m=x_grid,
        y_m=y_grid,
        mask=mask,
        sxx_pa=sxx,
        syy_pa=syy,
        sxy_pa=sxy,
        von_mises_pa=von_mises,
    )

    print(f"Valid material points: {mask.sum()}")
    print(f"Hole/outside points: {(~mask).sum()}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()