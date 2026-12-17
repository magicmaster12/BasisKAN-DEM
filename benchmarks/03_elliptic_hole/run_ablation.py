#!/usr/bin/env python3
"""Sequentially run matched-capacity basis ablations on one GPU."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from KAN_NN import NETWORK_NAMES


DEFAULT_BASES = (
    "chebyshev", "gaussian_rbf", "bspline",
    "jacobi11", "jacobi22", "jacobi33",
    "legendre", "hermite", "laguerre", "bessel", "taylor",
    "fourier", "wavelet", "mlp",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bases", nargs="+", choices=NETWORK_NAMES, default=DEFAULT_BASES)
    parser.add_argument("--basis-counts", nargs="+", type=int, default=(4, 6, 8))
    parser.add_argument("--aspects", nargs="+", type=float, default=(1.0,))
    parser.add_argument("--out-root", type=Path, default=Path("results"))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--n-points", type=int, default=20000)
    parser.add_argument("--adam-steps", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=1000)
    parser.add_argument("--bc-mode", choices=("clamped_top_bottom", "symmetric_uniaxial"),
                        default="clamped_top_bottom")
    parser.add_argument("--equilibrium-weight", type=float, default=1.0e-4)
    parser.add_argument("--traction-weight", type=float, default=1.0e-3)
    parser.add_argument("--fem-hole", type=Path)
    parser.add_argument("--fem-tip", type=Path)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=())
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    solver = Path(__file__).with_name("train_ellipse_plate.py")
    failures = []
    for aspect in args.aspects:
        for count in args.basis_counts:
            for basis in args.bases:
                output = args.out_root/f"aspect_{aspect:g}"/f"{basis}_k{count}"
                if args.skip_existing and (output/"metrics.json").exists():
                    print(f"Skip {output}", flush=True)
                    continue
                command = [
                    sys.executable, "-u", str(solver),
                    "--basis", basis, "--basis-count", str(count),
                    "--aspect", str(aspect), "--device", args.device,
                    "--width", str(args.width), "--depth", str(args.depth),
                    "--n-points", str(args.n_points),
                    "--adam-steps", str(args.adam_steps),
                    "--lbfgs-steps", str(args.lbfgs_steps),
                    "--bc-mode", args.bc_mode,
                    "--equilibrium-weight", str(args.equilibrium_weight),
                    "--traction-weight", str(args.traction_weight),
                    "--output", str(output),
                ]
                if args.fem_hole:
                    command += ["--fem-hole", str(args.fem_hole)]
                if args.fem_tip:
                    command += ["--fem-tip", str(args.fem_tip)]
                command += list(args.extra)
                print("RUN", " ".join(command), flush=True)
                result = subprocess.run(command, check=False)
                if result.returncode:
                    failures.append((str(output), result.returncode))
    if failures:
        raise SystemExit(f"Failed cases: {failures}")


if __name__ == "__main__":
    main()

