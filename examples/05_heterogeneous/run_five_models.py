#!/usr/bin/env python3
"""Run the five paper models sequentially with one common configuration."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MODEL_NAMES = ("chebyshev", "legendre", "gaussian_rbf", "bspline", "mlp")


def without_option(arguments: list[str], option: str) -> list[str]:
    """Remove ``--option value`` and ``--option=value`` from forwarded args."""
    cleaned: list[str] = []
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item == option:
            index += 2
            continue
        if item.startswith(option + "="):
            index += 1
            continue
        cleaned.append(item)
        index += 1
    return cleaned


def parse_arguments() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES,
                        default=list(MODEL_NAMES),
                        help="subset of paper models to run")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="additional checkpoint interval within Adam and L-BFGS; "
                             "0 keeps only stage-boundary checkpoints")
    parser.add_argument("--no-save-checkpoints", action="store_true",
                        help="disable checkpoints in the single-model solver")
    parser.add_argument("--legendre-lbfgs-steps", type=int, default=None,
                        help="override --lbfgs-steps only for Legendre KAN")
    return parser.parse_known_args()


def main() -> None:
    args, extra = parse_arguments()
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be non-negative")
    if args.legendre_lbfgs_steps is not None and args.legendre_lbfgs_steps < 0:
        raise ValueError("--legendre-lbfgs-steps must be non-negative")
    script = Path(__file__).with_name("solve_heterogeneous_kan_dem.py")
    checkpoint_args = ["--checkpoint-every", str(args.checkpoint_every)]
    if args.no_save_checkpoints:
        checkpoint_args.append("--no-save-checkpoints")
    for model in args.models:
        output = Path(args.results) / model
        if args.skip_existing and (output / "metrics.json").exists():
            manifest = output / "checkpoints" / "manifest.json"
            if args.no_save_checkpoints or manifest.exists():
                print(f"Skip completed case: {model}")
                continue
            raise RuntimeError(
                f"{output} is complete but has no checkpoint manifest. "
                "Use a new --results directory to regenerate checkpoints, "
                "or pass --no-save-checkpoints if the old result is intentional."
            )
        model_extra = list(extra)
        if model == "legendre" and args.legendre_lbfgs_steps is not None:
            model_extra = without_option(model_extra, "--lbfgs-steps")
            model_extra.extend(["--lbfgs-steps", str(args.legendre_lbfgs_steps)])
        command = [sys.executable, "-u", str(script), "--model", model,
                   "--output", str(output), *checkpoint_args, *model_extra]
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
