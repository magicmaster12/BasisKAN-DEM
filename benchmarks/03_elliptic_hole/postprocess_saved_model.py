from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from train_ellipse_plate import (
    Config,
    Geometry,
    Material,
    build_model,
    compare_reference,
    load_fem_hole,
    load_fem_tip,
    save_fields,
)


def read_training_time(history_path: Path) -> float:
    if not history_path.is_file():
        return 0.0

    with history_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        return 0.0

    return float(rows[-1].get("wall_time_s", 0.0))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--fem-hole",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--fem-tip",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--device",
        default="cuda",
    )

    args = parser.parse_args()

    result_dir = args.result_dir.expanduser().resolve()
    fem_hole_path = args.fem_hole.expanduser().resolve()
    fem_tip_path = args.fem_tip.expanduser().resolve()

    print(f"Result directory: {result_dir}", flush=True)
    print(f"FEM hole file : {fem_hole_path}", flush=True)
    print(f"FEM tip file  : {fem_tip_path}", flush=True)

    config_path = result_dir / "config.json"
    checkpoint_path = result_dir / "model.pt"

    if not config_path.is_file():
        raise FileNotFoundError(f"{config_path} not found")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{checkpoint_path} not found")

    if not fem_hole_path.is_file():
        raise FileNotFoundError(f"{fem_hole_path} not found")

    if not fem_tip_path.is_file():
        raise FileNotFoundError(f"{fem_tip_path} not found")

    config_values = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    # 保证输出仍然写回原结果目录
    config_values["output"] = str(result_dir)
    config_values["device"] = args.device

    cfg = Config(**config_values)

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    dtype = (
        torch.float64
        if cfg.dtype == "float64"
        else torch.float32
    )

    geometry = Geometry(aspect=cfg.aspect)

    material = Material(
        young_pa=cfg.young_pa,
        poisson=cfg.poisson,
        displacement_scale_m=cfg.displacement_m,
    )

    # 这里调用训练脚本中同一个 build_model，
    # 确保 ChebyPINN、degree 和硬边界约束完全一致
    model = build_model(cfg, geometry).to(
        device=device,
        dtype=dtype,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Model loaded successfully.", flush=True)

    # 重新输出场结果，同时计算硬边界和孔边界牵引误差
    diagnostics = save_fields(
        model=model,
        cfg=cfg,
        geometry=geometry,
        material=material,
        output=result_dir,
        device=device,
        dtype=dtype,
    )

    # 直接在FEM参考点上计算，不对现有CSV进行插值
    reference_metrics = compare_reference(
        model=model,
        cfg=cfg,
        geometry=geometry,
        material=material,
        output=result_dir,
        device=device,
        dtype=dtype,
        fem_hole=load_fem_hole(fem_hole_path),
        fem_tip=load_fem_tip(fem_tip_path),
    )

    metrics = {
        "config": config_values,
        "parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "training_time_s": read_training_time(
            result_dir / "history.csv"
        ),
        **diagnostics,
        **reference_metrics,
    }

    metrics_path = result_dir / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nReference errors:", flush=True)

    for key, value in reference_metrics.items():
        print(f"  {key}: {value}", flush=True)

    print(f"\nSaved: {metrics_path}", flush=True)
    print(
        f"Saved: {result_dir / 'hole_fem_comparison.csv'}",
        flush=True,
    )
    print(
        f"Saved: {result_dir / 'tip_fem_comparison.csv'}",
        flush=True,
    )


if __name__ == "__main__":
    main()