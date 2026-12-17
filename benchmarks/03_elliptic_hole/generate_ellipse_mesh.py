#!/usr/bin/env python3
"""Generate a body-fitted P1 Gmsh mesh for the square plate with an ellipse."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aspect", type=float, required=True)
    parser.add_argument("--half-width", type=float, default=1.0)
    parser.add_argument("--half-height", type=float, default=1.0)
    parser.add_argument("--hole-a", type=float, default=0.5)
    parser.add_argument("--h-tip", type=float, default=0.002)
    parser.add_argument("--h-hole", type=float, default=0.005)
    parser.add_argument("--h-far", type=float, default=0.04)
    parser.add_argument("--tip-radius", type=float, default=0.08)
    parser.add_argument("--transition-distance", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if not 0.0 < args.aspect <= 1.0:
        raise ValueError("aspect must lie in (0,1]")
    if not 0.0 < args.h_tip <= args.h_hole <= args.h_far:
        raise ValueError("require 0 < h_tip <= h_hole <= h_far")

    try:
        import gmsh
    except ImportError as error:
        raise RuntimeError("Install Gmsh first: pip install gmsh") from error

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    a = args.hole_a
    b = a * args.aspect

    gmsh.initialize()
    try:
        gmsh.model.add(f"ellipse_plate_lambda_{args.aspect:g}")
        rectangle = gmsh.model.occ.addRectangle(
            -args.half_width,
            -args.half_height,
            0.0,
            2.0*args.half_width,
            2.0*args.half_height,
        )
        ellipse = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, a, b)
        surfaces, _ = gmsh.model.occ.cut(
            [(2, rectangle)], [(2, ellipse)], removeObject=True, removeTool=True
        )
        gmsh.model.occ.synchronize()
        surface_tags = [tag for dimension, tag in surfaces if dimension == 2]
        if len(surface_tags) != 1:
            raise RuntimeError(f"expected one material surface, found {surface_tags}")

        boundary = gmsh.model.getBoundary(surfaces, oriented=False, recursive=False)
        curve_tags = sorted({tag for dimension, tag in boundary if dimension == 1})
        # OpenCASCADE的包围盒包含几何容差。
        # 接触方板边界的是外边界，其余边界为椭圆孔边界。
        tolerance = 1.0e-6 * max(
            args.half_width,
            args.half_height,
            1.0,
        )

        hole_curves = []
        outer_curves = []

        for tag in curve_tags:
            xmin, ymin, _, xmax, ymax, _ = (
                gmsh.model.getBoundingBox(1, tag)
            )

            touches_outer_box = (
                xmin <= -args.half_width + tolerance
                or xmax >= args.half_width - tolerance
                or ymin <= -args.half_height + tolerance
                or ymax >= args.half_height - tolerance
            )

            if touches_outer_box:
                outer_curves.append(tag)
            else:
                hole_curves.append(tag)

        if not hole_curves:
            boxes = {
                tag: gmsh.model.getBoundingBox(1, tag)
                for tag in curve_tags
            }
            raise RuntimeError(
                "failed to identify the elliptical-hole boundary; "
                f"curve bounding boxes: {boxes}"
            )

        if not outer_curves:
            raise RuntimeError(
                "failed to identify the outer plate boundary"
            )

        material_group = gmsh.model.addPhysicalGroup(2, surface_tags)
        gmsh.model.setPhysicalName(2, material_group, "material")
        hole_group = gmsh.model.addPhysicalGroup(1, hole_curves)
        gmsh.model.setPhysicalName(1, hole_group, "hole")
        outer_group = gmsh.model.addPhysicalGroup(1, outer_curves)
        gmsh.model.setPhysicalName(1, outer_group, "outer")

        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "CurvesList", hole_curves)
        gmsh.model.mesh.field.setNumber(distance, "Sampling", 1000)
        hole_size = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(hole_size, "InField", distance)
        gmsh.model.mesh.field.setNumber(hole_size, "SizeMin", args.h_hole)
        gmsh.model.mesh.field.setNumber(hole_size, "SizeMax", args.h_far)
        gmsh.model.mesh.field.setNumber(hole_size, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(
            hole_size, "DistMax", args.transition_distance
        )

        tip_fields = []
        for x_center in (-a, a):
            field = gmsh.model.mesh.field.add("Ball")
            gmsh.model.mesh.field.setNumber(field, "XCenter", x_center)
            gmsh.model.mesh.field.setNumber(field, "YCenter", 0.0)
            gmsh.model.mesh.field.setNumber(field, "ZCenter", 0.0)
            gmsh.model.mesh.field.setNumber(field, "Radius", args.tip_radius)
            gmsh.model.mesh.field.setNumber(field, "VIn", args.h_tip)
            gmsh.model.mesh.field.setNumber(field, "VOut", args.h_far)
            tip_fields.append(field)

        background = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(
            background, "FieldsList", [hole_size, *tip_fields]
        )
        gmsh.model.mesh.field.setAsBackgroundMesh(background)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(output))

        node_tags, _, _ = gmsh.model.mesh.getNodes()
        element_types, element_tags, _ = gmsh.model.mesh.getElements(2)
        element_count = sum(len(tags) for tags in element_tags)
        print(f"Saved: {output}")
        print(f"Nodes: {len(node_tags)}")
        print(f"2-D elements: {element_count}")
        print(f"Ellipse: a={a:g}, b={b:g}, lambda={args.aspect:g}")
        if args.show:
            gmsh.fltk.run()
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()
