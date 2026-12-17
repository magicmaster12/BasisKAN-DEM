#!/usr/bin/env python3
"""Generate a conforming P1 FEM reference for the three-inclusion composite."""

from __future__ import annotations

import argparse
import json
import sys
import time
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_PATH = ROOT / "DEM_solver" / "geometry.py"
SPEC = importlib.util.spec_from_file_location("example5_geometry", GEOMETRY_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"cannot load geometry module from {GEOMETRY_PATH}")
GEOMETRY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GEOMETRY
SPEC.loader.exec_module(GEOMETRY)
inclusion_mask = GEOMETRY.inclusion_mask
load_geometry = GEOMETRY.load_geometry
profile_points = GEOMETRY.profile_points

FIELD_NAMES = ("u1", "u2", "e11", "e22", "e12", "s11", "s22", "s12")


def plane_stress_matrix(young: float, poisson: float) -> np.ndarray:
    factor = young / (1.0 - poisson**2)
    return factor * np.array([
        [1.0, poisson, 0.0],
        [poisson, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - poisson)],
    ])


def build_mesh(args, ellipses):
    try:
        import gmsh
    except ImportError as exc:
        raise RuntimeError(
            "The FEM generator requires gmsh: python -m pip install gmsh") from exc

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if args.gmsh_verbose else 0)
    gmsh.model.add("heterogeneous_three_ellipses")
    occ = gmsh.model.occ
    square = occ.addRectangle(0.0, 0.0, 0.0, args.width, args.height)
    inclusions = []
    for ellipse in ellipses:
        tag = occ.addDisk(ellipse.cx, ellipse.cy, 0.0, ellipse.a, ellipse.b)
        occ.rotate([(2, tag)], ellipse.cx, ellipse.cy, 0.0,
                   0.0, 0.0, 1.0, np.deg2rad(ellipse.angle_deg))
        inclusions.append((2, tag))
    occ.fragment([(2, square)], inclusions)
    occ.synchronize()

    internal_curves = []
    tolerance = 1.0e-9
    for _, tag in gmsh.model.getEntities(1):
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, tag)
        is_outer = (abs(xmin) < tolerance and abs(xmax) < tolerance
                    or abs(xmin - args.width) < tolerance
                    and abs(xmax - args.width) < tolerance
                    or abs(ymin) < tolerance and abs(ymax) < tolerance
                    or abs(ymin - args.height) < tolerance
                    and abs(ymax - args.height) < tolerance)
        if not is_outer:
            internal_curves.append(tag)

    gmsh.option.setNumber("Mesh.MeshSizeMin", args.interface_size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", args.bulk_size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
    if internal_curves:
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "CurvesList", internal_curves)
        gmsh.model.mesh.field.setNumber(1, "Sampling", 160)
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", args.interface_size)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", args.bulk_size)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(2, "DistMax", args.refinement_distance)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)

    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(1)
    mesh_path = Path(args.mesh_output)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(mesh_path))

    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    nodes = np.asarray(coordinates).reshape(-1, 3)[:, :2]
    tag_to_index = {int(tag): index for index, tag in enumerate(node_tags)}
    triangle_blocks = []
    element_types, _, element_nodes = gmsh.model.mesh.getElements(dim=2)
    for element_type, connectivity in zip(element_types, element_nodes):
        name, dim, order, node_count, _, _ = gmsh.model.mesh.getElementProperties(
            element_type)
        if dim == 2 and order == 1 and node_count == 3:
            tags = np.asarray(connectivity, dtype=np.int64).reshape(-1, 3)
            mapped = np.vectorize(tag_to_index.__getitem__, otypes=[np.int64])(tags)
            triangle_blocks.append(mapped)
    gmsh.finalize()
    if not triangle_blocks:
        raise RuntimeError("gmsh did not return first-order triangles")
    return nodes, np.vstack(triangle_blocks)


def assemble_and_solve(nodes, triangles, args, ellipses):
    vertices = nodes[triangles]
    x1, y1 = vertices[:, 0, 0], vertices[:, 0, 1]
    x2, y2 = vertices[:, 1, 0], vertices[:, 1, 1]
    x3, y3 = vertices[:, 2, 0], vertices[:, 2, 1]
    signed_twice_area = ((x2 - x1) * (y3 - y1)
                         - (x3 - x1) * (y2 - y1))
    area = 0.5 * np.abs(signed_twice_area)
    if np.any(area <= 1.0e-16):
        raise RuntimeError("degenerate FEM triangle detected")

    b = np.column_stack((y2 - y3, y3 - y1, y1 - y2)) / signed_twice_area[:, None]
    c = np.column_stack((x3 - x2, x1 - x3, x2 - x1)) / signed_twice_area[:, None]
    count = len(triangles)
    B = np.zeros((count, 3, 6))
    B[:, 0, 0::2] = b
    B[:, 1, 1::2] = c
    B[:, 2, 0::2] = c
    B[:, 2, 1::2] = b

    centroid = vertices.mean(axis=1)
    phase = inclusion_mask(centroid, ellipses)
    matrix_d = plane_stress_matrix(args.matrix_young, args.matrix_poisson)
    inclusion_d = plane_stress_matrix(
        args.inclusion_young, args.inclusion_poisson)
    D = np.where(phase[:, None, None], inclusion_d, matrix_d)
    stiffness = area[:, None, None] * np.einsum(
        "eji,ejk,ekl->eil", B, D, B, optimize=True)

    edofs = np.column_stack((2 * triangles[:, 0], 2 * triangles[:, 0] + 1,
                             2 * triangles[:, 1], 2 * triangles[:, 1] + 1,
                             2 * triangles[:, 2], 2 * triangles[:, 2] + 1))
    rows = np.broadcast_to(edofs[:, :, None], stiffness.shape).ravel()
    cols = np.broadcast_to(edofs[:, None, :], stiffness.shape).ravel()
    size = 2 * len(nodes)
    global_k = coo_matrix((stiffness.ravel(), (rows, cols)),
                          shape=(size, size)).tocsr()

    tolerance = max(args.width, args.height) * 1.0e-8
    bottom = np.flatnonzero(np.abs(nodes[:, 1]) <= tolerance)
    top = np.flatnonzero(np.abs(nodes[:, 1] - args.height) <= tolerance)
    anchor = int(np.argmin(np.sum(nodes**2, axis=1)))
    prescribed = {2 * anchor: 0.0}
    prescribed.update({2 * int(node) + 1: 0.0 for node in bottom})
    prescribed.update({2 * int(node) + 1: args.macro_strain * args.height
                       for node in top})
    fixed = np.asarray(sorted(prescribed), dtype=np.int64)
    fixed_values = np.asarray([prescribed[index] for index in fixed])
    free_mask = np.ones(size, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)

    displacement = np.zeros(size)
    displacement[fixed] = fixed_values
    rhs = -global_k[free][:, fixed] @ fixed_values
    displacement[free] = spsolve(global_k[free][:, free], rhs)

    element_displacement = displacement[edofs]
    engineering_strain = np.einsum(
        "eij,ej->ei", B, element_displacement, optimize=True)
    stress = np.einsum("eij,ej->ei", D, engineering_strain, optimize=True)
    return displacement.reshape(-1, 2), engineering_strain, stress, phase, global_k


def sample_elements(nodes, triangles, nodal_displacement,
                    engineering_strain, stress, points):
    import matplotlib.tri as mtri

    triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    indices = triangulation.get_trifinder()(points[:, 0], points[:, 1])
    valid = indices >= 0
    values = {name: np.full(len(points), np.nan) for name in FIELD_NAMES}
    if not np.any(valid):
        return values, valid

    active = indices[valid]
    tri = triangles[active]
    vertex = nodes[tri]
    p = points[valid]
    x1, y1 = vertex[:, 0, 0], vertex[:, 0, 1]
    x2, y2 = vertex[:, 1, 0], vertex[:, 1, 1]
    x3, y3 = vertex[:, 2, 0], vertex[:, 2, 1]
    denominator = ((y2 - y3) * (x1 - x3)
                   + (x3 - x2) * (y1 - y3))
    w1 = ((y2 - y3) * (p[:, 0] - x3)
          + (x3 - x2) * (p[:, 1] - y3)) / denominator
    w2 = ((y3 - y1) * (p[:, 0] - x3)
          + (x1 - x3) * (p[:, 1] - y3)) / denominator
    w3 = 1.0 - w1 - w2
    weights = np.column_stack((w1, w2, w3))
    uv = np.einsum("ei,eij->ej", weights, nodal_displacement[tri])
    strain = engineering_strain[active]
    sigma = stress[active]
    values["u1"][valid], values["u2"][valid] = uv[:, 0], uv[:, 1]
    values["e11"][valid], values["e22"][valid] = strain[:, 0], strain[:, 1]
    values["e12"][valid] = 0.5 * strain[:, 2]
    values["s11"][valid], values["s22"][valid] = sigma[:, 0], sigma[:, 1]
    values["s12"][valid] = sigma[:, 2]
    return values, valid


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--geometry-json",
                        default="reference/geometry_heterogeneous_3ellipses.json")
    parser.add_argument("--output",
                        default="reference/heterogeneous_fem_reference.npz")
    parser.add_argument("--mesh-output",
                        default="reference/heterogeneous_fem_mesh.msh")
    parser.add_argument("--summary-output",
                        default="reference/heterogeneous_fem_summary.json")
    parser.add_argument("--width", type=float, default=1.0)
    parser.add_argument("--height", type=float, default=1.0)
    parser.add_argument("--matrix-young", type=float, default=210000.0)
    parser.add_argument("--matrix-poisson", type=float, default=0.3)
    parser.add_argument("--inclusion-young", type=float, default=262500.0)
    parser.add_argument("--inclusion-poisson", type=float, default=0.3)
    parser.add_argument("--macro-strain", type=float, default=1.0e-3)
    parser.add_argument("--bulk-size", type=float, default=0.012)
    parser.add_argument("--interface-size", type=float, default=0.003)
    parser.add_argument("--refinement-distance", type=float, default=0.055)
    parser.add_argument("--grid-size", type=int, default=301)
    parser.add_argument("--profile-ellipse-index", type=int, default=0)
    parser.add_argument("--profile-points", type=int, default=1001)
    parser.add_argument("--profile-span", type=float, default=1.8)
    parser.add_argument("--gmsh-verbose", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    ellipses = load_geometry(args.geometry_json)
    if not 0 <= args.profile_ellipse_index < len(ellipses):
        raise ValueError("profile ellipse index is outside the ellipse list")
    nodes, triangles = build_mesh(args, ellipses)
    nodal_u, strain, stress, phase, global_k = assemble_and_solve(
        nodes, triangles, args, ellipses)

    coordinate = np.linspace(0.0, 1.0, args.grid_size)
    xx, yy = np.meshgrid(args.width * coordinate, args.height * coordinate)
    grid_points = np.column_stack((xx.ravel(), yy.ravel()))
    grid_values, valid = sample_elements(
        nodes, triangles, nodal_u, strain, stress, grid_points)
    profile_xy, profile_distance, interfaces = profile_points(
        ellipses[args.profile_ellipse_index], args.profile_points,
        args.profile_span)
    profile_values, profile_valid = sample_elements(
        nodes, triangles, nodal_u, strain, stress, profile_xy)

    output = {
        "x": xx, "y": yy, "mask": valid.reshape(xx.shape),
        "inclusion_mask": inclusion_mask(grid_points, ellipses).reshape(xx.shape),
        **{name: value.reshape(xx.shape) for name, value in grid_values.items()},
        "profile_x": profile_xy[:, 0], "profile_y": profile_xy[:, 1],
        "profile_distance": profile_distance,
        "profile_interfaces": np.asarray(interfaces),
        "profile_mask": profile_valid,
        **{f"profile_{name}": value for name, value in profile_values.items()},
        "reference_source": np.asarray(
            "Conforming P1 FEM generated with gmsh and scipy"),
    }
    output["von_mises"] = np.sqrt(
        output["s11"]**2 - output["s11"] * output["s22"]
        + output["s22"]**2 + 3.0 * output["s12"]**2)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **output)

    reaction = global_k @ nodal_u.ravel()
    top = np.abs(nodes[:, 1] - args.height) <= max(args.width, args.height) * 1e-8
    summary = {
        "nodes": int(len(nodes)), "triangles": int(len(triangles)),
        "matrix_elements": int(np.count_nonzero(~phase)),
        "inclusion_elements": int(np.count_nonzero(phase)),
        "matrix_young": args.matrix_young,
        "inclusion_young": args.inclusion_young,
        "modulus_ratio": args.inclusion_young / args.matrix_young,
        "top_vertical_reaction": float(np.sum(reaction[2 * np.flatnonzero(top) + 1])),
        "elapsed_time_s": time.perf_counter() - started,
        "reference_npz": str(destination),
        "mesh_file": args.mesh_output,
    }
    Path(args.summary_output).write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
