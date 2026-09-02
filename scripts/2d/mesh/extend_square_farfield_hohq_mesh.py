#!/usr/bin/env python3
"""Extend a square HOHQMesh farfield without changing its interior mesh.

The input boundary must be an axis-aligned square with the labels Left,
Right, Bottom, and Top. Each boundary segment is extruded radially through
the requested square half-widths. The original boundary labels become
interior labels and are transferred to the outermost square.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from refine_hohq_mesh import Element, Mesh, Point, face_endpoints, read_mesh, write_mesh


FARFIELD_LABELS = {"Left", "Right", "Bottom", "Top"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--half-widths",
        type=float,
        nargs="+",
        default=[21.0, 23.0, 26.0, 30.0, 36.0, 45.0, 60.0, 80.0, 100.0],
        help=(
            "Strictly increasing outer square half-widths. The input square "
            "half-width is detected automatically and must not be repeated."
        ),
    )
    return parser.parse_args()


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1.0e-10 * max(1.0, abs(a), abs(b))


def collect_farfield_faces(
    mesh: Mesh,
) -> list[tuple[int, int, str, int, int]]:
    faces: list[tuple[int, int, str, int, int]] = []
    for element_index, element in enumerate(mesh.elements):
        for side, label in enumerate(element.labels, start=1):
            if label not in FARFIELD_LABELS:
                continue
            start, end = face_endpoints(element, side)
            faces.append((element_index, side, label, start, end))
    if not faces:
        raise ValueError("input mesh has no Left/Right/Bottom/Top boundary faces")
    return faces


def detect_half_width(
    mesh: Mesh, faces: list[tuple[int, int, str, int, int]]
) -> float:
    candidates: list[float] = []
    for _, _, label, start, end in faces:
        for point_id in (start, end):
            point = mesh.points[point_id]
            coordinate = point.x if label in {"Left", "Right"} else point.y
            candidates.append(abs(coordinate))
    half_width = max(candidates)
    if not all(close(value, half_width) for value in candidates):
        raise ValueError("farfield faces do not lie on one axis-aligned square")
    return half_width


def validate_face(mesh: Mesh, label: str, start: int, end: int, half_width: float) -> None:
    a = mesh.points[start]
    b = mesh.points[end]
    if label == "Left":
        valid = close(a.x, -half_width) and close(b.x, -half_width)
    elif label == "Right":
        valid = close(a.x, half_width) and close(b.x, half_width)
    elif label == "Bottom":
        valid = close(a.y, -half_width) and close(b.y, -half_width)
    else:
        valid = close(a.y, half_width) and close(b.y, half_width)
    if not valid:
        raise ValueError(f"{label} face is not on the detected input square")


def extend_square_farfield(mesh: Mesh, outer_half_widths: list[float]) -> Mesh:
    faces = collect_farfield_faces(mesh)
    inner_half_width = detect_half_width(mesh, faces)
    if not outer_half_widths:
        raise ValueError("--half-widths must contain at least one value")
    previous = inner_half_width
    for value in outer_half_widths:
        if value <= previous:
            raise ValueError(
                "--half-widths must be strictly increasing and outside "
                f"the input half-width {inner_half_width:g}"
            )
        previous = value

    points = list(mesh.points)
    elements = list(mesh.elements)
    point_by_boundary_node_and_layer: dict[tuple[int, int], int] = {}

    def layer_point(original_node: int, layer: int) -> int:
        if layer == 0:
            return original_node
        key = (original_node, layer)
        existing = point_by_boundary_node_and_layer.get(key)
        if existing is not None:
            return existing
        scale = outer_half_widths[layer - 1] / inner_half_width
        original = mesh.points[original_node]
        points.append(Point(scale * original.x, scale * original.y))
        point_id = len(points) - 1
        point_by_boundary_node_and_layer[key] = point_id
        return point_id

    for element_index, side, label, start, end in faces:
        validate_face(mesh, label, start, end, inner_half_width)
        elements[element_index].labels[side - 1] = "---"
        for layer in range(1, len(outer_half_widths) + 1):
            inner_start = layer_point(start, layer - 1)
            inner_end = layer_point(end, layer - 1)
            outer_start = layer_point(start, layer)
            outer_end = layer_point(end, layer)
            labels = ["---", "---", "---", "---"]
            outer_label = label if layer == len(outer_half_widths) else "---"

            if label == "Bottom":
                nodes = (outer_start, outer_end, inner_end, inner_start)
                labels[0] = outer_label
            elif label == "Right":
                nodes = (inner_start, outer_start, outer_end, inner_end)
                labels[1] = outer_label
            elif label == "Top":
                nodes = (inner_start, inner_end, outer_end, outer_start)
                labels[2] = outer_label
            else:
                nodes = (outer_start, inner_start, inner_end, outer_end)
                labels[3] = outer_label

            elements.append(Element(nodes=nodes, labels=labels))

    return Mesh(
        geometry_degree=mesh.geometry_degree,
        points=points,
        elements=elements,
    )


def main() -> None:
    args = parse_args()
    mesh = read_mesh(args.input)
    extended = extend_square_farfield(mesh, args.half_widths)
    write_mesh(extended, args.output)
    print(f"Wrote {args.output}")
    print(
        f"points={len(extended.points)} elements={len(extended.elements)} "
        f"geometry_degree={extended.geometry_degree} "
        f"outer_half_width={args.half_widths[-1]:g}"
    )


if __name__ == "__main__":
    main()
