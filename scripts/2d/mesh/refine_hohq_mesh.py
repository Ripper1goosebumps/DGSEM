#!/usr/bin/env python3
"""Uniformly refine a HOHQMesh ISM-V2 quadrilateral mesh.

Each refinement level splits every quadrilateral into four children. Curved
faces are split by evaluating the original Chebyshev-Lobatto face interpolant,
so cylinder boundary arcs remain curved in the refined mesh.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __add__(self, other: "Point") -> "Point":
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Point") -> "Point":
        return Point(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Point":
        return Point(self.x * scalar, self.y * scalar)


@dataclass
class Element:
    nodes: tuple[int, int, int, int]
    labels: list[str]
    curves: dict[int, list[Point]] = field(default_factory=dict)


@dataclass
class FaceUse:
    element: int
    side: int
    start: int
    end: int


@dataclass
class Mesh:
    geometry_degree: int
    points: list[Point]
    elements: list[Element]


LOCAL_FACE_ENDPOINTS = {
    1: (0, 1),  # bottom
    2: (1, 2),  # right
    3: (3, 2),  # top
    4: (0, 3),  # left
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uniformly refine an ISM-V2 quadrilateral mesh."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples/2d/mesh/data/hohq_cylinder_quad.mesh"),
        help="Input ISM-V2 .mesh file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/2d/mesh/data/hohq_cylinder_quad_refined.mesh"),
        help="Output refined .mesh file.",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=1,
        help="Uniform refinement levels; one level splits each quad into 4.",
    )
    return parser.parse_args()


def near(a: Point, b: Point) -> bool:
    scale = max(1.0, abs(a.x), abs(a.y), abs(b.x), abs(b.y))
    return max(abs(a.x - b.x), abs(a.y - b.y)) <= 1.0e-10 * scale


def read_mesh(path: Path) -> Mesh:
    tokens = iter(path.read_text(encoding="utf-8").split())

    header = next(tokens)
    if header != "ISM-V2":
        raise ValueError(f"unsupported mesh header {header!r}")

    num_points = int(next(tokens))
    num_surfaces = int(next(tokens))
    num_elements = int(next(tokens))
    geometry_degree = int(next(tokens))

    points: list[Point] = []
    for _ in range(num_points):
        x = float(next(tokens))
        y = float(next(tokens))
        _ = next(tokens)
        points.append(Point(x, y))

    for _ in range(num_surfaces):
        for _ in range(6):
            next(tokens)

    elements: list[Element] = []
    for _ in range(num_elements):
        nodes = tuple(int(next(tokens)) - 1 for _ in range(4))
        flags = [int(next(tokens)) for _ in range(4)]

        curves: dict[int, list[Point]] = {}
        for side, flag in enumerate(flags, start=1):
            if flag == 0:
                continue
            curve_points = []
            for _ in range(geometry_degree + 1):
                x = float(next(tokens))
                y = float(next(tokens))
                _ = next(tokens)
                curve_points.append(Point(x, y))
            curves[side] = curve_points

        labels = [next(tokens) for _ in range(4)]
        elements.append(Element(nodes=nodes, labels=labels, curves=curves))

    return Mesh(geometry_degree=geometry_degree, points=points, elements=elements)


def face_endpoints(element: Element, side: int) -> tuple[int, int]:
    first, second = LOCAL_FACE_ENDPOINTS[side]
    return element.nodes[first], element.nodes[second]


def lagrange_node(node: int, num_nodes: int) -> float:
    if num_nodes == 1:
        return 0.0
    return -math.cos(math.pi * node / (num_nodes - 1))


def lagrange_basis(basis: int, num_nodes: int, coordinate: float) -> float:
    basis_node = lagrange_node(basis, num_nodes)
    value = 1.0
    for node in range(num_nodes):
        if node == basis:
            continue
        other_node = lagrange_node(node, num_nodes)
        value *= (coordinate - other_node) / (basis_node - other_node)
    return value


def normalize_curve(mesh: Mesh, element: Element, side: int, curve: list[Point]) -> list[Point]:
    start_id, end_id = face_endpoints(element, side)
    start = mesh.points[start_id]
    end = mesh.points[end_id]
    if near(curve[0], start) and near(curve[-1], end):
        return curve
    if near(curve[0], end) and near(curve[-1], start):
        return list(reversed(curve))
    raise ValueError("curved face endpoints do not match element face endpoints")


def evaluate_curve(mesh: Mesh, element: Element, side: int, coordinate: float) -> Point:
    start_id, end_id = face_endpoints(element, side)
    start = mesh.points[start_id]
    end = mesh.points[end_id]
    curve = element.curves.get(side)
    if curve is None:
        return start * (0.5 * (1.0 - coordinate)) + end * (0.5 * (1.0 + coordinate))

    ordered_curve = normalize_curve(mesh, element, side, curve)
    value = Point(0.0, 0.0)
    num_nodes = len(ordered_curve)
    for node, point in enumerate(ordered_curve):
        value = value + point * lagrange_basis(node, num_nodes, coordinate)
    return value


def evaluate_element(mesh: Mesh, element: Element, r: float, s: float) -> Point:
    node0, node1, node2, node3 = element.nodes
    p00 = mesh.points[node0]
    p10 = mesh.points[node1]
    p11 = mesh.points[node2]
    p01 = mesh.points[node3]

    left = evaluate_curve(mesh, element, 4, s)
    right = evaluate_curve(mesh, element, 2, s)
    bottom = evaluate_curve(mesh, element, 1, r)
    top = evaluate_curve(mesh, element, 3, r)

    bilinear = (
        p00 * (0.25 * (1.0 - r) * (1.0 - s))
        + p10 * (0.25 * (1.0 + r) * (1.0 - s))
        + p11 * (0.25 * (1.0 + r) * (1.0 + s))
        + p01 * (0.25 * (1.0 - r) * (1.0 + s))
    )
    return (
        left * (0.5 * (1.0 - r))
        + right * (0.5 * (1.0 + r))
        + bottom * (0.5 * (1.0 - s))
        + top * (0.5 * (1.0 + s))
        - bilinear
    )


def child_curve(mesh: Mesh, element: Element, side: int, start: float, end: float) -> list[Point]:
    points: list[Point] = []
    for node in range(mesh.geometry_degree + 1):
        coordinate = lagrange_node(node, mesh.geometry_degree + 1)
        alpha = 0.5 * (coordinate + 1.0)
        parent_coordinate = start + alpha * (end - start)
        points.append(evaluate_curve(mesh, element, side, parent_coordinate))
    return points


def refine_once(mesh: Mesh) -> Mesh:
    refined_points = list(mesh.points)
    edge_midpoints: dict[tuple[int, int], int] = {}
    refined_elements: list[Element] = []

    def add_point(point: Point) -> int:
        refined_points.append(point)
        return len(refined_points) - 1

    def midpoint_id(element: Element, side: int) -> int:
        start_id, end_id = face_endpoints(element, side)
        key = (min(start_id, end_id), max(start_id, end_id))
        existing = edge_midpoints.get(key)
        if existing is not None:
            return existing

        point = evaluate_curve(mesh, element, side, 0.0)
        point_id = add_point(point)
        edge_midpoints[key] = point_id
        return point_id

    for element in mesh.elements:
        node0, node1, node2, node3 = element.nodes
        bottom = midpoint_id(element, 1)
        right = midpoint_id(element, 2)
        top = midpoint_id(element, 3)
        left = midpoint_id(element, 4)
        center = add_point(evaluate_element(mesh, element, 0.0, 0.0))

        bottom_label, right_label, top_label, left_label = element.labels
        children = [
            Element((node0, bottom, center, left), [bottom_label, "---", "---", left_label]),
            Element((bottom, node1, right, center), [bottom_label, right_label, "---", "---"]),
            Element((center, right, node2, top), ["---", right_label, top_label, "---"]),
            Element((left, center, top, node3), ["---", "---", top_label, left_label]),
        ]

        if 1 in element.curves:
            children[0].curves[1] = child_curve(mesh, element, 1, -1.0, 0.0)
            children[1].curves[1] = child_curve(mesh, element, 1, 0.0, 1.0)
        if 2 in element.curves:
            children[1].curves[2] = child_curve(mesh, element, 2, -1.0, 0.0)
            children[2].curves[2] = child_curve(mesh, element, 2, 0.0, 1.0)
        if 3 in element.curves:
            children[3].curves[3] = child_curve(mesh, element, 3, -1.0, 0.0)
            children[2].curves[3] = child_curve(mesh, element, 3, 0.0, 1.0)
        if 4 in element.curves:
            children[0].curves[4] = child_curve(mesh, element, 4, -1.0, 0.0)
            children[3].curves[4] = child_curve(mesh, element, 4, 0.0, 1.0)

        refined_elements.extend(children)

    return Mesh(
        geometry_degree=mesh.geometry_degree,
        points=refined_points,
        elements=refined_elements,
    )


def build_surfaces(elements: list[Element]) -> list[tuple[int, int, int, int, int, int]]:
    first_use_by_key: dict[tuple[int, int], FaceUse] = {}
    surfaces: list[tuple[int, int, int, int, int, int]] = []

    for element_index, element in enumerate(elements):
        for side in range(1, 5):
            start, end = face_endpoints(element, side)
            key = (min(start, end), max(start, end))
            current = FaceUse(element_index, side, start, end)
            previous = first_use_by_key.pop(key, None)
            if previous is None:
                first_use_by_key[key] = current
                continue

            if (previous.start, previous.end) == (current.start, current.end):
                signed_secondary_side = current.side
            elif (previous.start, previous.end) == (current.end, current.start):
                signed_secondary_side = -current.side
            else:
                raise RuntimeError("face endpoints are inconsistent")

            surfaces.append(
                (
                    previous.start + 1,
                    previous.end + 1,
                    previous.element + 1,
                    current.element + 1,
                    previous.side,
                    signed_secondary_side,
                )
            )

    for boundary in first_use_by_key.values():
        surfaces.append(
            (
                boundary.start + 1,
                boundary.end + 1,
                boundary.element + 1,
                0,
                boundary.side,
                0,
            )
        )

    return surfaces


def write_mesh(mesh: Mesh, path: Path) -> None:
    surfaces = build_surfaces(mesh.elements)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as out:
        out.write("ISM-V2\n")
        out.write(
            f"{len(mesh.points)} {len(surfaces)} {len(mesh.elements)} "
            f"{mesh.geometry_degree}\n"
        )

        for point in mesh.points:
            out.write(f"{point.x:.16e} {point.y:.16e} 0.0000000000000000e+00\n")

        for surface in surfaces:
            out.write(
                f"{surface[0]} {surface[1]} {surface[2]} {surface[3]} "
                f"{surface[4]} {surface[5]}\n"
            )

        for element in mesh.elements:
            out.write(" ".join(str(node + 1) for node in element.nodes) + "\n")
            flags = [1 if side in element.curves else 0 for side in range(1, 5)]
            out.write(" ".join(str(flag) for flag in flags) + "\n")
            for side in range(1, 5):
                curve = element.curves.get(side)
                if curve is None:
                    continue
                for point in curve:
                    out.write(
                        f"{point.x:.16e} {point.y:.16e} "
                        "0.0000000000000000e+00\n"
                    )
            out.write(" ".join(element.labels) + "\n")


def main() -> None:
    args = parse_args()
    if args.levels < 1:
        raise ValueError("--levels must be at least 1")

    mesh = read_mesh(args.input)
    for _ in range(args.levels):
        mesh = refine_once(mesh)

    write_mesh(mesh, args.output)
    print(f"Wrote {args.output}")
    print(
        "points={points} elements={elements} geometry_degree={degree}".format(
            points=len(mesh.points),
            elements=len(mesh.elements),
            degree=mesh.geometry_degree,
        )
    )


if __name__ == "__main__":
    main()
