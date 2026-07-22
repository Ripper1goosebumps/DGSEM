#!/usr/bin/env python3
"""Convert a HOHQMesh Abaqus .inp quadrilateral mesh to ISM-V2 .mesh.

Trixi's cylinder_vortex_street.inp is written as an Abaqus-style mesh with
*NODE and *ELEMENT sections. HOHQMesh also appends a comment block containing
the high-order side data and physical boundary labels. This script combines
both parts and emits the ISM-V2 format consumed by readHohqMesh2D().
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass
class Element:
    nodes: tuple[int, int, int, int]
    labels: list[str]
    curves: dict[int, list[Point]] = field(default_factory=dict)


@dataclass(frozen=True)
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

HOHQ_COMMENT_LABEL_TO_ISM_ORDER = (2, 1, 3, 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a HOHQMesh Abaqus .inp quadrilateral mesh with the "
            "HOHQMesh boundary-information comment block to ISM-V2 .mesh."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .inp file.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .mesh file. Defaults to the input path with suffix .mesh.",
    )
    parser.add_argument(
        "--allow-straight-fallback",
        action="store_true",
        help=(
            "Allow conversion when the HOHQMesh comment block is absent. "
            "The output will be straight-sided and all boundary labels will "
            "be named 'boundary'. This is not recommended for Trixi meshes."
        ),
    )
    return parser.parse_args()


def split_csv(line: str) -> list[str]:
    return [part.strip() for part in line.split(",") if part.strip()]


def parse_abaqus_sections(
    lines: Iterable[str],
) -> tuple[dict[int, Point], list[tuple[int, tuple[int, int, int, int]]]]:
    nodes: dict[int, Point] = {}
    elements: list[tuple[int, tuple[int, int, int, int]]] = []
    mode: str | None = None
    reading_quad_elements = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()

        if upper.startswith("** ***** HOHQMESH BOUNDARY INFORMATION"):
            break
        if line.startswith("**"):
            continue
        if upper.startswith("*NODE"):
            mode = "nodes"
            reading_quad_elements = False
            continue
        if upper.startswith("*ELEMENT"):
            mode = "elements"
            reading_quad_elements = (
                "TYPE=CPS4" in upper or "TYPE=CPE4" in upper or "TYPE=S4" in upper
            )
            continue
        if line.startswith("*"):
            mode = None
            reading_quad_elements = False
            continue

        if mode == "nodes":
            parts = split_csv(line)
            if len(parts) < 3:
                raise ValueError(f"invalid *NODE line: {raw_line!r}")
            node_id = int(parts[0])
            if node_id in nodes:
                raise ValueError(f"duplicate Abaqus node id {node_id}")
            z = float(parts[3]) if len(parts) >= 4 else 0.0
            if abs(z) > 1.0e-12:
                raise ValueError(f"node {node_id} has nonzero z-coordinate {z}")
            nodes[node_id] = Point(float(parts[1]), float(parts[2]))
        elif mode == "elements" and reading_quad_elements:
            parts = split_csv(line)
            if len(parts) < 5:
                raise ValueError(f"invalid *ELEMENT quad line: {raw_line!r}")
            element_id = int(parts[0])
            if len(parts[1:5]) != 4:
                raise ValueError(f"element {element_id} is not a 4-node quad")
            elements.append((element_id, tuple(int(part) for part in parts[1:5])))

    if not nodes:
        raise ValueError("input does not contain a *NODE section")
    if not elements:
        raise ValueError("input does not contain a supported 4-node *ELEMENT section")
    return nodes, elements


def comment_payloads(lines: Iterable[str]) -> list[str]:
    payloads: list[str] = []
    in_block = False
    for raw_line in lines:
        line = raw_line.strip()
        if line.upper().startswith("** ***** HOHQMESH BOUNDARY INFORMATION"):
            in_block = True
            continue
        if not in_block:
            continue
        if not line.startswith("**"):
            continue
        payload = line[2:].strip()
        if payload:
            payloads.append(payload)
    return payloads


def parse_geometry_degree(payloads: list[str]) -> int:
    for payload in payloads:
        match = re.search(r"mesh\s+polynomial\s+degree\s*=\s*(\d+)", payload, re.I)
        if match:
            degree = int(match.group(1))
            if degree < 1:
                raise ValueError("HOHQMesh polynomial degree must be >= 1")
            return degree
    raise ValueError("HOHQMesh boundary-information block is missing the polynomial degree")


def parse_int_tuple(payload: str, count: int, context: str) -> tuple[int, ...]:
    tokens = payload.split()
    if len(tokens) != count:
        raise ValueError(f"{context} requires {count} entries, got: {payload!r}")
    try:
        return tuple(int(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(f"{context} has a non-integer entry: {payload!r}") from exc


def parse_point(payload: str, context: str) -> Point:
    tokens = payload.split()
    if len(tokens) != 3:
        raise ValueError(f"{context} requires x y z, got: {payload!r}")
    x, y, z = (float(token) for token in tokens)
    if abs(z) > 1.0e-12:
        raise ValueError(f"{context} has nonzero z-coordinate {z}")
    return Point(x, y)


def normalize_comment_labels(labels: list[str]) -> list[str]:
    # HOHQMesh writes labels as left, right, bottom, top. ISM-V2 elements use
    # bottom, right, top, left to match local sides 1 through 4.
    return [labels[index] for index in HOHQ_COMMENT_LABEL_TO_ISM_ORDER]


def next_payload(payloads: list[str], index: int, context: str) -> tuple[str, int]:
    if index >= len(payloads):
        raise ValueError(f"unexpected end of HOHQMesh block while reading {context}")
    return payloads[index], index + 1


def parse_hohq_comment_elements(
    lines: list[str],
    raw_elements: list[tuple[int, tuple[int, int, int, int]]],
    id_to_index: dict[int, int],
) -> tuple[int, list[Element]]:
    payloads = comment_payloads(lines)
    if not payloads:
        raise ValueError("input has no HOHQMesh boundary-information comment block")

    geometry_degree = parse_geometry_degree(payloads)
    start_index = 0
    while start_index < len(payloads):
        if re.search(r"mesh\s+polynomial\s+degree", payloads[start_index], re.I):
            start_index += 1
            break
        start_index += 1

    elements: list[Element] = []
    index = start_index
    for element_number, (_, abaqus_nodes) in enumerate(raw_elements, start=1):
        payload, index = next_payload(payloads, index, f"element {element_number} nodes")
        hohq_nodes = parse_int_tuple(payload, 4, f"element {element_number} nodes")
        if hohq_nodes != abaqus_nodes:
            raise ValueError(
                "HOHQMesh comment element nodes do not match the Abaqus "
                f"*ELEMENT section for element {element_number}: "
                f"{hohq_nodes} != {abaqus_nodes}"
            )
        nodes = tuple(id_to_index[node_id] for node_id in hohq_nodes)

        payload, index = next_payload(payloads, index, f"element {element_number} curve flags")
        flags = parse_int_tuple(payload, 4, f"element {element_number} curve flags")
        if any(flag not in (0, 1) for flag in flags):
            raise ValueError(f"element {element_number} curve flags must be 0 or 1")

        curves: dict[int, list[Point]] = {}
        for side, flag in enumerate(flags, start=1):
            if flag == 0:
                continue
            points: list[Point] = []
            for point_index in range(geometry_degree + 1):
                payload, index = next_payload(
                    payloads,
                    index,
                    f"element {element_number} side {side} curve point {point_index}",
                )
                points.append(
                    parse_point(
                        payload,
                        f"element {element_number} side {side} curve point {point_index}",
                    )
                )
            curves[side] = points

        elements.append(Element(nodes=nodes, labels=["---"] * 4, curves=curves))

    for element_number, element in enumerate(elements, start=1):
        payload, index = next_payload(payloads, index, f"element {element_number} labels")
        labels = payload.split()
        if len(labels) != 4:
            raise ValueError(f"element {element_number} requires 4 side labels")
        element.labels = normalize_comment_labels(labels)

    return geometry_degree, elements


def face_endpoints(element: Element, side: int) -> tuple[int, int]:
    first, second = LOCAL_FACE_ENDPOINTS[side]
    return element.nodes[first], element.nodes[second]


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


def make_straight_fallback_mesh(
    points: list[Point],
    raw_elements: list[tuple[int, tuple[int, int, int, int]]],
    id_to_index: dict[int, int],
) -> Mesh:
    elements = [
        Element(
            nodes=tuple(id_to_index[node_id] for node_id in nodes),
            labels=["---", "---", "---", "---"],
        )
        for _, nodes in raw_elements
    ]

    first_use_by_key: dict[tuple[int, int], tuple[int, int]] = {}
    boundary_faces: list[tuple[int, int]] = []
    for element_index, element in enumerate(elements):
        for side in range(1, 5):
            start, end = face_endpoints(element, side)
            key = (min(start, end), max(start, end))
            previous = first_use_by_key.pop(key, None)
            if previous is None:
                first_use_by_key[key] = (element_index, side)
            else:
                continue
    boundary_faces.extend(first_use_by_key.values())
    for element_index, side in boundary_faces:
        elements[element_index].labels[side - 1] = "boundary"
    return Mesh(geometry_degree=1, points=points, elements=elements)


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


def build_mesh(input_path: Path, allow_straight_fallback: bool) -> Mesh:
    lines = input_path.read_text(encoding="utf-8").splitlines()
    node_by_id, raw_elements = parse_abaqus_sections(lines)

    node_ids = sorted(node_by_id)
    id_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
    points = [node_by_id[node_id] for node_id in node_ids]

    try:
        geometry_degree, elements = parse_hohq_comment_elements(
            lines, raw_elements, id_to_index
        )
        return Mesh(geometry_degree=geometry_degree, points=points, elements=elements)
    except ValueError:
        if not allow_straight_fallback:
            raise
        return make_straight_fallback_mesh(points, raw_elements, id_to_index)


def boundary_label_counts(mesh: Mesh) -> dict[str, int]:
    counts: dict[str, int] = {}
    for element in mesh.elements:
        for label in element.labels:
            if label == "---":
                continue
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def count_curved_sides(mesh: Mesh) -> int:
    return sum(len(element.curves) for element in mesh.elements)


def main() -> None:
    args = parse_args()
    output = args.output or args.input.with_suffix(".mesh")
    mesh = build_mesh(args.input, args.allow_straight_fallback)
    write_mesh(mesh, output)

    print(f"Wrote {output}")
    print(
        "points={points} elements={elements} geometry_degree={degree} "
        "curved_sides={curved}".format(
            points=len(mesh.points),
            elements=len(mesh.elements),
            degree=mesh.geometry_degree,
            curved=count_curved_sides(mesh),
        )
    )
    counts = boundary_label_counts(mesh)
    if counts:
        print(
            "boundary_labels="
            + ", ".join(f"{label}:{count}" for label, count in counts.items())
        )


if __name__ == "__main__":
    main()
