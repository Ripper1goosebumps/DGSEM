#!/usr/bin/env python3
"""Generate a high-order O-grid for the laminar NACA0012 benchmark.

The mesh is written in the ISM-V2 format consumed by the DGSEM HOHQMesh
reader.  It uses a geometrically stretched wall-normal distribution and
curved, degree-three tangential faces.  The NACA0012 definition follows the
closed, chord-rescaled form used by Meng & Xu (2022): the classical -0.1015
coefficient is retained and the first zero-thickness root past x=1 is scaled
back to unit chord.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __add__(self, other: "Point") -> "Point":
        return Point(self.x + other.x, self.y + other.y)

    def __mul__(self, scalar: float) -> "Point":
        return Point(self.x * scalar, self.y * scalar)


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


LOCAL_FACE_ENDPOINTS = {
    1: (0, 1),  # bottom
    2: (1, 2),  # right
    3: (3, 2),  # top
    4: (0, 3),  # left
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "examples/2d/mesh/data/"
            "naca0012_laminar_re5000_boundary_layer.mesh"
        ),
    )
    parser.add_argument(
        "--quality-output",
        type=Path,
        default=Path(
            "examples/2d/mesh/data/"
            "naca0012_laminar_re5000_mesh_quality.csv"
        ),
    )
    parser.add_argument("--circumferential-elements", type=int, default=96)
    parser.add_argument("--radial-elements", type=int, default=32)
    parser.add_argument("--geometry-degree", type=int, default=3)
    parser.add_argument("--farfield-radius", type=float, default=20.0)
    parser.add_argument("--first-layer-height", type=float, default=0.01)
    return parser.parse_args()


def classical_thickness_polynomial(x: float) -> float:
    return (
        0.2969 * math.sqrt(max(x, 0.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )


def trailing_edge_root() -> float:
    lower = 1.0
    upper = 1.1
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        if classical_thickness_polynomial(middle) > 0.0:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


TRAILING_EDGE_ROOT = trailing_edge_root()


def naca0012_thickness(x: float) -> float:
    raw_x = TRAILING_EDGE_ROOT * x
    return (
        0.6
        * classical_thickness_polynomial(raw_x)
        / TRAILING_EDGE_ROOT
    )


def build_surface_arclength_table(
    samples_per_side: int = 20000,
) -> tuple[list[float], list[Point]]:
    points: list[Point] = []
    for index in range(2 * samples_per_side + 1):
        if index <= samples_per_side:
            progress = index / samples_per_side
            x = 1.0 - progress
            y = -naca0012_thickness(x)
        else:
            progress = (index - samples_per_side) / samples_per_side
            x = progress
            y = naca0012_thickness(x)
        if x < 1.0e-15 or 1.0 - x < 1.0e-15:
            y = 0.0
        points.append(Point(x, y))

    arclength = [0.0]
    for first, second in zip(points[:-1], points[1:]):
        arclength.append(
            arclength[-1]
            + math.hypot(second.x - first.x, second.y - first.y)
        )
    total = arclength[-1]
    return [value / total for value in arclength], points


SURFACE_ARCLENGTH, SURFACE_POINTS = build_surface_arclength_table()


def naca0012_surface(theta: float) -> Point:
    """Clockwise surface point: TE -> lower -> LE -> upper -> TE."""
    fraction = min(1.0, max(0.0, -theta / (2.0 * math.pi)))
    upper = bisect.bisect_left(SURFACE_ARCLENGTH, fraction)
    if upper <= 0:
        return SURFACE_POINTS[0]
    if upper >= len(SURFACE_ARCLENGTH):
        return SURFACE_POINTS[-1]
    lower = upper - 1
    span = SURFACE_ARCLENGTH[upper] - SURFACE_ARCLENGTH[lower]
    alpha = (
        0.0
        if span <= 0.0
        else (fraction - SURFACE_ARCLENGTH[lower]) / span
    )
    return (
        SURFACE_POINTS[lower] * (1.0 - alpha)
        + SURFACE_POINTS[upper] * alpha
    )


def mapped_point(theta: float, radial_fraction: float, radius: float) -> Point:
    surface = naca0012_surface(theta)
    farfield = Point(
        0.5 + radius * math.cos(theta),
        radius * math.sin(theta),
    )
    return surface * (1.0 - radial_fraction) + farfield * radial_fraction


def geometric_growth_ratio(
    first_height: float, total_height: float, intervals: int
) -> float:
    if intervals < 1 or first_height <= 0.0 or total_height <= 0.0:
        raise ValueError("invalid geometric spacing parameters")
    if first_height * intervals >= total_height:
        return 1.0

    lower = 1.0
    upper = 2.0
    for _ in range(100):
        middle = 0.5 * (lower + upper)
        total = first_height * (middle**intervals - 1.0) / (middle - 1.0)
        if total < total_height:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def radial_fractions(
    radius: float, first_height: float, intervals: int
) -> tuple[list[float], float]:
    reference_distance = radius - 0.5
    growth = geometric_growth_ratio(
        first_height, reference_distance, intervals
    )
    heights = [first_height * growth**index for index in range(intervals)]
    scale = reference_distance / sum(heights)
    fractions = [0.0]
    cumulative = 0.0
    for height in heights:
        cumulative += scale * height
        fractions.append(cumulative / reference_distance)
    fractions[-1] = 1.0
    return fractions, growth


def chebyshev_lobatto_node(index: int, degree: int) -> float:
    return -math.cos(math.pi * index / degree)


def tangential_curve(
    theta_start: float,
    theta_end: float,
    radial_fraction: float,
    radius: float,
    degree: int,
) -> list[Point]:
    points: list[Point] = []
    for index in range(degree + 1):
        coordinate = chebyshev_lobatto_node(index, degree)
        alpha = 0.5 * (coordinate + 1.0)
        theta = theta_start + alpha * (theta_end - theta_start)
        points.append(mapped_point(theta, radial_fraction, radius))
    return points


def face_endpoints(element: Element, side: int) -> tuple[int, int]:
    first, second = LOCAL_FACE_ENDPOINTS[side]
    return element.nodes[first], element.nodes[second]


def build_surfaces(
    elements: list[Element],
) -> list[tuple[int, int, int, int, int, int]]:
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
                secondary_side = current.side
            elif (previous.start, previous.end) == (current.end, current.start):
                secondary_side = -current.side
            else:
                raise RuntimeError("inconsistent face endpoints")
            surfaces.append(
                (
                    previous.start + 1,
                    previous.end + 1,
                    previous.element + 1,
                    current.element + 1,
                    previous.side,
                    secondary_side,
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


def build_mesh(
    circumferential_elements: int,
    radial_elements: int,
    geometry_degree: int,
    radius: float,
    first_layer_height: float,
) -> tuple[list[Point], list[Element], list[float], float]:
    fractions, growth = radial_fractions(
        radius, first_layer_height, radial_elements
    )
    points: list[Point] = []
    for fraction in fractions:
        for index in range(circumferential_elements):
            theta = -2.0 * math.pi * index / circumferential_elements
            points.append(mapped_point(theta, fraction, radius))

    def point_id(radial: int, tangential: int) -> int:
        return (
            radial * circumferential_elements
            + tangential % circumferential_elements
        )

    elements: list[Element] = []
    for radial in range(radial_elements):
        for tangential in range(circumferential_elements):
            next_tangential = (tangential + 1) % circumferential_elements
            theta_start = -2.0 * math.pi * tangential / circumferential_elements
            theta_end = (
                -2.0 * math.pi * (tangential + 1)
                / circumferential_elements
            )
            element = Element(
                nodes=(
                    point_id(radial, tangential),
                    point_id(radial, next_tangential),
                    point_id(radial + 1, next_tangential),
                    point_id(radial + 1, tangential),
                ),
                labels=[
                    "Airfoil" if radial == 0 else "---",
                    "---",
                    "Farfield" if radial == radial_elements - 1 else "---",
                    "---",
                ],
            )
            element.curves[1] = tangential_curve(
                theta_start,
                theta_end,
                fractions[radial],
                radius,
                geometry_degree,
            )
            element.curves[3] = tangential_curve(
                theta_start,
                theta_end,
                fractions[radial + 1],
                radius,
                geometry_degree,
            )
            elements.append(element)
    return points, elements, fractions, growth


def signed_quad_area(points: list[Point], element: Element) -> float:
    corners = [points[node] for node in element.nodes]
    return 0.5 * sum(
        corners[index].x * corners[(index + 1) % 4].y
        - corners[(index + 1) % 4].x * corners[index].y
        for index in range(4)
    )


def write_mesh(
    path: Path,
    points: list[Point],
    elements: list[Element],
    geometry_degree: int,
) -> None:
    surfaces = build_surfaces(elements)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        output.write("ISM-V2\n")
        output.write(
            f"{len(points)} {len(surfaces)} {len(elements)} "
            f"{geometry_degree}\n"
        )
        for point in points:
            output.write(
                f"{point.x:.16e} {point.y:.16e} "
                "0.0000000000000000e+00\n"
            )
        for surface in surfaces:
            output.write(" ".join(str(value) for value in surface) + "\n")
        for element in elements:
            output.write(
                " ".join(str(node + 1) for node in element.nodes) + "\n"
            )
            output.write("1 0 1 0\n")
            for side in (1, 3):
                for point in element.curves[side]:
                    output.write(
                        f"{point.x:.16e} {point.y:.16e} "
                        "0.0000000000000000e+00\n"
                    )
            output.write(" ".join(element.labels) + "\n")


def write_quality_summary(
    path: Path,
    *,
    points: list[Point],
    elements: list[Element],
    circumferential_elements: int,
    radial_elements: int,
    geometry_degree: int,
    radius: float,
    first_layer_height: float,
    fractions: list[float],
    growth: float,
) -> None:
    areas = [signed_quad_area(points, element) for element in elements]
    if min(areas) <= 0.0:
        raise RuntimeError("generated mesh contains a non-positive corner quad")
    reference_distance = radius - 0.5
    layer_heights = [
        reference_distance * (fractions[index + 1] - fractions[index])
        for index in range(radial_elements)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("quantity", "value"))
        writer.writerows(
            (
                ("circumferential_elements", circumferential_elements),
                ("radial_elements", radial_elements),
                ("root_elements", len(elements)),
                ("corner_nodes", len(points)),
                ("geometry_degree", geometry_degree),
                ("farfield_radius_over_c", radius),
                ("first_layer_height_over_c", layer_heights[0]),
                ("wall_normal_growth_ratio", growth),
                ("outermost_layer_height_over_c", layer_heights[-1]),
                ("minimum_corner_quad_area", min(areas)),
                ("maximum_corner_quad_area", max(areas)),
                ("classical_thickness_zero", TRAILING_EDGE_ROOT),
            )
        )


def main() -> None:
    args = parse_arguments()
    if args.circumferential_elements < 16:
        raise ValueError("--circumferential-elements must be at least 16")
    if args.radial_elements < 8:
        raise ValueError("--radial-elements must be at least 8")
    if args.geometry_degree < 2:
        raise ValueError("--geometry-degree must be at least 2")
    if args.farfield_radius <= 2.0:
        raise ValueError("--farfield-radius must exceed 2c")
    if not (0.0 < args.first_layer_height < 0.1):
        raise ValueError("--first-layer-height must be in (0, 0.1c)")

    points, elements, fractions, growth = build_mesh(
        args.circumferential_elements,
        args.radial_elements,
        args.geometry_degree,
        args.farfield_radius,
        args.first_layer_height,
    )
    write_mesh(args.output, points, elements, args.geometry_degree)
    write_quality_summary(
        args.quality_output,
        points=points,
        elements=elements,
        circumferential_elements=args.circumferential_elements,
        radial_elements=args.radial_elements,
        geometry_degree=args.geometry_degree,
        radius=args.farfield_radius,
        first_layer_height=args.first_layer_height,
        fractions=fractions,
        growth=growth,
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {args.quality_output}")
    print(
        f"root_elements={len(elements)} geometry_degree={args.geometry_degree} "
        f"growth={growth:.9g}"
    )


if __name__ == "__main__":
    main()
