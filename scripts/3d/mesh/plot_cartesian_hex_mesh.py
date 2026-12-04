#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from numpy.polynomial.legendre import Legendre


HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
HEX_FACES = (
    (0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4),
    (3, 2, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7),
)
CORNER_SIGNS = np.asarray(
    [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
)


def parse_legacy_vtk(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tokens = path.read_text(encoding="utf-8").split()
    points_index = tokens.index("POINTS")
    num_points = int(tokens[points_index + 1])
    point_start = points_index + 3
    points = np.asarray(
        tokens[point_start:point_start + 3 * num_points], dtype=float
    ).reshape(num_points, 3)

    cells_index = tokens.index("CELLS")
    num_cells = int(tokens[cells_index + 1])
    cursor = cells_index + 3
    cells = []
    for _ in range(num_cells):
        num_cell_points = int(tokens[cursor])
        cursor += 1
        if num_cell_points != 8:
            raise ValueError("This preview expects VTK_HEXAHEDRON cells.")
        cells.append([int(value) for value in tokens[cursor:cursor + 8]])
        cursor += 8
    return points, np.asarray(cells, dtype=int)


def lgl_nodes(degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("degree must be at least one")
    if degree == 1:
        return np.asarray([-1.0, 1.0])
    interior = Legendre.basis(degree).deriv().roots()
    return np.concatenate(([-1.0], interior, [1.0]))


def mapped_dg_nodes(corners: np.ndarray, degree: int) -> np.ndarray:
    nodes = lgl_nodes(degree)
    mapped = []
    for t in nodes:
        for s in nodes:
            for r in nodes:
                reference = np.asarray([r, s, t])
                shape = 0.125 * np.prod(
                    1.0 + CORNER_SIGNS * reference[None, :], axis=1
                )
                mapped.append(shape @ corners)
    return np.asarray(mapped)


def unique_edges(cells: np.ndarray) -> list[tuple[int, int]]:
    edges = set()
    for cell in cells:
        for local_a, local_b in HEX_EDGES:
            node_a = int(cell[local_a])
            node_b = int(cell[local_b])
            edges.add(tuple(sorted((node_a, node_b))))
    return sorted(edges)


def plot_mesh(
    vtk_path: Path,
    output_path: Path,
    degree: int,
    highlighted_element: int,
) -> None:
    points, cells = parse_legacy_vtk(vtk_path)
    if highlighted_element < 0 or highlighted_element >= len(cells):
        raise ValueError("highlighted element is outside the VTK cell range")

    figure = plt.figure(figsize=(10.8, 7.8), dpi=180, facecolor="#f7f9fc")
    axes = figure.add_subplot(111, projection="3d", facecolor="#f7f9fc")

    segments = [[points[node_a], points[node_b]]
                for node_a, node_b in unique_edges(cells)]
    axes.add_collection3d(
        Line3DCollection(segments, colors="#65758d", linewidths=0.85, alpha=0.72)
    )

    highlighted_cell = cells[highlighted_element]
    highlighted_corners = points[highlighted_cell]
    highlighted_faces = [highlighted_corners[list(face)] for face in HEX_FACES]
    axes.add_collection3d(
        Poly3DCollection(
            highlighted_faces,
            facecolors="#4f8fe8",
            edgecolors="#1665c1",
            linewidths=1.8,
            alpha=0.18,
        )
    )
    dg_nodes = mapped_dg_nodes(highlighted_corners, degree)
    axes.scatter(
        dg_nodes[:, 0],
        dg_nodes[:, 1],
        dg_nodes[:, 2],
        s=17,
        c="#ed7d31",
        edgecolors="white",
        linewidths=0.35,
        alpha=0.98,
        depthshade=True,
    )

    data_min = points.min(axis=0)
    data_max = points.max(axis=0)
    span = data_max - data_min
    padding = 0.06 * span.max()
    axes.set_xlim(data_min[0] - padding, data_max[0] + padding)
    axes.set_ylim(data_min[1] - padding, data_max[1] + padding)
    axes.set_zlim(data_min[2] - padding, data_max[2] + padding)
    axes.set_box_aspect(span)
    axes.view_init(elev=25.0, azim=-56.0)

    axes.set_xlabel("x", labelpad=8, color="#34435a")
    axes.set_ylabel("y", labelpad=8, color="#34435a")
    axes.set_zlabel("z", labelpad=8, color="#34435a")
    axes.tick_params(colors="#64748b", labelsize=8, pad=1)
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor("#cbd5e1")
        axis._axinfo["grid"]["color"] = (0.78, 0.82, 0.88, 0.35)

    figure.suptitle(
        "3D Cartesian DGSEM Mesh",
        x=0.5,
        y=0.965,
        fontsize=17,
        fontweight="bold",
        color="#172033",
    )
    axes.set_title(
        f"{len(cells)} hexahedra · degree N = {degree} · "
        f"{(degree + 1) ** 3} LGL nodes in highlighted element",
        fontsize=10,
        color="#536176",
        pad=13,
    )
    legend = [
        Line2D([0], [0], color="#65758d", lw=1.2, label="Hexahedral mesh"),
        Line2D([0], [0], color="#1665c1", lw=3.0, label="Highlighted element"),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#ed7d31",
            markeredgecolor="white", markersize=7, label="LGL solution nodes"
        ),
    ]
    axes.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.98),
        frameon=True,
        framealpha=0.94,
        edgecolor="#d7deea",
        fontsize=8.5,
    )
    axes.text2D(
        0.99,
        0.015,
        f"Bounds: x=[{data_min[0]:g}, {data_max[0]:g}], "
        f"y=[{data_min[1]:g}, {data_max[1]:g}], "
        f"z=[{data_min[2]:g}, {data_max[2]:g}]",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#64748b",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.89)
    figure.savefig(output_path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a legacy VTK hexahedral mesh generated by DGSEM."
    )
    parser.add_argument("vtk", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--highlight-element", type=int, default=18)
    args = parser.parse_args()
    plot_mesh(args.vtk, args.output, args.degree, args.highlight_element)


if __name__ == "__main__":
    main()
