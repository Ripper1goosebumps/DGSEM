from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd


def build_element_triangulation(
    frame: pd.DataFrame, degree: int
) -> mtri.Triangulation:
    nodes_1d = degree + 1
    expected_nodes = nodes_1d * nodes_1d
    triangles: list[tuple[int, int, int]] = []

    for element, group in frame.groupby("global_element", sort=True):
        ordered = group.sort_values("node")
        if len(ordered) != expected_nodes:
            raise RuntimeError(
                f"Element {element} has {len(ordered)} nodes; "
                f"expected {expected_nodes}."
            )
        node_ids = ordered.index.to_numpy()
        expected_ids = np.arange(expected_nodes)
        if not np.array_equal(ordered["node"].to_numpy(), expected_ids):
            raise RuntimeError(f"Element {element} node numbering is incomplete.")

        for j in range(degree):
            for i in range(degree):
                n00 = node_ids[j * nodes_1d + i]
                n10 = node_ids[j * nodes_1d + i + 1]
                n01 = node_ids[(j + 1) * nodes_1d + i]
                n11 = node_ids[(j + 1) * nodes_1d + i + 1]
                triangles.append((n00, n10, n11))
                triangles.append((n00, n11, n01))

    return mtri.Triangulation(
        frame["x"].to_numpy(), frame["y"].to_numpy(), np.asarray(triangles)
    )


def contour_levels(values: np.ndarray, count: int) -> np.ndarray:
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum <= minimum:
        padding = max(1.0, abs(minimum)) * 1.0e-12
        minimum -= padding
        maximum += padding
    return np.linspace(minimum, maximum, count)


def finish_axes(ax: plt.Axes, radius: float) -> None:
    cylinder = plt.Circle(
        (0.0, 0.0), radius, facecolor="white", edgecolor="black",
        linewidth=1.2, zorder=10
    )
    ax.add_patch(cylinder)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)


def plot_filled(
    triangulation: mtri.Triangulation,
    values: np.ndarray,
    label: str,
    title: str,
    output: Path,
    radius: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    levels = contour_levels(values, 41)
    filled = ax.tricontourf(
        triangulation, values, levels=levels, cmap="viridis", extend="both"
    )
    ax.tricontour(
        triangulation, values, levels=levels[::4], colors="black",
        linewidths=0.35, alpha=0.55
    )
    finish_axes(ax, radius)
    ax.set_title(title)
    colorbar = fig.colorbar(filled, ax=ax, shrink=0.88)
    colorbar.set_label(label)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_mach_lines(
    triangulation: mtri.Triangulation,
    values: np.ndarray,
    output: Path,
    radius: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    levels = contour_levels(values, 25)
    contours = ax.tricontour(
        triangulation, values, levels=levels, colors="black", linewidths=0.7
    )
    ax.clabel(contours, contours.levels[::3], inline=True, fontsize=7,
              fmt="%.3f")
    finish_axes(ax, radius)
    ax.set_title("Euler flow around a cylinder: Mach contours")
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot merged MPI HOHQ cylinder Euler solution."
    )
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cylinder-radius", type=float, default=0.35)
    args = parser.parse_args()

    frame = pd.read_csv(args.solution).reset_index(drop=True)
    metadata = pd.read_csv(args.metadata).iloc[0]
    degree = int(metadata["degree"])
    expected_rows = int(metadata["global_elements"]) * (degree + 1) ** 2
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(frame)} rows; expected {expected_rows}."
        )

    triangulation = build_element_triangulation(frame, degree)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "dgsem2d_euler_imported_hohq_cylinder_mpi"

    plot_filled(
        triangulation, frame["rho"].to_numpy(), "density",
        "Euler flow around a cylinder: density",
        args.output_dir / f"{prefix}_density_contour.png",
        args.cylinder_radius,
    )
    plot_filled(
        triangulation, frame["p"].to_numpy(), "pressure",
        "Euler flow around a cylinder: pressure",
        args.output_dir / f"{prefix}_pressure_contour.png",
        args.cylinder_radius,
    )
    plot_filled(
        triangulation, frame["mach"].to_numpy(), "Mach number",
        "Euler flow around a cylinder: Mach number",
        args.output_dir / f"{prefix}_mach_contour.png",
        args.cylinder_radius,
    )
    plot_mach_lines(
        triangulation, frame["mach"].to_numpy(),
        args.output_dir / f"{prefix}_mach_contours_bw.png",
        args.cylinder_radius,
    )

    print(f"rows={len(frame)}")
    print(f"triangles={len(triangulation.triangles)}")
    print(f"output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
