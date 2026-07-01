from __future__ import annotations

import argparse
import os
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd


FILE_PATTERN = "dgsem2d_euler_imported_hohq_cylinder_mpi_solution_rank*.csv"
REQUIRED_COLUMNS = {
    "time",
    "rank",
    "global_element",
    "node",
    "x",
    "y",
    "rho",
    "p",
    "mach",
}


def load_solution(
    solution: Path | None, input_dir: Path | None
) -> tuple[pd.DataFrame, int]:
    if input_dir is None:
        if solution is None:
            raise RuntimeError("Either --solution or --input-dir is required.")
        paths = [solution]
    else:
        paths = sorted(input_dir.glob(FILE_PATTERN))
        if not paths:
            raise FileNotFoundError(
                f"No files matching {FILE_PATTERN!r} were found in {input_dir}."
            )

    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"{path} is missing required columns: {names}")
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["global_element", "node"]).reset_index(drop=True)
    if merged.empty:
        raise RuntimeError("The cylinder solution CSV data is empty.")
    return merged, len(paths)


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
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    levels = contour_levels(values, 25)
    contours = ax.tricontour(
        triangulation, values, levels=levels, colors="black", linewidths=0.7
    )
    ax.clabel(contours, contours.levels[::3], inline=True, fontsize=7,
              fmt="%.3f")
    finish_axes(ax, radius)
    ax.set_title(title)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot merged MPI HOHQ cylinder Euler solution."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--solution", type=Path)
    source.add_argument(
        "--input-dir",
        type=Path,
        help="Directory containing all MPI rank solution CSV files.",
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cylinder-radius", type=float, default=0.35)
    parser.add_argument(
        "--mach-only",
        action="store_true",
        help="Generate only the colored and black-and-white Mach contour plots.",
    )
    args = parser.parse_args()

    frame, source_file_count = load_solution(args.solution, args.input_dir)
    metadata = pd.read_csv(args.metadata).iloc[0]
    degree = int(metadata["degree"])
    expected_ranks = int(metadata["ranks"])
    expected_rows = int(metadata["global_elements"]) * (degree + 1) ** 2
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(frame)} rows; expected {expected_rows}."
        )
    if args.input_dir is not None and source_file_count != expected_ranks:
        raise RuntimeError(
            f"Found {source_file_count} rank files; metadata expects "
            f"{expected_ranks}."
        )

    triangulation = build_element_triangulation(frame, degree)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            args.input_dir
            if args.input_dir is not None
            else args.solution.parent
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "dgsem2d_euler_imported_hohq_cylinder_mpi"
    case_label = (
        f"N={degree}, Ma_inf={float(metadata['mach_inf']):g}, "
        f"t={float(metadata['final_time']):g}"
    )

    if not args.mach_only:
        plot_filled(
            triangulation, frame["rho"].to_numpy(), "density",
            f"Euler flow around a cylinder: density ({case_label})",
            output_dir / f"{prefix}_density_contour.png",
            args.cylinder_radius,
        )
        plot_filled(
            triangulation, frame["p"].to_numpy(), "pressure",
            f"Euler flow around a cylinder: pressure ({case_label})",
            output_dir / f"{prefix}_pressure_contour.png",
            args.cylinder_radius,
        )
    plot_filled(
        triangulation, frame["mach"].to_numpy(), "Mach number",
        f"Euler flow around a cylinder: Mach number ({case_label})",
        output_dir / f"{prefix}_mach_contour.png",
        args.cylinder_radius,
    )
    plot_mach_lines(
        triangulation, frame["mach"].to_numpy(),
        output_dir / f"{prefix}_mach_contours_bw.png",
        args.cylinder_radius,
        f"Euler flow around a cylinder: Mach contours ({case_label})",
    )

    print(f"source_files={source_file_count}")
    print(f"rows={len(frame)}")
    print(f"triangles={len(triangulation.triangles)}")
    print(f"mach_range=[{frame['mach'].min():.15g}, {frame['mach'].max():.15g}]")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
