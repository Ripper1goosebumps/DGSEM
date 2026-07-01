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
import numpy as np
import pandas as pd


FILE_PATTERN = (
    "dgsem2d_euler_double_mach_reflection_mpi_solution_rank*.csv"
)
METADATA_NAME = "dgsem2d_euler_double_mach_reflection_mpi_metadata.csv"
OUTPUT_PREFIX = "dgsem2d_euler_double_mach_reflection_mpi"
REQUIRED_COLUMNS = {
    "time",
    "rank",
    "global_element",
    "node",
    "x",
    "y",
    "rho",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot density contours and a schlieren field from MPI rank CSV "
            "files for the 2D Euler double-Mach-reflection problem."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing the MPI rank solution CSV files.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Metadata CSV (default: INPUT_DIR metadata file).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: INPUT_DIR).",
    )
    parser.add_argument(
        "--samples-per-element",
        type=int,
        default=6,
        help="Uniform visualization intervals per element edge.",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=40,
        help="Number of density contour levels.",
    )
    parser.add_argument("--xmin", type=float, default=0.0)
    parser.add_argument("--xmax", type=float, default=4.0)
    parser.add_argument("--ymin", type=float, default=0.0)
    parser.add_argument("--ymax", type=float, default=1.0)
    return parser.parse_args()


def load_metadata(path: Path) -> pd.Series:
    table = pd.read_csv(path)
    if table.empty:
        raise RuntimeError(f"Metadata CSV is empty: {path}")
    return table.iloc[0]


def load_rank_files(input_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    paths = sorted(input_dir.glob(FILE_PATTERN))
    if not paths:
        raise FileNotFoundError(
            f"No files matching {FILE_PATTERN!r} were found in {input_dir}."
        )

    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(
            path,
            usecols=lambda name: name in REQUIRED_COLUMNS,
        )
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"{path} is missing required columns: {names}")
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["global_element", "node"]).reset_index(drop=True)
    if merged.empty:
        raise RuntimeError("The MPI rank CSV files contain no solution rows.")
    return merged, paths


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    weights = np.ones_like(nodes, dtype=float)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
    return weights


def interpolation_matrix(nodes: np.ndarray, samples: np.ndarray) -> np.ndarray:
    weights = barycentric_weights(nodes)
    matrix = np.empty((len(samples), len(nodes)), dtype=float)
    for row, sample in enumerate(samples):
        exact = np.flatnonzero(np.isclose(sample, nodes, rtol=0.0, atol=1.0e-14))
        if exact.size:
            matrix[row, :] = 0.0
            matrix[row, exact[0]] = 1.0
            continue
        terms = weights / (sample - nodes)
        matrix[row, :] = terms / terms.sum()
    return matrix


def reference_nodes(first_element: pd.DataFrame, degree: int) -> np.ndarray:
    x_nodes = np.sort(first_element["x"].unique())
    if len(x_nodes) != degree + 1:
        raise RuntimeError(
            f"Expected {degree + 1} x nodes in the first element; "
            f"found {len(x_nodes)}."
        )
    midpoint = 0.5 * (x_nodes[0] + x_nodes[-1])
    half_width = 0.5 * (x_nodes[-1] - x_nodes[0])
    if half_width <= 0.0:
        raise RuntimeError("The first element has zero x width.")
    return (x_nodes - midpoint) / half_width


def reconstruct_density(
    frame: pd.DataFrame,
    degree: int,
    num_elements_x: int,
    num_elements_y: int,
    samples_per_element: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if samples_per_element < 1:
        raise ValueError("--samples-per-element must be at least 1.")

    nodes_per_axis = degree + 1
    nodes_per_element = nodes_per_axis**2
    expected_elements = num_elements_x * num_elements_y
    groups = {
        int(element): table.sort_values("node")
        for element, table in frame.groupby("global_element", sort=True)
    }
    if len(groups) != expected_elements:
        raise RuntimeError(
            f"Found {len(groups)} global elements; expected {expected_elements}."
        )

    first = groups[0]
    reference = reference_nodes(first, degree)
    sample_reference = np.linspace(-1.0, 1.0, samples_per_element + 1)
    interpolation = interpolation_matrix(reference, sample_reference)

    nx_plot = num_elements_x * samples_per_element + 1
    ny_plot = num_elements_y * samples_per_element + 1
    density_sum = np.zeros((ny_plot, nx_plot), dtype=float)
    sample_count = np.zeros((ny_plot, nx_plot), dtype=np.uint8)

    for element in range(expected_elements):
        local = groups[element]
        if len(local) != nodes_per_element:
            raise RuntimeError(
                f"Element {element} has {len(local)} nodes; "
                f"expected {nodes_per_element}."
            )
        if not np.array_equal(local["node"].to_numpy(), np.arange(nodes_per_element)):
            raise RuntimeError(f"Element {element} node numbering is incomplete.")

        nodal_density = local["rho"].to_numpy().reshape(
            nodes_per_axis, nodes_per_axis
        )
        dense_density = interpolation @ nodal_density @ interpolation.T

        element_x = element % num_elements_x
        element_y = element // num_elements_x
        x_start = element_x * samples_per_element
        y_start = element_y * samples_per_element
        x_slice = slice(x_start, x_start + samples_per_element + 1)
        y_slice = slice(y_start, y_start + samples_per_element + 1)
        density_sum[y_slice, x_slice] += dense_density
        sample_count[y_slice, x_slice] += 1

    if np.any(sample_count == 0):
        raise RuntimeError("The reconstructed visualization grid has missing points.")

    density = density_sum / sample_count
    x_values = np.linspace(float(frame["x"].min()), float(frame["x"].max()), nx_plot)
    y_values = np.linspace(float(frame["y"].min()), float(frame["y"].max()), ny_plot)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    return x_grid, y_grid, density


def schlieren_field(density: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    gradient_y, gradient_x = np.gradient(density, y, x, edge_order=2)
    magnitude = np.hypot(gradient_x, gradient_y)
    maximum = float(np.nanmax(magnitude))
    if maximum <= 0.0:
        return np.ones_like(density)
    return np.exp(-20.0 * magnitude / maximum)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def format_axis(
    ax: plt.Axes, xmin: float, xmax: float, ymin: float, ymax: float
) -> None:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$", fontsize=11)
    ax.set_ylabel(r"$y$", fontsize=11)
    ax.tick_params(axis="both", labelsize=9, length=4)
    ax.grid(False)


def case_label(metadata: pd.Series) -> str:
    return (
        f"N={int(metadata['degree'])}, "
        f"{int(metadata['num_elements_x'])}x{int(metadata['num_elements_y'])}, "
        f"t={float(metadata['end_time']):g}"
    )


def plot_density_contours(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    density: np.ndarray,
    metadata: pd.Series,
    output: Path,
    level_count: int,
    bounds: tuple[float, float, float, float],
) -> None:
    density_min = float(np.nanmin(density))
    density_max = float(np.nanmax(density))
    levels = np.linspace(density_min, density_max, level_count)

    fig, ax = plt.subplots(figsize=(12.0, 3.35), dpi=320)
    ax.contour(
        x_grid,
        y_grid,
        density,
        levels=levels,
        colors="black",
        linewidths=0.42,
    )
    format_axis(ax, *bounds)
    ax.set_title(f"Double Mach reflection: density contours ({case_label(metadata)})")
    fig.tight_layout(pad=0.45)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_density_color(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    density: np.ndarray,
    metadata: pd.Series,
    output: Path,
    bounds: tuple[float, float, float, float],
) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 3.35), dpi=320)
    density_plot = ax.pcolormesh(
        x_grid, y_grid, density, shading="auto", cmap="turbo"
    )
    format_axis(ax, *bounds)
    ax.set_title(f"Double Mach reflection: density ({case_label(metadata)})")
    density_bar = fig.colorbar(density_plot, ax=ax, fraction=0.025, pad=0.015)
    density_bar.set_label(r"$\rho$", fontsize=9)
    density_bar.ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.45)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_schlieren(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    density: np.ndarray,
    metadata: pd.Series,
    output: Path,
    bounds: tuple[float, float, float, float],
) -> None:
    x_values = x_grid[0, :]
    y_values = y_grid[:, 0]
    schlieren = schlieren_field(density, x_values, y_values)

    fig, ax = plt.subplots(figsize=(12.0, 3.35), dpi=320)
    schlieren_plot = ax.pcolormesh(
        x_grid,
        y_grid,
        schlieren,
        shading="auto",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    format_axis(ax, *bounds)
    ax.set_title(f"Double Mach reflection: schlieren ({case_label(metadata)})")
    schlieren_bar = fig.colorbar(schlieren_plot, ax=ax, fraction=0.025, pad=0.015)
    schlieren_bar.set_label(r"$\exp(-20|\nabla\rho|/|\nabla\rho|_{\max})$", fontsize=9)
    schlieren_bar.ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.45)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.levels < 2:
        raise ValueError("--levels must be at least 2.")
    if args.xmax <= args.xmin or args.ymax <= args.ymin:
        raise ValueError("Plot bounds must have positive width and height.")

    metadata_path = args.metadata or (args.input_dir / METADATA_NAME)
    output_dir = args.output_dir or args.input_dir
    metadata = load_metadata(metadata_path)
    frame, paths = load_rank_files(args.input_dir)

    expected_ranks = int(metadata["num_ranks"])
    expected_rows = (
        int(metadata["global_elements"]) * (int(metadata["degree"]) + 1) ** 2
    )
    if len(paths) != expected_ranks:
        raise RuntimeError(
            f"Found {len(paths)} rank files; metadata expects {expected_ranks}."
        )
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(frame)} rows; expected {expected_rows}."
        )
    if frame["time"].nunique() != 1:
        raise RuntimeError("Rank files do not contain one consistent output time.")

    x_grid, y_grid, density = reconstruct_density(
        frame,
        int(metadata["degree"]),
        int(metadata["num_elements_x"]),
        int(metadata["num_elements_y"]),
        args.samples_per_element,
    )

    configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    bounds = (args.xmin, args.xmax, args.ymin, args.ymax)
    contour_output = output_dir / f"{OUTPUT_PREFIX}_density_contours_bw.png"
    density_output = output_dir / f"{OUTPUT_PREFIX}_density_color.png"
    schlieren_output = output_dir / f"{OUTPUT_PREFIX}_schlieren.png"
    plot_density_contours(
        x_grid,
        y_grid,
        density,
        metadata,
        contour_output,
        args.levels,
        bounds,
    )
    plot_density_color(x_grid, y_grid, density, metadata, density_output, bounds)
    plot_schlieren(x_grid, y_grid, density, metadata, schlieren_output, bounds)

    print(f"rank files : {len(paths)}")
    print(f"CSV rows   : {len(frame)}")
    print(f"plot grid  : {density.shape[1]} x {density.shape[0]}")
    print(f"rho range  : [{np.nanmin(density):.15g}, {np.nanmax(density):.15g}]")
    print(f"contours   : {contour_output}")
    print(f"density    : {density_output}")
    print(f"schlieren  : {schlieren_output}")


if __name__ == "__main__":
    main()
