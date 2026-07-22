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


PREFIX = "dgsem2d_euler_subsonic_cylinder_annulus_mpi"
SOLUTION_PATTERN = f"{PREFIX}_solution_rank*.csv"
CP_PATTERN = f"{PREFIX}_cylinder_cp_rank*.csv"

SOLUTION_COLUMNS = {
    "time",
    "rank",
    "global_element",
    "node",
    "x",
    "y",
    "rho",
    "u",
    "v",
    "p",
    "mach",
}
CP_COLUMNS = {"time", "rank", "global_element", "node", "theta", "pressure", "cp"}


def default_input_dir() -> Path:
    return (
        Path.home()
        / "Desktop/dgsem_runs/subsonic_cylinder_annulus_mpi/"
        "subsonic_cylinder_annulus_mpi_64*64_N3"
    )


def read_metadata(path: Path) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise RuntimeError(f"Metadata file is empty: {path}")
    return frame.iloc[0]


def load_rank_files(
    input_dir: Path, pattern: str, required_columns: set[str], label: str
) -> tuple[pd.DataFrame, int]:
    paths = sorted(input_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No {label} files matching {pattern!r} in {input_dir}")

    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = required_columns.difference(frame.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"{path} is missing required columns: {names}")
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise RuntimeError(f"All {label} files matching {pattern!r} are empty.")
    merged = pd.concat(frames, ignore_index=True)
    if merged.empty:
        raise RuntimeError(f"Merged {label} data is empty.")
    return merged, len(paths)


def build_element_triangulation(frame: pd.DataFrame, degree: int) -> mtri.Triangulation:
    nodes_1d = degree + 1
    expected_nodes = nodes_1d * nodes_1d
    triangles: list[tuple[int, int, int]] = []

    ordered_frame = frame.sort_values(["global_element", "node"]).reset_index(drop=True)
    for element, group in ordered_frame.groupby("global_element", sort=True):
        ordered = group.sort_values("node")
        if len(ordered) != expected_nodes:
            raise RuntimeError(
                f"Element {element} has {len(ordered)} nodes; expected {expected_nodes}."
            )
        if not np.array_equal(ordered["node"].to_numpy(), np.arange(expected_nodes)):
            raise RuntimeError(f"Element {element} node numbering is incomplete.")

        ids = ordered.index.to_numpy()
        for j in range(degree):
            for i in range(degree):
                n00 = ids[j * nodes_1d + i]
                n10 = ids[j * nodes_1d + i + 1]
                n01 = ids[(j + 1) * nodes_1d + i]
                n11 = ids[(j + 1) * nodes_1d + i + 1]
                triangles.append((n00, n10, n11))
                triangles.append((n00, n11, n01))

    return mtri.Triangulation(
        ordered_frame["x"].to_numpy(),
        ordered_frame["y"].to_numpy(),
        np.asarray(triangles),
    )


def crop_triangulation(
    triangulation: mtri.Triangulation, radius: float
) -> mtri.Triangulation:
    triangles = triangulation.triangles
    x = triangulation.x
    y = triangulation.y
    cx = np.mean(x[triangles], axis=1)
    cy = np.mean(y[triangles], axis=1)
    keep = np.hypot(cx, cy) <= radius
    if not np.any(keep):
        raise RuntimeError(f"No triangles remain inside plot radius {radius:g}.")
    return mtri.Triangulation(x, y, triangles[keep])


def contour_levels(values: np.ndarray, count: int) -> np.ndarray:
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    if maximum <= minimum:
        padding = max(1.0, abs(minimum)) * 1.0e-12
        minimum -= padding
        maximum += padding
    return np.linspace(minimum, maximum, count)


def finish_flow_axes(ax: plt.Axes, cylinder_radius: float, plot_radius: float) -> None:
    cylinder = plt.Circle(
        (0.0, 0.0),
        cylinder_radius,
        facecolor="white",
        edgecolor="black",
        linewidth=1.2,
        zorder=10,
    )
    ax.add_patch(cylinder)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-plot_radius, plot_radius)
    ax.set_ylim(-plot_radius, plot_radius)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def plot_filled_contour(
    triangulation: mtri.Triangulation,
    values: np.ndarray,
    level_source: np.ndarray,
    label: str,
    title: str,
    output: Path,
    cylinder_radius: float,
    plot_radius: float,
    levels: int,
    cmap: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    level_values = contour_levels(level_source, levels)
    filled = ax.tricontourf(
        triangulation, values, levels=level_values, cmap=cmap, extend="both"
    )
    ax.tricontour(
        triangulation,
        values,
        levels=level_values[:: max(1, levels // 10)],
        colors="black",
        linewidths=0.28,
        alpha=0.45,
    )
    finish_flow_axes(ax, cylinder_radius, plot_radius)
    ax.set_title(title)
    colorbar = fig.colorbar(filled, ax=ax, shrink=0.86)
    colorbar.set_label(label)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def plot_mach_lines(
    triangulation: mtri.Triangulation,
    values: np.ndarray,
    title: str,
    output: Path,
    cylinder_radius: float,
    plot_radius: float,
    levels: int,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    level_values = contour_levels(values, levels)
    contours = ax.tricontour(
        triangulation, values, levels=level_values, colors="black", linewidths=0.65
    )
    ax.clabel(contours, contours.levels[::3], inline=True, fontsize=7, fmt="%.3f")
    finish_flow_axes(ax, cylinder_radius, plot_radius)
    ax.set_title(title)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def averaged_cp(frame: pd.DataFrame) -> pd.DataFrame:
    cp = frame.copy()
    cp["theta"] = np.mod(cp["theta"].to_numpy(dtype=float), 2.0 * np.pi)
    cp["theta_key"] = np.round(cp["theta"], 12)
    grouped = (
        cp.groupby("theta_key", as_index=False)
        .agg(theta=("theta", "mean"), cp=("cp", "mean"), pressure=("pressure", "mean"))
        .sort_values("theta")
        .reset_index(drop=True)
    )
    if grouped.empty:
        raise RuntimeError("Averaged Cp data is empty.")
    first = grouped.iloc[[0]].copy()
    first.loc[:, "theta"] = first["theta"] + 2.0 * np.pi
    return pd.concat([grouped, first], ignore_index=True)


def plot_cp(cp: pd.DataFrame, title: str, output: Path, dpi: int) -> None:
    theta = cp["theta"].to_numpy()
    theta_deg = np.degrees(theta)
    cp_values = cp["cp"].to_numpy()
    reference = 1.0 - 4.0 * np.sin(theta) ** 2

    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    ax.plot(theta_deg, cp_values, color="black", linewidth=1.4, label="DGSEM")
    ax.plot(
        theta_deg,
        reference,
        color="tab:blue",
        linestyle="--",
        linewidth=1.0,
        label=r"$1 - 4\sin^2\theta$",
    )
    ax.set_xlim(0.0, 360.0)
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel(r"$C_p$")
    ax.set_title(title)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MPI DGSEM Euler subsonic annular-cylinder results."
    )
    parser.add_argument("--input-dir", type=Path, default=default_input_dir())
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Metadata CSV. Defaults to <input-dir>/dgsem2d_euler_subsonic_cylinder_annulus_mpi_metadata.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated PNG files. Defaults to <input-dir>/plots.",
    )
    parser.add_argument(
        "--range-reference-dir",
        type=Path,
        default=None,
        help=(
            "Optional second run directory whose values are included when "
            "choosing contour ranges. Use the opposite A/B case so both "
            "sets of plots have identical color scales."
        ),
    )
    parser.add_argument(
        "--plot-radius",
        type=float,
        default=3.0,
        help="Near-field radius shown in contour plots.",
    )
    parser.add_argument("--levels", type=int, default=41)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", default="viridis")
    return parser.parse_args()


def add_entropy_error(frame: pd.DataFrame, metadata: pd.Series) -> None:
    gamma = float(metadata["gamma"])
    rho_inf = float(metadata["rho_inf"])
    p_inf = float(metadata["p_inf"])
    frame["entropy_error"] = (
        (frame["p"] / p_inf) / (frame["rho"] / rho_inf) ** gamma - 1.0
    )


def print_farfield_entropy_report(
    solution: pd.DataFrame, metadata: pd.Series
) -> None:
    radius = np.hypot(
        solution["x"].to_numpy(dtype=float),
        solution["y"].to_numpy(dtype=float),
    )
    outer_radius = float(metadata["outer_radius"])
    tolerance = 1.0e-10 * max(1.0, outer_radius)
    farfield = np.abs(radius - outer_radius) <= tolerance
    if not np.any(farfield):
        raise RuntimeError(
            f"No solution nodes found on outer radius {outer_radius:g}."
        )

    angle = np.radians(float(metadata["aoa_deg"]))
    speed = float(metadata["u_inf"])
    velocity_inf = np.array([speed * np.cos(angle), speed * np.sin(angle)])
    normal_x = solution["x"].to_numpy(dtype=float) / radius
    normal_y = solution["y"].to_numpy(dtype=float) / radius
    freestream_normal_velocity = (
        velocity_inf[0] * normal_x + velocity_inf[1] * normal_y
    )
    entropy_error = solution["entropy_error"].to_numpy(dtype=float)

    for label, region in [
        ("inflow", farfield & (freestream_normal_velocity < 0.0)),
        ("outflow", farfield & (freestream_normal_velocity >= 0.0)),
    ]:
        values = entropy_error[region]
        if values.size == 0:
            raise RuntimeError(f"No farfield {label} nodes were found.")
        print(f"farfield_{label}_nodes={values.size}")
        print(f"farfield_{label}_entropy_signed_mean={np.mean(values):.15g}")
        print(f"farfield_{label}_entropy_mean_abs={np.mean(np.abs(values)):.15g}")
        print(f"farfield_{label}_entropy_rms={np.sqrt(np.mean(values * values)):.15g}")
        print(f"farfield_{label}_entropy_linf={np.max(np.abs(values)):.15g}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser()
    metadata_path = (
        args.metadata.expanduser()
        if args.metadata is not None
        else input_dir / f"{PREFIX}_metadata.csv"
    )
    output_dir = (
        args.output_dir.expanduser()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_metadata(metadata_path)
    degree = int(metadata["degree"])
    ranks = int(metadata["ranks"])
    global_elements = int(metadata["global_elements"])
    cylinder_radius = float(metadata["cylinder_radius"])

    solution, solution_files = load_rank_files(
        input_dir, SOLUTION_PATTERN, SOLUTION_COLUMNS, "solution"
    )
    cp_frame, cp_files = load_rank_files(input_dir, CP_PATTERN, CP_COLUMNS, "Cp")

    expected_rows = global_elements * (degree + 1) ** 2
    if len(solution) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(solution)} rows; expected {expected_rows}."
        )
    if solution_files != ranks:
        raise RuntimeError(f"Found {solution_files} solution files; metadata expects {ranks}.")
    if cp_files != ranks:
        raise RuntimeError(f"Found {cp_files} Cp files; metadata expects {ranks}.")

    triangulation = build_element_triangulation(solution, degree)
    crop_radius = args.plot_radius * np.sqrt(2.0) * 1.05
    near_triangulation = crop_triangulation(triangulation, crop_radius)
    farfield_label = str(metadata.get("farfield_boundary", "unspecified"))
    case_label = (
        f"N={degree}, {int(metadata['radial_elements'])}x"
        f"{int(metadata['angular_elements'])}, "
        f"Ma={float(metadata['mach_inf']):g}, t={float(metadata['final_time']):g}, "
        f"farfield={farfield_label}"
    )
    add_entropy_error(solution, metadata)

    reference_solution: pd.DataFrame | None = None
    if args.range_reference_dir is not None:
        reference_dir = args.range_reference_dir.expanduser()
        reference_metadata = read_metadata(reference_dir / f"{PREFIX}_metadata.csv")
        for column in [
            "degree",
            "radial_elements",
            "angular_elements",
            "gamma",
            "rho_inf",
            "p_inf",
        ]:
            if reference_metadata[column] != metadata[column]:
                raise RuntimeError(
                    f"Range-reference metadata differs in {column}: "
                    f"{reference_metadata[column]} != {metadata[column]}."
                )
        reference_solution, reference_files = load_rank_files(
            reference_dir, SOLUTION_PATTERN, SOLUTION_COLUMNS, "reference solution"
        )
        if reference_files != int(reference_metadata["ranks"]):
            raise RuntimeError(
                f"Found {reference_files} reference files; metadata expects "
                f"{int(reference_metadata['ranks'])}."
            )
        add_entropy_error(reference_solution, reference_metadata)

    outputs: list[Path] = []
    for field, label, suffix in [
        ("rho", "density", "density"),
        ("p", "pressure", "pressure"),
        ("mach", "Mach number", "mach"),
        ("entropy_error", "isentropic error", "entropy_error"),
    ]:
        level_source = solution[field].to_numpy()
        if reference_solution is not None:
            level_source = np.concatenate(
                [level_source, reference_solution[field].to_numpy()]
            )
        output = output_dir / f"{PREFIX}_{suffix}_near_field.png"
        plot_filled_contour(
            near_triangulation,
            solution[field].to_numpy(),
            level_source,
            label,
            f"Subsonic cylinder annulus: {label} ({case_label})",
            output,
            cylinder_radius,
            args.plot_radius,
            args.levels,
            args.cmap,
            args.dpi,
        )
        outputs.append(output)

    mach_lines = output_dir / f"{PREFIX}_mach_contours_bw_near_field.png"
    plot_mach_lines(
        near_triangulation,
        solution["mach"].to_numpy(),
        f"Subsonic cylinder annulus: Mach contours ({case_label})",
        mach_lines,
        cylinder_radius,
        args.plot_radius,
        25,
        args.dpi,
    )
    outputs.append(mach_lines)

    cp = averaged_cp(cp_frame)
    cp_output = output_dir / f"{PREFIX}_cylinder_cp.png"
    plot_cp(cp, f"Cylinder pressure coefficient ({case_label})", cp_output, args.dpi)
    outputs.append(cp_output)

    print(f"input_dir={input_dir}")
    print(f"metadata={metadata_path}")
    print(f"solution_files={solution_files}")
    print(f"cp_files={cp_files}")
    print(f"solution_rows={len(solution)}")
    print(f"triangles={len(triangulation.triangles)}")
    print(f"mach_range=[{solution['mach'].min():.15g}, {solution['mach'].max():.15g}]")
    print(
        "entropy_error_range="
        f"[{solution['entropy_error'].min():.15g}, "
        f"{solution['entropy_error'].max():.15g}]"
    )
    print_farfield_entropy_report(solution, metadata)
    print(f"cp_range=[{cp['cp'].min():.15g}, {cp['cp'].max():.15g}]")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
