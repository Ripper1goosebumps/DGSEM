from __future__ import annotations

import argparse
import os
import re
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


PREFIX = "dgsem2d_navier_stokes_vortex_street_mpi"
DEFAULT_INPUT_DIR = (
    Path.home() / "Desktop/dgsem_runs/vortex_street_mpi/vortex_street_mpi_001"
)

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
    "vorticity",
}
CYLINDER_COLUMNS = {"time", "rank", "x", "y", "theta", "p", "cp", "vorticity"}

FIELD_LABELS = {
    "rho": r"$\rho$",
    "u": r"$u$",
    "v": r"$v$",
    "p": r"$p$",
    "mach": "Mach",
    "vorticity": r"$\omega_z$",
}
FIELD_TITLES = {
    "rho": "Density",
    "u": "x-velocity",
    "v": "y-velocity",
    "p": "Pressure",
    "mach": "Mach number",
    "vorticity": "Vorticity",
}
FIELD_CMAPS = {
    "rho": "viridis",
    "u": "viridis",
    "v": "RdBu_r",
    "p": "viridis",
    "mach": "viridis",
    "vorticity": "RdBu_r",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot MPI Karman vortex-street solution snapshots from DGSEM rank CSV "
            "files."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing MPI CSV files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for PNG output (default: INPUT_DIR).",
    )
    parser.add_argument(
        "--step",
        default="latest",
        help="Snapshot step to plot, or 'latest' for the latest non-empty solution.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=["vorticity", "mach", "p"],
        choices=sorted(FIELD_LABELS),
        help="Flow fields to plot.",
    )
    parser.add_argument("--levels", type=int, default=96)
    parser.add_argument("--dpi", type=int, default=320)
    parser.add_argument(
        "--grid-contours",
        action="store_true",
        help=(
            "Interpolate the selected fields to a rectangular plotting grid before "
            "contouring. This removes clipping artifacts from cropped "
            "triangulations."
        ),
    )
    parser.add_argument(
        "--grid-nx",
        type=int,
        default=1200,
        help="Number of x samples for --grid-contours.",
    )
    parser.add_argument(
        "--grid-ny",
        type=int,
        default=220,
        help="Number of y samples for --grid-contours.",
    )
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument(
        "--continuous-contours",
        action="store_true",
        help=(
            "Average coincident DG nodes before contouring so isolines look "
            "continuous across element interfaces."
        ),
    )
    parser.add_argument(
        "--average-coordinate-digits",
        type=int,
        default=12,
        help="Decimal digits used to identify coincident nodes in continuous mode.",
    )
    parser.add_argument(
        "--robust-percentile",
        type=float,
        default=99.0,
        help="Percentile used to set robust color limits.",
    )
    parser.add_argument(
        "--skip-cp",
        action="store_true",
        help="Do not plot the cylinder pressure-coefficient curve.",
    )
    return parser.parse_args()


def read_metadata(input_dir: Path) -> pd.Series | None:
    candidates = sorted(input_dir.glob(f"{PREFIX}_metadata.csv"))
    if not candidates:
        candidates = sorted(input_dir.glob("*_metadata.csv"))
    if len(candidates) != 1:
        return None
    metadata = pd.read_csv(candidates[0])
    if metadata.empty:
        return None
    return metadata.iloc[0]


def discover_nonempty_solution_steps(input_dir: Path) -> dict[int, list[Path]]:
    pattern = re.compile(rf"{re.escape(PREFIX)}_solution_step(\d+)_rank(\d+)\.csv$")
    steps: dict[int, list[Path]] = {}
    for path in sorted(input_dir.glob(f"{PREFIX}_solution_step*_rank*.csv")):
        match = pattern.fullmatch(path.name)
        if match is None or path.stat().st_size == 0:
            continue
        steps.setdefault(int(match.group(1)), []).append(path)
    if not steps:
        raise FileNotFoundError(f"No non-empty solution rank CSV files in {input_dir}.")
    return steps


def select_step(input_dir: Path, requested: str) -> tuple[int, list[Path]]:
    steps = discover_nonempty_solution_steps(input_dir)
    if requested.lower() == "latest":
        step = max(steps)
    else:
        try:
            step = int(requested)
        except ValueError as exc:
            raise ValueError("--step must be an integer or 'latest'.") from exc
        if step not in steps:
            available = ", ".join(f"{item:06d}" for item in sorted(steps)[-12:])
            raise RuntimeError(
                f"No non-empty solution rank files found for step {step:06d}. "
                f"Latest available steps: {available}"
            )
    return step, sorted(steps[step])


def read_solution(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path, usecols=lambda name: name in SOLUTION_COLUMNS)
        missing = SOLUTION_COLUMNS.difference(frame.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"{path} is missing required columns: {names}")
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise RuntimeError("Selected MPI solution rank CSV files contain no rows.")
    return pd.concat(frames, ignore_index=True)


def read_cylinder(input_dir: Path, step: int) -> pd.DataFrame | None:
    paths = sorted(input_dir.glob(f"{PREFIX}_cylinder_step{step:06d}_rank*.csv"))
    if not paths:
        return None

    frames: list[pd.DataFrame] = []
    for path in paths:
        if path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path, usecols=lambda name: name in CYLINDER_COLUMNS)
        missing = CYLINDER_COLUMNS.difference(frame.columns)
        if missing:
            names = ", ".join(sorted(missing))
            raise RuntimeError(f"{path} is missing required columns: {names}")
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def metadata_float(metadata: pd.Series | None, name: str, default: float) -> float:
    if metadata is None or name not in metadata.index:
        return default
    value = metadata[name]
    if pd.isna(value):
        return default
    return float(value)


def metadata_int(metadata: pd.Series | None, name: str, default: int) -> int:
    if metadata is None or name not in metadata.index:
        return default
    value = metadata[name]
    if pd.isna(value):
        return default
    return int(value)


def build_element_triangulation(
    frame: pd.DataFrame, degree: int
) -> tuple[mtri.Triangulation, pd.DataFrame]:
    nodes_1d = degree + 1
    expected_nodes = nodes_1d * nodes_1d
    ordered_frame = frame.sort_values(["global_element", "node"]).reset_index(drop=True)

    triangles: list[tuple[int, int, int]] = []
    for element, group in ordered_frame.groupby("global_element", sort=False):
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

    triangulation = mtri.Triangulation(
        ordered_frame["x"].to_numpy(),
        ordered_frame["y"].to_numpy(),
        np.asarray(triangles),
    )
    return triangulation, ordered_frame


def build_continuous_triangulation(
    frame: pd.DataFrame, degree: int, coordinate_digits: int
) -> tuple[mtri.Triangulation, pd.DataFrame]:
    nodes_1d = degree + 1
    expected_nodes = nodes_1d * nodes_1d
    ordered_frame = frame.sort_values(["global_element", "node"]).reset_index(drop=True)
    keyed_frame = ordered_frame.assign(
        x_key=ordered_frame["x"].round(coordinate_digits),
        y_key=ordered_frame["y"].round(coordinate_digits),
    )
    keyed_frame["unique_node"] = keyed_frame.groupby(
        ["x_key", "y_key"], sort=True
    ).ngroup()

    aggregate_columns = {"x": "mean", "y": "mean"}
    for column in sorted(FIELD_LABELS):
        if column in keyed_frame.columns:
            aggregate_columns[column] = "mean"
    if "time" in keyed_frame.columns:
        aggregate_columns["time"] = "mean"

    unique_frame = (
        keyed_frame.groupby(["x_key", "y_key"], sort=True, as_index=False)
        .agg(aggregate_columns)
        .reset_index(drop=True)
    )

    triangles: list[tuple[int, int, int]] = []
    for element, group in keyed_frame.groupby("global_element", sort=False):
        ordered = group.sort_values("node")
        if len(ordered) != expected_nodes:
            raise RuntimeError(
                f"Element {element} has {len(ordered)} nodes; expected {expected_nodes}."
            )
        if not np.array_equal(ordered["node"].to_numpy(), np.arange(expected_nodes)):
            raise RuntimeError(f"Element {element} node numbering is incomplete.")

        ids = ordered["unique_node"].to_numpy(dtype=int)
        for j in range(degree):
            for i in range(degree):
                n00 = ids[j * nodes_1d + i]
                n10 = ids[j * nodes_1d + i + 1]
                n01 = ids[(j + 1) * nodes_1d + i]
                n11 = ids[(j + 1) * nodes_1d + i + 1]
                triangles.append((n00, n10, n11))
                triangles.append((n00, n11, n01))

    triangle_array = np.asarray(triangles, dtype=int)
    distinct = (
        (triangle_array[:, 0] != triangle_array[:, 1])
        & (triangle_array[:, 0] != triangle_array[:, 2])
        & (triangle_array[:, 1] != triangle_array[:, 2])
    )
    triangle_array = triangle_array[distinct]

    x = unique_frame["x"].to_numpy(dtype=float)
    y = unique_frame["y"].to_numpy(dtype=float)
    x0 = x[triangle_array[:, 0]]
    x1 = x[triangle_array[:, 1]]
    x2 = x[triangle_array[:, 2]]
    y0 = y[triangle_array[:, 0]]
    y1 = y[triangle_array[:, 1]]
    y2 = y[triangle_array[:, 2]]
    area2 = np.abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    triangle_array = triangle_array[area2 > 1.0e-28]
    if triangle_array.size == 0:
        raise RuntimeError("No non-degenerate triangles remain after node averaging.")

    triangulation = mtri.Triangulation(x, y, triangle_array)
    return triangulation, unique_frame


def infer_extent(
    frame: pd.DataFrame,
    xmin: float | None,
    xmax: float | None,
    ymin: float | None,
    ymax: float | None,
) -> tuple[float, float, float, float]:
    return (
        float(frame["x"].min()) if xmin is None else xmin,
        float(frame["x"].max()) if xmax is None else xmax,
        float(frame["y"].min()) if ymin is None else ymin,
        float(frame["y"].max()) if ymax is None else ymax,
    )


def crop_triangulation(
    triangulation: mtri.Triangulation, extent: tuple[float, float, float, float]
) -> mtri.Triangulation:
    xmin, xmax, ymin, ymax = extent
    triangles = triangulation.triangles
    x = triangulation.x
    y = triangulation.y
    cx = np.mean(x[triangles], axis=1)
    cy = np.mean(y[triangles], axis=1)
    keep = (cx >= xmin) & (cx <= xmax) & (cy >= ymin) & (cy <= ymax)
    if not np.any(keep):
        raise RuntimeError("No triangles remain inside the requested plot extent.")
    return mtri.Triangulation(x, y, triangles[keep])


def visible_values(
    frame: pd.DataFrame, field: str, extent: tuple[float, float, float, float]
) -> np.ndarray:
    xmin, xmax, ymin, ymax = extent
    mask = (
        (frame["x"] >= xmin)
        & (frame["x"] <= xmax)
        & (frame["y"] >= ymin)
        & (frame["y"] <= ymax)
    )
    values = frame.loc[mask, field].to_numpy(dtype=float)
    if values.size == 0:
        values = frame[field].to_numpy(dtype=float)
    return values[np.isfinite(values)]


def contour_levels(
    values: np.ndarray, field: str, count: int, robust_percentile: float
) -> np.ndarray:
    if values.size == 0:
        raise RuntimeError(f"No finite values available for {field}.")

    if field in {"v", "vorticity"}:
        limit = float(np.nanpercentile(np.abs(values), robust_percentile))
        if limit <= 0.0:
            limit = float(np.nanmax(np.abs(values)))
        if limit <= 0.0:
            limit = 1.0
        return np.linspace(-limit, limit, count)

    lower = float(np.nanpercentile(values, 100.0 - robust_percentile))
    upper = float(np.nanpercentile(values, robust_percentile))
    if upper <= lower:
        lower = float(np.nanmin(values))
        upper = float(np.nanmax(values))
    if upper <= lower:
        padding = max(1.0, abs(lower)) * 1.0e-12
        lower -= padding
        upper += padding
    return np.linspace(lower, upper, count)


def configure_axes(
    ax: plt.Axes, extent: tuple[float, float, float, float], cylinder_radius: float
) -> None:
    xmin, xmax, ymin, ymax = extent
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    if xmin <= 0.0 <= xmax and ymin <= 0.0 <= ymax:
        cylinder = plt.Circle(
            (0.0, 0.0),
            cylinder_radius,
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            zorder=20,
        )
        ax.add_patch(cylinder)
    ax.tick_params(axis="both", which="major", direction="in", length=5, width=0.9)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="minor", direction="in", length=2.5, width=0.55)


def figure_size(extent: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, xmax, ymin, ymax = extent
    aspect = max(0.25, (xmax - xmin) / max(1.0e-12, ymax - ymin))
    if aspect >= 2.0:
        width = min(12.8, max(8.0, 3.1 * aspect))
        height = min(5.2, max(3.2, width / aspect + 1.0))
    else:
        height = 6.2
        width = min(8.0, max(5.6, height * aspect))
    return width, height


def plot_field(
    triangulation: mtri.Triangulation,
    ordered_frame: pd.DataFrame,
    field: str,
    step: int,
    time_value: float,
    extent: tuple[float, float, float, float],
    cylinder_radius: float,
    levels: int,
    robust_percentile: float,
    output: Path,
    dpi: int,
    continuous: bool,
) -> Path:
    visible = visible_values(ordered_frame, field, extent)
    level_values = contour_levels(visible, field, levels, robust_percentile)
    values = ordered_frame[field].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=figure_size(extent), dpi=dpi, constrained_layout=True)
    filled = ax.tricontourf(
        triangulation,
        values,
        levels=level_values,
        cmap=FIELD_CMAPS[field],
        extend="both",
    )
    line_stride = max(1, levels // 12)
    ax.tricontour(
        triangulation,
        values,
        levels=level_values[::line_stride],
        colors="black",
        linewidths=0.22,
        alpha=0.28,
    )
    configure_axes(ax, extent, cylinder_radius)
    mode = "node-averaged, " if continuous else ""
    ax.set_title(
        f"{FIELD_TITLES[field]} contours, {mode}t={time_value:g}, step={step:06d}"
    )
    colorbar = fig.colorbar(filled, ax=ax, shrink=0.88, pad=0.02)
    colorbar.set_label(FIELD_LABELS[field])

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_field_grid(
    triangulation: mtri.Triangulation,
    ordered_frame: pd.DataFrame,
    field: str,
    step: int,
    time_value: float,
    extent: tuple[float, float, float, float],
    cylinder_radius: float,
    levels: int,
    robust_percentile: float,
    output: Path,
    dpi: int,
    continuous: bool,
    grid_nx: int,
    grid_ny: int,
) -> Path:
    xmin, xmax, ymin, ymax = extent
    visible = visible_values(ordered_frame, field, extent)
    level_values = contour_levels(visible, field, levels, robust_percentile)
    values = ordered_frame[field].to_numpy(dtype=float)

    x_grid = np.linspace(xmin, xmax, grid_nx)
    y_grid = np.linspace(ymin, ymax, grid_ny)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    interpolator = mtri.LinearTriInterpolator(triangulation, values)
    field_grid = np.ma.masked_invalid(interpolator(x_mesh, y_mesh))

    fig, ax = plt.subplots(figsize=figure_size(extent), dpi=dpi, constrained_layout=True)
    filled = ax.contourf(
        x_mesh,
        y_mesh,
        field_grid,
        levels=level_values,
        cmap=FIELD_CMAPS[field],
        extend="both",
    )
    line_stride = max(1, levels // 12)
    ax.contour(
        x_mesh,
        y_mesh,
        field_grid,
        levels=level_values[::line_stride],
        colors="black",
        linewidths=0.22,
        alpha=0.28,
    )
    configure_axes(ax, extent, cylinder_radius)
    mode_parts: list[str] = []
    if continuous:
        mode_parts.append("node-averaged")
    mode_parts.append("grid-interpolated")
    mode = ", ".join(mode_parts) + ", "
    ax.set_title(
        f"{FIELD_TITLES[field]} contours, {mode}t={time_value:g}, step={step:06d}"
    )
    colorbar = fig.colorbar(filled, ax=ax, shrink=0.88, pad=0.02)
    colorbar.set_label(FIELD_LABELS[field])

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def averaged_cp(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["theta"] = np.mod(data["theta"].to_numpy(dtype=float), 2.0 * np.pi)
    data["theta_key"] = np.round(data["theta"], 12)
    grouped = (
        data.groupby("theta_key", as_index=False)
        .agg(theta=("theta", "mean"), cp=("cp", "mean"), pressure=("p", "mean"))
        .sort_values("theta")
        .reset_index(drop=True)
    )
    if grouped.empty:
        raise RuntimeError("Cylinder pressure-coefficient data is empty.")
    first = grouped.iloc[[0]].copy()
    first.loc[:, "theta"] = first["theta"] + 2.0 * np.pi
    return pd.concat([grouped, first], ignore_index=True)


def plot_cp(cp: pd.DataFrame, step: int, time_value: float, output: Path, dpi: int) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=dpi, constrained_layout=True)
    theta_pi = cp["theta"].to_numpy(dtype=float) / np.pi
    ax.plot(theta_pi, cp["cp"].to_numpy(dtype=float), color="black", linewidth=1.25)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel(r"$\theta / \pi$")
    ax.set_ylabel(r"$C_p$")
    ax.set_title(f"Cylinder pressure coefficient, t={time_value:g}, step={step:06d}")
    ax.tick_params(axis="both", which="major", direction="in", length=5, width=0.9)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="minor", direction="in", length=2.5, width=0.55)
    ax.grid(True, color="0.86", linewidth=0.45)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.0,
            "axes.titlesize": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def main() -> None:
    args = parse_args()
    if args.levels < 3:
        raise ValueError("--levels must be at least 3.")
    if args.grid_nx < 2 or args.grid_ny < 2:
        raise ValueError("--grid-nx and --grid-ny must both be at least 2.")
    if not 50.0 < args.robust_percentile <= 100.0:
        raise ValueError("--robust-percentile must be in (50, 100].")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (args.output_dir or input_dir).expanduser().resolve()
    metadata = read_metadata(input_dir)
    degree = metadata_int(metadata, "degree", 3)
    cylinder_radius = 0.5 * metadata_float(metadata, "diameter", 1.0)

    step, solution_paths = select_step(input_dir, args.step)
    solution = read_solution(solution_paths)
    time_values = np.sort(solution["time"].unique())
    if len(time_values) != 1:
        raise RuntimeError("Selected rank files contain more than one output time.")
    time_value = float(time_values[0])

    use_averaged_nodes = args.continuous_contours or args.grid_contours
    if use_averaged_nodes:
        triangulation, ordered_frame = build_continuous_triangulation(
            solution, degree, args.average_coordinate_digits
        )
    else:
        triangulation, ordered_frame = build_element_triangulation(solution, degree)
    extent = infer_extent(ordered_frame, args.xmin, args.xmax, args.ymin, args.ymax)
    full_triangulation = triangulation
    cropped_triangulation = crop_triangulation(triangulation, extent)

    configure_style()
    written: list[Path] = []
    contour_suffix = "_continuous" if args.continuous_contours else ""
    for field in args.fields:
        output = (
            output_dir
            / f"{PREFIX}_{field}_contours{contour_suffix}_step{step:06d}.png"
        )
        if args.grid_contours:
            written.append(
                plot_field_grid(
                    full_triangulation,
                    ordered_frame,
                    field,
                    step,
                    time_value,
                    extent,
                    cylinder_radius,
                    args.levels,
                    args.robust_percentile,
                    output,
                    args.dpi,
                    use_averaged_nodes,
                    args.grid_nx,
                    args.grid_ny,
                )
            )
        else:
            written.append(
                plot_field(
                    cropped_triangulation,
                    ordered_frame,
                    field,
                    step,
                    time_value,
                    extent,
                    cylinder_radius,
                    args.levels,
                    args.robust_percentile,
                    output,
                    args.dpi,
                    use_averaged_nodes,
                )
            )

    cylinder = None if args.skip_cp else read_cylinder(input_dir, step)
    if cylinder is not None:
        cp = averaged_cp(cylinder)
        output = output_dir / f"{PREFIX}_cylinder_cp_step{step:06d}.png"
        written.append(plot_cp(cp, step, time_value, output, args.dpi))

    print(f"input dir      : {input_dir}")
    print(f"step           : {step:06d}")
    print(f"time           : {time_value:g}")
    print(f"rank files     : {len(solution_paths)}")
    print(f"solution rows  : {len(solution)}")
    contour_mode = "continuous node-averaged" if use_averaged_nodes else "elementwise"
    if args.grid_contours:
        contour_mode += ", grid-interpolated"
    print(f"contour mode   : {contour_mode}")
    print(f"elements       : {solution['global_element'].nunique()}")
    print(f"plot extent    : x=[{extent[0]:g}, {extent[1]:g}], y=[{extent[2]:g}, {extent[3]:g}]")
    print("outputs:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
