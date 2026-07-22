from __future__ import annotations

import argparse
import importlib.util
import os
from io import BytesIO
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
from PIL import Image


PREFIX = "dgsem2d_navier_stokes_vortex_street_mpi"
DEFAULT_INPUT_DIR = (
    Path.home() / "Desktop/dgsem_runs/vortex_street_mpi/vortex_street_mpi_003"
)


def load_plot_module():
    script_path = Path(__file__).with_name(
        "plot_2d_navier_stokes_vortex_street_mpi.py"
    )
    spec = importlib.util.spec_from_file_location("vortex_street_plot", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import plotting helpers from {script_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a GIF animation of MPI Karman vortex-street vorticity."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=200)
    parser.add_argument(
        "--end-step",
        default="latest",
        help="Final snapshot step, or 'latest'.",
    )
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--xmin", type=float, default=-1.5)
    parser.add_argument("--xmax", type=float, default=60.0)
    parser.add_argument("--ymin", type=float, default=-4.5)
    parser.add_argument("--ymax", type=float, default=4.5)
    parser.add_argument("--grid-nx", type=int, default=900)
    parser.add_argument("--grid-ny", type=int, default=150)
    parser.add_argument("--levels", type=int, default=80)
    parser.add_argument("--robust-percentile", type=float, default=99.0)
    parser.add_argument("--sample-count", type=int, default=9)
    parser.add_argument("--dpi", type=int, default=130)
    parser.add_argument("--fig-width", type=float, default=9.8)
    parser.add_argument("--fig-height", type=float, default=2.75)
    parser.add_argument("--coordinate-digits", type=int, default=12)
    return parser.parse_args()


def selected_steps(
    available_steps: dict[int, list[Path]],
    start_step: int,
    end_step: str,
    stride: int,
) -> list[int]:
    if stride < 1:
        raise ValueError("--stride must be at least 1.")
    if end_step.lower() == "latest":
        final_step = max(available_steps)
    else:
        final_step = int(end_step)
    steps = [
        step
        for step in sorted(available_steps)
        if start_step <= step <= final_step and (step - start_step) % stride == 0
    ]
    if not steps:
        raise RuntimeError("No snapshots selected for the requested step range.")
    return steps


def evenly_spaced_subset(values: list[int], count: int) -> list[int]:
    if count <= 0 or len(values) <= count:
        return values
    indices = np.linspace(0, len(values) - 1, count, dtype=int)
    return [values[index] for index in np.unique(indices)]


def load_vorticity_grid(
    plotter,
    paths: list[Path],
    degree: int,
    coordinate_digits: int,
    extent: tuple[float, float, float, float],
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
) -> tuple[float, np.ma.MaskedArray]:
    solution = plotter.read_solution(paths)
    time_values = np.sort(solution["time"].unique())
    if len(time_values) != 1:
        raise RuntimeError("Rank files contain more than one output time.")

    triangulation, frame = plotter.build_continuous_triangulation(
        solution, degree, coordinate_digits
    )
    triangulation = plotter.crop_triangulation(triangulation, extent)
    interpolator = mtri.LinearTriInterpolator(
        triangulation, frame["vorticity"].to_numpy(dtype=float)
    )
    grid = np.ma.masked_invalid(interpolator(x_mesh, y_mesh))
    return float(time_values[0]), grid


def infer_levels(
    plotter,
    available_steps: dict[int, list[Path]],
    steps: list[int],
    degree: int,
    coordinate_digits: int,
    extent: tuple[float, float, float, float],
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    levels: int,
    robust_percentile: float,
    sample_count: int,
) -> np.ndarray:
    samples: list[np.ndarray] = []
    for step in evenly_spaced_subset(steps, sample_count):
        _, grid = load_vorticity_grid(
            plotter,
            available_steps[step],
            degree,
            coordinate_digits,
            extent,
            x_mesh,
            y_mesh,
        )
        values = grid.compressed()
        if values.size:
            samples.append(values)
    if not samples:
        raise RuntimeError("No vorticity samples were available for color scaling.")
    sample_values = np.concatenate(samples)
    limit = float(np.nanpercentile(np.abs(sample_values), robust_percentile))
    if limit <= 0.0:
        limit = float(np.nanmax(np.abs(sample_values)))
    if limit <= 0.0:
        limit = 1.0
    return np.linspace(-limit, limit, levels)


def render_frame(
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    vorticity_grid: np.ma.MaskedArray,
    levels: np.ndarray,
    extent: tuple[float, float, float, float],
    time_value: float,
    fig_width: float,
    fig_height: float,
    dpi: int,
) -> Image.Image:
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    filled = ax.contourf(
        x_mesh,
        y_mesh,
        vorticity_grid,
        levels=levels,
        cmap="RdBu_r",
        extend="both",
    )
    ax.contour(
        x_mesh,
        y_mesh,
        vorticity_grid,
        levels=levels[:: max(1, len(levels) // 10)],
        colors="black",
        linewidths=0.16,
        alpha=0.22,
    )
    cylinder = plt.Circle(
        (0.0, 0.0),
        0.5,
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=20,
    )
    ax.add_patch(cylinder)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$", fontsize=9)
    ax.set_ylabel(r"$y$", fontsize=9)
    ax.set_title(f"Vorticity shedding, t={time_value:g}", fontsize=9)
    ax.tick_params(axis="both", which="major", direction="in", length=4, width=0.8)
    colorbar = fig.colorbar(filled, ax=ax, shrink=0.88, pad=0.015)
    colorbar.set_label(r"$\omega_z$", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.35)

    buffer = BytesIO()
    fig.savefig(buffer, format="png", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    return image.quantize(colors=256, method=Image.Quantize.MEDIANCUT)


def main() -> None:
    args = parse_args()
    if args.fps <= 0.0:
        raise ValueError("--fps must be positive.")
    if args.levels < 3:
        raise ValueError("--levels must be at least 3.")
    if args.grid_nx < 2 or args.grid_ny < 2:
        raise ValueError("--grid-nx and --grid-ny must both be at least 2.")
    if not 50.0 < args.robust_percentile <= 100.0:
        raise ValueError("--robust-percentile must be in (50, 100].")

    input_dir = args.input_dir.expanduser().resolve()
    plotter = load_plot_module()
    metadata = plotter.read_metadata(input_dir)
    degree = plotter.metadata_int(metadata, "degree", 3)
    available_steps = plotter.discover_nonempty_solution_steps(input_dir)
    steps = selected_steps(available_steps, args.start_step, args.end_step, args.stride)
    extent = (args.xmin, args.xmax, args.ymin, args.ymax)

    x_grid = np.linspace(args.xmin, args.xmax, args.grid_nx)
    y_grid = np.linspace(args.ymin, args.ymax, args.grid_ny)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)

    level_values = infer_levels(
        plotter,
        available_steps,
        steps,
        degree,
        args.coordinate_digits,
        extent,
        x_mesh,
        y_mesh,
        args.levels,
        args.robust_percentile,
        args.sample_count,
    )

    frames: list[Image.Image] = []
    for index, step in enumerate(steps, start=1):
        time_value, grid = load_vorticity_grid(
            plotter,
            available_steps[step],
            degree,
            args.coordinate_digits,
            extent,
            x_mesh,
            y_mesh,
        )
        frames.append(
            render_frame(
                x_mesh,
                y_mesh,
                grid,
                level_values,
                extent,
                time_value,
                args.fig_width,
                args.fig_height,
                args.dpi,
            )
        )
        print(f"rendered frame {index}/{len(steps)}: step={step:06d}, t={time_value:g}")

    if not frames:
        raise RuntimeError("No animation frames were rendered.")

    output = args.output
    if output is None:
        output = (
            input_dir
            / f"{PREFIX}_vorticity_shedding_t{steps[0]:06d}_t{steps[-1]:06d}.gif"
        )
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / args.fps)))
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    print(f"frames      : {len(frames)}")
    print(f"step range  : {steps[0]:06d} to {steps[-1]:06d}, stride={args.stride}")
    print(f"fps         : {args.fps:g}")
    print(f"output      : {output}")


if __name__ == "__main__":
    main()
