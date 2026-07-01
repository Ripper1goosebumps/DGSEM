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
    "dgsem2d_navier_stokes_viscous_shock_tube_mpi_solution_rank*.csv"
)
REQUIRED_COLUMNS = {"time", "rank", "global_element", "x", "y", "rho"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot black-and-white density contours from the MPI 2D viscous "
            "shock-tube rank CSV files."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing all MPI rank solution CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path (default: INPUT_DIR/density_contours_bw.png).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=40,
        help="Number of equally spaced density contour levels.",
    )
    parser.add_argument("--xmin", type=float, default=0.5)
    parser.add_argument("--xmax", type=float, default=1.0)
    parser.add_argument("--ymin", type=float, default=0.0)
    parser.add_argument("--ymax", type=float, default=0.45)
    parser.add_argument(
        "--full-domain",
        action="store_true",
        help="Plot the complete [0, 1] x [0, 1] domain.",
    )
    return parser.parse_args()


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

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise RuntimeError("The MPI solution CSV files contain no rows.")
    return combined, paths


def reconstruct_density(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # DG traces occur twice at element interfaces. Averaging coincident nodal
    # values gives a single structured visualization grid without changing the
    # element-interior solution.
    grouped = (
        frame.assign(
            x_key=frame["x"].round(13),
            y_key=frame["y"].round(13),
        )
        .groupby(["x_key", "y_key"], as_index=False)
        .agg(x=("x", "mean"), y=("y", "mean"), rho=("rho", "mean"))
    )

    x_keys = np.sort(grouped["x_key"].unique())
    y_keys = np.sort(grouped["y_key"].unique())
    density_table = grouped.pivot(index="y_key", columns="x_key", values="rho")
    density_table = density_table.reindex(index=y_keys, columns=x_keys)
    if density_table.isna().any().any():
        raise RuntimeError("Missing nodal values while reconstructing density grid.")

    x_grid, y_grid = np.meshgrid(x_keys, y_keys)
    return x_grid, y_grid, density_table.to_numpy()


def infer_case_description(frame: pd.DataFrame, file_count: int) -> str:
    time_values = frame["time"].unique()
    if len(time_values) != 1:
        raise RuntimeError("Rank files do not contain one consistent output time.")

    element_count = int(frame["global_element"].nunique())
    elements_per_side = int(round(np.sqrt(element_count)))
    mesh_text = (
        f"{elements_per_side}x{elements_per_side}"
        if elements_per_side * elements_per_side == element_count
        else f"{element_count} elements"
    )
    return f"t={time_values[0]:g}, {mesh_text}, {file_count} MPI ranks"


def main() -> None:
    args = parse_args()
    if args.levels < 2:
        raise ValueError("--levels must be at least 2.")

    frame, paths = load_rank_files(args.input_dir)
    x_grid, y_grid, density = reconstruct_density(frame)
    description = infer_case_description(frame, len(paths))

    output = args.output or (args.input_dir / "density_contours_bw.png")
    xmin, xmax = (0.0, 1.0) if args.full_domain else (args.xmin, args.xmax)
    ymin, ymax = (0.0, 1.0) if args.full_domain else (args.ymin, args.ymax)

    rho_min = float(np.nanmin(density))
    rho_max = float(np.nanmax(density))
    contour_levels = np.linspace(rho_min, rho_max, args.levels)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.15,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
        }
    )

    width = 7.0 if args.full_domain else 7.6
    height = 6.6 if args.full_domain else 6.2
    fig, ax = plt.subplots(figsize=(width, height), dpi=320)
    ax.contour(
        x_grid,
        y_grid,
        density,
        levels=contour_levels,
        colors="black",
        linewidths=0.48,
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$", fontsize=15, fontweight="bold")
    ax.set_ylabel(r"$y$", fontsize=15, fontweight="bold")
    ax.set_title(f"Density contours ({description})", fontsize=12, pad=10)
    ax.tick_params(axis="both", which="major", labelsize=11, width=1.0, length=6)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="minor", width=0.7, length=3)
    ax.grid(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.6)
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"rank files : {len(paths)}")
    print(f"CSV rows   : {len(frame)}")
    print(f"plot grid  : {density.shape[1]} x {density.shape[0]}")
    print(f"rho range  : [{rho_min:.15g}, {rho_max:.15g}]")
    print(f"output     : {output}")


if __name__ == "__main__":
    main()
