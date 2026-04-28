from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_double_mach_plot_helpers():
    helper_path = Path(__file__).with_name("plot_2d_euler_double_mach_reflection_csv.py")
    spec = importlib.util.spec_from_file_location("double_mach_plot_helpers", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load helper script: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a black-and-white density contour figure for the 2D Euler double-Mach-reflection result."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection_hg_N4_80x20/"
            "dgsem2d_euler_double_mach_reflection_solution.csv"
        ),
        help="CSV file produced by main_2d_euler_double_mach_reflection.cpp.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection_hg_N4_80x20/"
            "dgsem2d_euler_double_mach_reflection_metadata.csv"
        ),
        help="Metadata CSV produced by main_2d_euler_double_mach_reflection.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection_hg_N4_80x20/"
            "dgsem2d_euler_double_mach_reflection_density_contours_bw.png"
        ),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--samples-per-element",
        type=int,
        default=8,
        help="Interpolated samples per element edge used for visualization.",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=38,
        help="Number of density contour levels.",
    )
    parser.add_argument("--xmin", type=float, default=0.0)
    parser.add_argument("--xmax", type=float, default=4.0)
    parser.add_argument("--ymin", type=float, default=0.0)
    parser.add_argument("--ymax", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    helpers = load_double_mach_plot_helpers()

    frame = pd.read_csv(args.input)
    if frame.empty:
        raise RuntimeError("2D Euler double-Mach-reflection solution CSV is empty.")

    metadata = helpers.load_metadata(args.metadata)
    if metadata is None:
        num_elements_x = int(np.sqrt(frame["element"].nunique()))
        num_elements_y = frame["element"].nunique() // num_elements_x
    else:
        num_elements_x = int(metadata["num_elements_x"])
        num_elements_y = int(metadata["num_elements_y"])

    x_grid, y_grid, density = helpers.reconstruct_interpolated_density(
        frame, num_elements_x, num_elements_y, args.samples_per_element
    )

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

    rho_min = float(np.nanmin(density))
    rho_max = float(np.nanmax(density))
    levels = np.linspace(rho_min, rho_max, args.levels)

    fig, ax = plt.subplots(figsize=(11.0, 3.0), dpi=320)
    ax.contour(x_grid, y_grid, density, levels=levels, colors="black", linewidths=0.42)
    ax.axvline(1.0 / 6.0, color="black", linestyle="--", linewidth=0.65, alpha=0.75)

    ax.set_xlim(args.xmin, args.xmax)
    ax.set_ylim(args.ymin, args.ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$", fontsize=12, fontweight="bold")
    ax.set_ylabel(r"$y$", fontsize=12, fontweight="bold")
    ax.tick_params(axis="both", labelsize=9, width=0.8, length=4)
    ax.minorticks_on()
    ax.tick_params(which="minor", direction="in", top=True, right=True, width=0.6, length=2)

    title = "Double Mach reflection: density contours"
    if metadata is not None:
        title += (
            f"  (N={int(metadata['degree'])}, "
            f"{int(metadata['num_elements_x'])}x{int(metadata['num_elements_y'])}, "
            f"t={float(metadata['end_time']):.2f})"
        )
    ax.set_title(title, fontsize=12)

    fig.tight_layout(pad=0.45)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
