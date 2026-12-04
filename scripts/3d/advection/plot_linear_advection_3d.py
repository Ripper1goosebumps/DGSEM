#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_slice(csv_path: Path, requested_z: float):
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    if data.size == 0:
        raise ValueError(f"No solution rows found in {csv_path}")
    data = np.atleast_1d(data)
    unique_z = np.unique(np.round(data["z"], decimals=13))
    slice_z = unique_z[np.argmin(np.abs(unique_z - requested_z))]
    tolerance = 1.0e-12 * max(1.0, abs(slice_z))
    selected = data[np.abs(data["z"] - slice_z) <= tolerance]

    x_values = np.unique(np.round(selected["x"], decimals=13))
    y_values = np.unique(np.round(selected["y"], decimals=13))
    fields = ("u_initial", "u_numerical", "u_exact", "error")
    grids = {
        field: np.full((len(y_values), len(x_values)), np.nan) for field in fields
    }
    counts = np.zeros((len(y_values), len(x_values)), dtype=int)

    for row in selected:
        x_index = int(np.argmin(np.abs(x_values - row["x"])))
        y_index = int(np.argmin(np.abs(y_values - row["y"])))
        if counts[y_index, x_index] == 0:
            for field in fields:
                grids[field][y_index, x_index] = 0.0
        for field in fields:
            grids[field][y_index, x_index] += row[field]
        counts[y_index, x_index] += 1

    if np.any(counts == 0):
        raise ValueError("Selected DG nodes do not form a Cartesian slice")
    for field in fields:
        grids[field] /= counts
    return data, float(slice_z), x_values, y_values, grids


def plot_solution(csv_path: Path, output_path: Path, requested_z: float) -> None:
    data, slice_z, x_values, y_values, grids = load_slice(csv_path, requested_z)
    figure, axes = plt.subplots(
        2, 2, figsize=(11.2, 8.7), dpi=180, constrained_layout=True
    )
    figure.patch.set_facecolor("#f7f9fc")
    for axis in axes.flat:
        axis.set_facecolor("#f7f9fc")

    solution_min = min(grids["u_initial"].min(), grids["u_exact"].min())
    solution_max = max(grids["u_initial"].max(), grids["u_exact"].max())
    error_limit = max(np.max(np.abs(grids["error"])), np.finfo(float).eps)
    panels = (
        ("u_initial", "Initial condition", "viridis", solution_min, solution_max),
        ("u_numerical", "DGSEM numerical solution", "viridis", solution_min, solution_max),
        ("u_exact", "Exact translated solution", "viridis", solution_min, solution_max),
        (
            "error",
            "Pointwise error",
            "RdBu_r",
            -error_limit,
            error_limit,
        ),
    )

    for axis, (field, title, color_map, value_min, value_max) in zip(
        axes.flat, panels
    ):
        contour = axis.contourf(
            x_values,
            y_values,
            grids[field],
            levels=np.linspace(value_min, value_max, 41),
            cmap=color_map,
            extend="both",
        )
        figure.colorbar(contour, ax=axis, shrink=0.86, pad=0.025)
        axis.set_title(title, fontsize=12, fontweight="semibold", color="#1f2a44")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal")
        axis.tick_params(colors="#59677d", labelsize=8)

    time = float(data["time"][0])
    figure.suptitle(
        f"3D Periodic Linear Advection · z = {slice_z:g} · t = {time:g}",
        fontsize=16,
        fontweight="bold",
        color="#172033",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot an x-y slice of the DGSEM 3D linear-advection result."
    )
    parser.add_argument("solution_csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z", type=float, default=0.0)
    args = parser.parse_args()
    plot_solution(args.solution_csv, args.output, args.z)


if __name__ == "__main__":
    main()
