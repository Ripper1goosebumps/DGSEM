#!/usr/bin/env python3
"""Plot final fields, AMR levels, Cp/Cf, and history for laminar NACA0012."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

cache_dir = Path("/tmp") / "dgsem_naca0012_matplotlib_cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.collections import LineCollection


PREFIX = "naca0012_laminar_re5000_amr"
TRAILING_EDGE_ROOT = 1.0089304113651427


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "docs/results/2d/navier_stokes/"
            "naca0012_laminar_re5000_amr_mpi"
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--xmin", type=float, default=-0.2)
    parser.add_argument("--xmax", type=float, default=1.5)
    parser.add_argument("--ymin", type=float, default=-0.5)
    parser.add_argument("--ymax", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_solution(
    input_dir: Path,
) -> tuple[dict[str, np.ndarray], int, float, int]:
    manifest = read_rows(input_dir / f"{PREFIX}_solution_manifest.csv")
    if not manifest:
        raise RuntimeError("empty solution manifest")
    nodes_per_leaf = int(manifest[0]["num_nodes_per_leaf"])
    nodes_1d = math.isqrt(nodes_per_leaf)
    if nodes_1d * nodes_1d != nodes_per_leaf:
        raise RuntimeError("invalid tensor-product node count")
    columns = (
        "global_leaf_index",
        "node",
        "level",
        "x",
        "y",
        "rho",
        "u",
        "v",
        "p",
        "mach",
    )
    values: dict[str, list[float]] = {column: [] for column in columns}
    for entry in sorted(manifest, key=lambda row: int(row["rank"])):
        for row in read_rows(input_dir / entry["file"]):
            for column in columns:
                values[column].append(float(row[column]))
    arrays = {
        column: np.asarray(data, dtype=float)
        for column, data in values.items()
    }
    order = np.lexsort((arrays["node"], arrays["global_leaf_index"]))
    arrays = {column: data[order] for column, data in arrays.items()}
    return (
        arrays,
        nodes_1d - 1,
        float(manifest[0]["time"]),
        int(manifest[0]["mesh_revision"]),
    )


def triangulate(
    arrays: dict[str, np.ndarray], degree: int
) -> tuple[mtri.Triangulation, np.ndarray]:
    nodes_1d = degree + 1
    nodes_per_leaf = nodes_1d**2
    _, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    triangles: list[tuple[int, int, int]] = []
    levels: list[int] = []
    for start, count in zip(starts, counts):
        if count != nodes_per_leaf:
            raise RuntimeError("incomplete leaf in rank-sharded output")
        for j in range(degree):
            for i in range(degree):
                n00 = int(start + j * nodes_1d + i)
                n10 = n00 + 1
                n01 = n00 + nodes_1d
                n11 = n01 + 1
                triangles.extend(((n00, n10, n11), (n00, n11, n01)))
                levels.extend((int(arrays["level"][start]),) * 2)
    return (
        mtri.Triangulation(
            arrays["x"], arrays["y"], np.asarray(triangles, dtype=np.int64)
        ),
        np.asarray(levels, dtype=int),
    )


def cropped_triangulation(
    triangulation: mtri.Triangulation,
    bounds: tuple[float, float, float, float],
) -> tuple[mtri.Triangulation, np.ndarray]:
    xmin, xmax, ymin, ymax = bounds
    triangles = triangulation.triangles
    centers_x = np.mean(triangulation.x[triangles], axis=1)
    centers_y = np.mean(triangulation.y[triangles], axis=1)
    keep = (
        (centers_x >= xmin)
        & (centers_x <= xmax)
        & (centers_y >= ymin)
        & (centers_y <= ymax)
    )
    return (
        mtri.Triangulation(
            triangulation.x, triangulation.y, triangles[keep]
        ),
        keep,
    )


def naca0012_thickness(x: np.ndarray) -> np.ndarray:
    raw_x = TRAILING_EDGE_ROOT * np.clip(x, 0.0, 1.0)
    return 0.6 / TRAILING_EDGE_ROOT * (
        0.2969 * np.sqrt(raw_x)
        - 0.1260 * raw_x
        - 0.3516 * raw_x**2
        + 0.2843 * raw_x**3
        - 0.1015 * raw_x**4
    )


def add_airfoil(ax: plt.Axes) -> None:
    x = np.linspace(0.0, 1.0, 800)
    y = naca0012_thickness(x)
    ax.fill(
        np.concatenate((x, x[::-1])),
        np.concatenate((y, -y[::-1])),
        facecolor="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=20,
    )


def finish_field_axes(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
) -> None:
    add_airfoil(ax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.set_title(title)


def plot_field(
    arrays: dict[str, np.ndarray],
    triangulation: mtri.Triangulation,
    bounds: tuple[float, float, float, float],
    field: str,
    label: str,
    time: float,
    revision: int,
    output: Path,
    dpi: int,
) -> None:
    cropped, _ = cropped_triangulation(triangulation, bounds)
    mask = (
        (arrays["x"] >= bounds[0])
        & (arrays["x"] <= bounds[1])
        & (arrays["y"] >= bounds[2])
        & (arrays["y"] <= bounds[3])
    )
    values = arrays[field]
    visible = values[mask]
    lower, upper = np.nanpercentile(visible, (0.5, 99.5))
    if upper <= lower:
        upper = lower + 1.0e-12
    levels = np.linspace(lower, upper, 50)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    contour = ax.tricontourf(
        cropped, values, levels=levels, cmap="turbo", extend="both"
    )
    ax.tricontour(
        cropped,
        values,
        levels=levels[::6],
        colors="black",
        linewidths=0.2,
        alpha=0.3,
    )
    colorbar = fig.colorbar(contour, ax=ax, pad=0.02)
    colorbar.set_label(label)
    finish_field_axes(
        ax, bounds, f"NACA0012 M=0.5 Re=5000 {label}, t={time:g}, rev={revision}"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def leaf_segments(
    arrays: dict[str, np.ndarray],
    degree: int,
    bounds: tuple[float, float, float, float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    nodes_1d = degree + 1
    nodes_per_leaf = nodes_1d**2
    _, starts = np.unique(arrays["global_leaf_index"], return_index=True)
    segments = []
    for start in starts:
        ids = np.arange(start, start + nodes_per_leaf, dtype=int)
        edges = (
            ids[:nodes_1d],
            ids[nodes_1d - 1 :: nodes_1d],
            ids[-nodes_1d:],
            ids[::nodes_1d],
        )
        for edge in edges:
            for first, second in zip(edge[:-1], edge[1:]):
                x0, y0 = arrays["x"][first], arrays["y"][first]
                x1, y1 = arrays["x"][second], arrays["y"][second]
                if (
                    min(x0, x1) <= bounds[1]
                    and max(x0, x1) >= bounds[0]
                    and min(y0, y1) <= bounds[3]
                    and max(y0, y1) >= bounds[2]
                ):
                    segments.append(((x0, y0), (x1, y1)))
    return segments


def plot_levels(
    arrays: dict[str, np.ndarray],
    degree: int,
    triangulation: mtri.Triangulation,
    triangle_levels: np.ndarray,
    bounds: tuple[float, float, float, float],
    time: float,
    revision: int,
    output: Path,
    dpi: int,
) -> None:
    cropped, keep = cropped_triangulation(triangulation, bounds)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    colored = ax.tripcolor(
        cropped,
        facecolors=triangle_levels[keep],
        shading="flat",
        cmap="viridis",
    )
    ax.add_collection(
        LineCollection(
            leaf_segments(arrays, degree, bounds),
            colors="black",
            linewidths=0.15,
            alpha=0.55,
        )
    )
    fig.colorbar(colored, ax=ax, pad=0.02, label="AMR level")
    finish_field_axes(
        ax, bounds, f"NACA0012 M=0.5 Re=5000 AMR levels, t={time:g}, rev={revision}"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def averaged_surface(
    rows: list[dict[str, str]], side: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for row in rows:
        x = float(row["x"])
        y = float(row["y"])
        if side == "upper" and y < -1.0e-10:
            continue
        if side == "lower" and y > 1.0e-10:
            continue
        key = (round(x, 11), round(y, 11))
        groups.setdefault(key, []).append(
            (float(row["cp"]), float(row["cf_tangent"]))
        )
    data = []
    for (x, _), values in groups.items():
        data.append(
            (
                x,
                float(np.mean([value[0] for value in values])),
                float(np.mean([value[1] for value in values])),
            )
        )
    data.sort()
    return tuple(np.asarray(column) for column in zip(*data))


def plot_surface(input_dir: Path, output: Path, dpi: int) -> None:
    rows = read_rows(input_dir / f"{PREFIX}_surface.csv")
    xu, cpu, cfu = averaged_surface(rows, "upper")
    xl, cpl, cfl = averaged_surface(rows, "lower")
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 7.2), constrained_layout=True)
    axes[0].plot(xu, cpu, "o-", markersize=2.5, label="upper")
    axes[0].plot(xl, cpl, "s-", markersize=2.5, label="lower")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("$C_p$")
    axes[0].legend()
    axes[1].plot(xu, cfu, "o-", markersize=2.5, label="upper")
    axes[1].plot(xl, cfl, "s-", markersize=2.5, label="lower")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[1].set_xlabel("x/c")
    axes[1].set_ylabel("$C_f$")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xlim(0.0, 1.0)
    fig.suptitle("NACA0012 M=0.5 Re=5000 surface coefficients")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_history(input_dir: Path, output: Path, dpi: int) -> None:
    data = np.genfromtxt(
        input_dir / f"{PREFIX}_history.csv",
        delimiter=",",
        names=True,
    )
    data = np.atleast_1d(data)
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.8), constrained_layout=True)
    axes[0].plot(data["time"], data["cd"], label="$C_D$")
    axes[0].plot(data["time"], data["cl"], label="$C_L$")
    axes[0].set_ylabel("force coefficient")
    axes[0].legend()
    axes[1].plot(data["time"], data["leaves"], label="leaves")
    axes[1].plot(data["time"], data["mortars"], label="mortars")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("mesh count")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("NACA0012 M=0.5 Re=5000 convergence history")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_arguments()
    output_dir = args.output_dir or args.input_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays, degree, time, revision = load_solution(args.input_dir)
    triangulation, triangle_levels = triangulate(arrays, degree)
    bounds = (args.xmin, args.xmax, args.ymin, args.ymax)
    for field, label in (
        ("mach", "Mach"),
        ("p", "pressure"),
        ("rho", "density"),
    ):
        plot_field(
            arrays,
            triangulation,
            bounds,
            field,
            label,
            time,
            revision,
            output_dir / f"{PREFIX}_{field}.png",
            args.dpi,
        )
    plot_levels(
        arrays,
        degree,
        triangulation,
        triangle_levels,
        bounds,
        time,
        revision,
        output_dir / f"{PREFIX}_levels.png",
        args.dpi,
    )
    plot_surface(
        args.input_dir,
        output_dir / f"{PREFIX}_cp_cf.png",
        args.dpi,
    )
    plot_history(
        args.input_dir,
        output_dir / f"{PREFIX}_history.png",
        args.dpi,
    )
    print(f"Wrote plots to {output_dir}")


if __name__ == "__main__":
    main()
