#!/usr/bin/env python3
"""Plot rank-sharded NACA0012 Euler AMR MPI output."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.collections import LineCollection


PREFIX = "naca0012_amr"
MANIFEST = f"{PREFIX}_solution_manifest.csv"
HISTORY = f"{PREFIX}_history.csv"
RESIDUAL_HISTORY = f"{PREFIX}_residual_history.csv"
GAMMA = 1.4
PRESSURE_INF = 1.0
NACA0012_TRAILING_EDGE_COEFFICIENT = -0.1036

FLOAT_COLUMNS = ("time", "x", "y", "rho", "u", "v", "p", "mach", "total_energy")
INT_COLUMNS = (
    "mesh_revision",
    "rank",
    "global_leaf_index",
    "owner_local_index",
    "root_id",
    "morton_path",
    "level",
    "node",
)
REQUIRED_SOLUTION_COLUMNS = set(FLOAT_COLUMNS).union(INT_COLUMNS)


class Snapshot:
    def __init__(
        self,
        *,
        arrays: dict[str, np.ndarray],
        degree: int,
        manifest: dict[str, float | int],
        rank_files: int,
    ) -> None:
        self.arrays = arrays
        self.degree = degree
        self.manifest = manifest
        self.rank_files = rank_files

    @property
    def nodes_per_leaf(self) -> int:
        return (self.degree + 1) ** 2


def parse_arguments() -> argparse.Namespace:
    default_input = (
        Path.home() / "Desktop/dgsem_runs/naca0012amr/batch_001"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument("--xmin", type=float, default=-0.2)
    parser.add_argument("--xmax", type=float, default=1.35)
    parser.add_argument("--ymin", type=float, default=-0.42)
    parser.add_argument("--ymax", type=float, default=0.42)
    parser.add_argument("--levels", type=int, default=54)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--case-label", default="NACA0012 AMR")
    parser.add_argument(
        "--output-tag",
        help="Filename tag such as r75. Defaults to the rNN token in --input-dir.",
    )
    parser.add_argument(
        "--mach-inf",
        type=float,
        default=0.85,
        help="Freestream Mach number used to normalize surface Cp.",
    )
    parser.add_argument("--wake-xmin", type=float, default=-1.0)
    parser.add_argument("--wake-xmax", type=float, default=30.0)
    parser.add_argument("--wake-ymin", type=float, default=-12.0)
    parser.add_argument("--wake-ymax", type=float, default=12.0)
    parser.add_argument(
        "--surface-tolerance",
        type=float,
        default=1.0e-4,
        help="Distance tolerance used to identify NACA0012 surface nodes.",
    )
    return parser.parse_args()


def infer_output_tag(input_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested.strip().strip("_")
    match = re.search(r"(?:^|[_-])(r\d+)(?:$|[_-])", input_dir.name)
    return match.group(1) if match else ""


def output_name(tag: str, quantity: str, extension: str) -> str:
    pieces = [PREFIX]
    if tag:
        pieces.append(tag)
    pieces.append(quantity)
    return "_".join(pieces) + extension


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def infer_degree(nodes_per_leaf: int) -> int:
    nodes_1d = math.isqrt(nodes_per_leaf)
    if nodes_1d * nodes_1d != nodes_per_leaf or nodes_1d < 2:
        raise RuntimeError(
            f"nodes_per_leaf={nodes_per_leaf} is not a valid tensor-product count."
        )
    return nodes_1d - 1


def load_snapshot(input_dir: Path) -> Snapshot:
    manifest_path = input_dir / MANIFEST
    manifest_rows = read_csv_rows(manifest_path)
    if not manifest_rows:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    first = manifest_rows[0]
    expected_ranks = int(first["num_ranks"])
    expected_leaves = int(first["num_global_leaves"])
    nodes_per_leaf = int(first["num_nodes_per_leaf"])
    degree = infer_degree(nodes_per_leaf)
    time = float(first["time"])
    mesh_revision = int(first["mesh_revision"])

    if len(manifest_rows) != expected_ranks:
        raise RuntimeError(
            f"Manifest lists {len(manifest_rows)} ranks; expected {expected_ranks}."
        )

    values: dict[str, list[float | int]] = {
        column: [] for column in (*FLOAT_COLUMNS, *INT_COLUMNS)
    }
    owned_leaf_total = 0
    nonempty_files = 0

    for entry in sorted(manifest_rows, key=lambda row: int(row["rank"])):
        rank = int(entry["rank"])
        owned_leaves = int(entry["owned_leaves"])
        owned_leaf_total += owned_leaves
        path = input_dir / entry["file"]
        if not path.exists():
            raise FileNotFoundError(path)

        rows_in_file = 0
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_SOLUTION_COLUMNS.difference(reader.fieldnames or ())
            if missing:
                names = ", ".join(sorted(missing))
                raise RuntimeError(f"{path} is missing columns: {names}")
            for row in reader:
                rows_in_file += 1
                for column in FLOAT_COLUMNS:
                    values[column].append(float(row[column]))
                for column in INT_COLUMNS:
                    values[column].append(int(row[column]))

        expected_rows = owned_leaves * nodes_per_leaf
        if rows_in_file != expected_rows:
            raise RuntimeError(
                f"{path.name} has {rows_in_file} rows; expected {expected_rows} "
                f"from owned_leaves={owned_leaves}."
            )
        if rows_in_file:
            nonempty_files += 1
        if rank != int(entry["rank"]):
            raise RuntimeError(f"Unexpected rank metadata in {path}.")

    if owned_leaf_total != expected_leaves:
        raise RuntimeError(
            f"Manifest owned_leaves sum is {owned_leaf_total}; expected "
            f"{expected_leaves}."
        )

    arrays: dict[str, np.ndarray] = {}
    for column in FLOAT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=float)
    for column in INT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=np.int64)

    expected_nodes = expected_leaves * nodes_per_leaf
    if len(arrays["x"]) != expected_nodes:
        raise RuntimeError(
            f"Merged solution has {len(arrays['x'])} nodes; expected {expected_nodes}."
        )

    order = np.lexsort((arrays["node"], arrays["global_leaf_index"]))
    for column, array in arrays.items():
        arrays[column] = array[order]

    keys = arrays["global_leaf_index"] * nodes_per_leaf + arrays["node"]
    if np.unique(keys).size != expected_nodes:
        raise RuntimeError("Duplicate or missing global_leaf_index/node keys.")
    if not np.allclose(arrays["time"], time, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("Rank shards disagree on solution time.")
    if not np.all(arrays["mesh_revision"] == mesh_revision):
        raise RuntimeError("Rank shards disagree on mesh_revision.")

    manifest = {
        "format_version": int(first["format_version"]),
        "time": time,
        "mesh_revision": mesh_revision,
        "num_ranks": expected_ranks,
        "num_global_leaves": expected_leaves,
        "num_nodes_per_leaf": nodes_per_leaf,
        "nonempty_rank_files": nonempty_files,
    }
    return Snapshot(
        arrays=arrays,
        degree=degree,
        manifest=manifest,
        rank_files=len(manifest_rows),
    )


def build_triangulation(snapshot: Snapshot) -> tuple[mtri.Triangulation, np.ndarray]:
    arrays = snapshot.arrays
    degree = snapshot.degree
    nodes_1d = degree + 1
    nodes_per_leaf = snapshot.nodes_per_leaf

    leaves, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    triangles: list[tuple[int, int, int]] = []
    triangle_levels: list[int] = []

    for leaf, start, count in zip(leaves, starts, counts):
        if count != nodes_per_leaf:
            raise RuntimeError(
                f"Leaf {leaf} has {count} nodes; expected {nodes_per_leaf}."
            )
        end = start + count
        expected_nodes = np.arange(nodes_per_leaf, dtype=np.int64)
        if not np.array_equal(arrays["node"][start:end], expected_nodes):
            raise RuntimeError(f"Leaf {leaf} has incomplete node numbering.")

        ids = np.arange(start, end, dtype=np.int64)
        level = int(arrays["level"][start])
        for j in range(degree):
            for i in range(degree):
                n00 = int(ids[j * nodes_1d + i])
                n10 = int(ids[j * nodes_1d + i + 1])
                n01 = int(ids[(j + 1) * nodes_1d + i])
                n11 = int(ids[(j + 1) * nodes_1d + i + 1])
                triangles.append((n00, n10, n11))
                triangles.append((n00, n11, n01))
                triangle_levels.extend((level, level))

    triangulation = mtri.Triangulation(
        arrays["x"], arrays["y"], np.asarray(triangles, dtype=np.int64)
    )
    return triangulation, np.asarray(triangle_levels, dtype=np.int64)


def crop_triangles(
    triangulation: mtri.Triangulation,
    bounds: tuple[float, float, float, float] | None,
) -> tuple[mtri.Triangulation, np.ndarray]:
    if bounds is None:
        keep = np.ones(len(triangulation.triangles), dtype=bool)
        return triangulation, keep

    xmin, xmax, ymin, ymax = bounds
    triangles = triangulation.triangles
    x = triangulation.x
    y = triangulation.y
    centroids_x = np.mean(x[triangles], axis=1)
    centroids_y = np.mean(y[triangles], axis=1)
    xpad = 0.03 * (xmax - xmin)
    ypad = 0.03 * (ymax - ymin)
    keep = (
        (centroids_x >= xmin - xpad)
        & (centroids_x <= xmax + xpad)
        & (centroids_y >= ymin - ypad)
        & (centroids_y <= ymax + ypad)
    )
    if not np.any(keep):
        raise RuntimeError(f"No triangles remain in bounds {bounds}.")
    return mtri.Triangulation(x, y, triangles[keep]), keep


def values_in_bounds(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    bounds: tuple[float, float, float, float] | None,
) -> np.ndarray:
    if bounds is None:
        return values
    xmin, xmax, ymin, ymax = bounds
    mask = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    if not np.any(mask):
        return values
    return values[mask]


def scalar_levels(values: np.ndarray, count: int, symmetric: bool = False) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("Cannot plot a field with no finite values.")
    vmin = float(np.nanpercentile(finite, 0.5))
    vmax = float(np.nanpercentile(finite, 99.5))
    if symmetric:
        extent = max(abs(vmin), abs(vmax))
        vmin = -extent
        vmax = extent
    if vmax <= vmin:
        padding = max(1.0, abs(vmin)) * 1.0e-12
        vmin -= padding
        vmax += padding
    return np.linspace(vmin, vmax, count)


def naca0012_thickness(x: np.ndarray | float) -> np.ndarray | float:
    # The Trixi-style NACA0012 mesh uses the closed trailing-edge coefficient.
    return 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 0.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        + NACA0012_TRAILING_EDGE_COEFFICIENT * x**4
    )


def airfoil_outline(points: int = 500) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, points)
    y = naca0012_thickness(x)
    outline_x = np.concatenate((x, x[::-1]))
    outline_y = np.concatenate((y, -y[::-1]))
    return outline_x, outline_y


def add_airfoil(ax: plt.Axes) -> None:
    x, y = airfoil_outline()
    ax.fill(x, y, facecolor="white", edgecolor="black", linewidth=0.9, zorder=20)


def leaf_edge_segments(
    snapshot: Snapshot, bounds: tuple[float, float, float, float] | None
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    nodes_per_leaf = snapshot.nodes_per_leaf
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    _, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )

    def keep_segment(x0: float, y0: float, x1: float, y1: float) -> bool:
        if bounds is None:
            return True
        xmin, xmax, ymin, ymax = bounds
        return (
            min(x0, x1) <= xmax
            and max(x0, x1) >= xmin
            and min(y0, y1) <= ymax
            and max(y0, y1) >= ymin
        )

    for start, count in zip(starts, counts):
        if count != nodes_per_leaf:
            continue
        ids = np.arange(start, start + count, dtype=np.int64)
        edge_lines = [
            ids[0:nodes_1d],
            ids[nodes_1d - 1 : nodes_per_leaf : nodes_1d],
            ids[nodes_per_leaf - nodes_1d : nodes_per_leaf],
            ids[0:nodes_per_leaf:nodes_1d],
        ]
        for line in edge_lines:
            for a, b in zip(line[:-1], line[1:]):
                x0 = float(arrays["x"][a])
                y0 = float(arrays["y"][a])
                x1 = float(arrays["x"][b])
                y1 = float(arrays["y"][b])
                if keep_segment(x0, y0, x1, y1):
                    segments.append(((x0, y0), (x1, y1)))
    return segments


def finish_axes(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float] | None,
    title: str,
) -> None:
    add_airfoil(ax)
    ax.set_aspect("equal", adjustable="box")
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)


def plot_scalar_field(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    field: str,
    label: str,
    case_label: str,
    output: Path,
    bounds: tuple[float, float, float, float] | None,
    levels: int,
    cmap: str,
    symmetric: bool,
    dpi: int,
) -> None:
    values = snapshot.arrays[field]
    cropped, _ = crop_triangles(triangulation, bounds)
    source = values_in_bounds(
        snapshot.arrays["x"], snapshot.arrays["y"], values, bounds
    )
    contour_values = scalar_levels(source, levels, symmetric=symmetric)

    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    filled = ax.tricontourf(
        cropped, values, levels=contour_values, cmap=cmap, extend="both"
    )
    sparse_levels = contour_values[:: max(1, levels // 9)]
    ax.tricontour(
        cropped,
        values,
        levels=sparse_levels,
        colors="black",
        linewidths=0.22,
        alpha=0.35,
    )
    if field == "mach" and float(np.min(source)) < 1.0 < float(np.max(source)):
        ax.tricontour(
            cropped,
            values,
            levels=[1.0],
            colors="white",
            linewidths=1.0,
        )
    cbar = fig.colorbar(filled, ax=ax, pad=0.018)
    cbar.set_label(label)
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(ax, bounds, f"{case_label} {label}, t={time:g}, rev={revision}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_level_field(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    triangle_levels: np.ndarray,
    output: Path,
    bounds: tuple[float, float, float, float],
    case_label: str,
    dpi: int,
) -> None:
    cropped, keep = crop_triangles(triangulation, bounds)
    face_levels = triangle_levels[keep]
    min_level = int(np.min(triangle_levels))
    max_level = int(np.max(triangle_levels))
    boundaries = np.arange(min_level - 0.5, max_level + 1.5, 1.0)
    cmap = plt.get_cmap("viridis", max_level - min_level + 1)
    norm = mcolors.BoundaryNorm(boundaries, cmap.N)

    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    colored = ax.tripcolor(
        cropped,
        facecolors=face_levels,
        shading="flat",
        cmap=cmap,
        norm=norm,
        alpha=0.92,
    )
    segments = leaf_edge_segments(snapshot, bounds)
    ax.add_collection(
        LineCollection(segments, colors="black", linewidths=0.16, alpha=0.55)
    )
    cbar = fig.colorbar(colored, ax=ax, pad=0.018, ticks=range(min_level, max_level + 1))
    cbar.set_label("AMR level")
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(ax, bounds, f"{case_label} levels, t={time:g}, rev={revision}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_mesh_near_field(
    *,
    snapshot: Snapshot,
    output: Path,
    bounds: tuple[float, float, float, float],
    case_label: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    segments = leaf_edge_segments(snapshot, bounds)
    ax.add_collection(
        LineCollection(segments, colors="black", linewidths=0.18, alpha=0.75)
    )
    finish_axes(ax, bounds, f"{case_label} leaf boundaries")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def detect_surface_nodes(
    snapshot: Snapshot, tolerance: float
) -> dict[str, list[tuple[float, float, float, float, int]]]:
    arrays = snapshot.arrays
    x = arrays["x"]
    y = arrays["y"]
    in_chord = (x >= 0.0) & (x <= 1.0) & (np.abs(y) <= 0.2)
    distances_upper = np.abs(y - naca0012_thickness(x))
    distances_lower = np.abs(y + naca0012_thickness(x))
    near_upper = in_chord & (distances_upper <= tolerance)
    near_lower = in_chord & (distances_lower <= tolerance)

    grouped: dict[str, dict[tuple[float, float], list[tuple[float, float, int]]]] = {
        "upper": defaultdict(list),
        "lower": defaultdict(list),
    }
    for side, mask in (("upper", near_upper), ("lower", near_lower)):
        for index in np.flatnonzero(mask):
            key = (round(float(x[index]), 12), round(float(y[index]), 12))
            grouped[side][key].append(
                (
                    float(arrays["p"][index]),
                    float(arrays["mach"][index]),
                    int(arrays["level"][index]),
                )
            )

    surface: dict[str, list[tuple[float, float, float, float, int]]] = {
        "upper": [],
        "lower": [],
    }
    for side, buckets in grouped.items():
        for (x_value, y_value), samples in buckets.items():
            pressure = float(np.mean([sample[0] for sample in samples]))
            mach = float(np.mean([sample[1] for sample in samples]))
            level = int(round(np.mean([sample[2] for sample in samples])))
            surface[side].append((x_value, y_value, pressure, mach, level))
        surface[side].sort(key=lambda item: item[0])

    return surface


def plot_surface_cp(
    *,
    snapshot: Snapshot,
    output: Path,
    tolerance: float,
    case_label: str,
    mach_inf: float,
    dpi: int,
) -> dict[str, int]:
    surface = detect_surface_nodes(snapshot, tolerance)
    if not surface["upper"] or not surface["lower"]:
        raise RuntimeError(
            "Could not detect both upper and lower NACA0012 surface nodes. "
            "Try increasing --surface-tolerance."
        )

    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
    dynamic_pressure_inf = 0.5 * GAMMA * PRESSURE_INF * mach_inf**2
    counts: dict[str, int] = {}
    for side, marker, color in (
        ("upper", "o", "tab:blue"),
        ("lower", "s", "tab:red"),
    ):
        data = np.asarray(surface[side], dtype=float)
        x = data[:, 0]
        cp = (data[:, 2] - PRESSURE_INF) / dynamic_pressure_inf
        counts[side] = len(x)
        ax.plot(
            x,
            cp,
            marker=marker,
            markersize=2.4,
            linewidth=0.9,
            color=color,
            label=f"{side} ({len(x)} nodes)",
        )

    ax.axhline(0.0, color="0.35", linewidth=0.6, linestyle="--")
    ax.set_xlim(-0.02, 1.02)
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("$C_p$")
    ax.set_title(f"{case_label} surface pressure coefficient")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return counts


def numeric_table(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv_rows(path)
    if not rows:
        raise RuntimeError(f"CSV is empty: {path}")
    columns = rows[0].keys()
    data: dict[str, list[float]] = {column: [] for column in columns}
    for row in rows:
        for column in columns:
            data[column].append(float(row[column]))
    return {column: np.asarray(values, dtype=float) for column, values in data.items()}


def plot_history(input_dir: Path, output: Path, case_label: str, dpi: int) -> None:
    data = numeric_table(input_dir / HISTORY)
    has_forces = "drag_coefficient" in data and "lift_coefficient" in data
    rows = 3 if has_forces else 2
    fig, axes = plt.subplots(
        rows,
        1,
        figsize=(8.0, 7.7 if has_forces else 6.1),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(data["time"], data["leaves"], color="tab:blue", linewidth=1.0)
    axes[0].set_ylabel("leaves")
    axes[0].grid(True, linewidth=0.35, alpha=0.35)

    axes[1].plot(data["time"], data["max_mach"], color="tab:orange", linewidth=1.0)
    axes[1].set_ylabel("max Mach")
    axes[1].grid(True, linewidth=0.35, alpha=0.35)
    if has_forces:
        axes[2].plot(
            data["time"],
            data["drag_coefficient"],
            color="tab:red",
            linewidth=1.0,
            label="$C_d$",
        )
        axes[2].plot(
            data["time"],
            data["lift_coefficient"],
            color="tab:green",
            linewidth=1.0,
            label="$C_l$",
        )
        axes[2].set_ylabel("force coefficient")
        axes[2].grid(True, linewidth=0.35, alpha=0.35)
        axes[2].legend(frameon=False, ncol=2)
    axes[-1].set_xlabel("time")

    axes[0].set_title(f"{case_label} history")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_residual_history(
    input_dir: Path, output: Path, case_label: str, dpi: int
) -> None:
    data = numeric_table(input_dir / RESIDUAL_HISTORY)
    fig, ax = plt.subplots(figsize=(8.0, 4.9), constrained_layout=True)
    for column, label in (
        ("residual_rho_relative", "rho"),
        ("residual_rhou_relative", "rho u"),
        ("residual_rhov_relative", "rho v"),
        ("residual_energy_relative", "energy"),
        ("residual_max_relative", "max"),
    ):
        values = np.maximum(data[column], 1.0e-300)
        linewidth = 1.4 if column == "residual_max_relative" else 0.9
        ax.semilogy(data["time"], values, linewidth=linewidth, label=label)
    if "tolerance" in data:
        tolerance = float(data["tolerance"][-1])
        ax.axhline(tolerance, color="0.25", linewidth=0.7, linestyle="--", label="tol")
    ax.set_xlabel("time")
    ax.set_ylabel("relative RHS L2")
    ax.set_title(f"{case_label} residual history")
    ax.grid(True, which="both", linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False, ncol=3)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    *,
    snapshot: Snapshot,
    output: Path,
    generated: list[Path],
    surface_counts: dict[str, int],
    case_label: str,
    mach_inf: float,
    output_tag: str,
) -> None:
    arrays = snapshot.arrays
    summary = {
        "case_label": case_label,
        "mach_inf": mach_inf,
        "output_tag": output_tag,
        "solution_available": True,
        **snapshot.manifest,
        "degree": snapshot.degree,
        "num_solution_nodes": int(len(arrays["x"])),
        "num_triangles": int(
            snapshot.manifest["num_global_leaves"] * 2 * snapshot.degree**2
        ),
        "surface_cp_nodes": surface_counts,
        "ranges": {
            "x": [float(np.min(arrays["x"])), float(np.max(arrays["x"]))],
            "y": [float(np.min(arrays["y"])), float(np.max(arrays["y"]))],
            "rho": [float(np.min(arrays["rho"])), float(np.max(arrays["rho"]))],
            "p": [float(np.min(arrays["p"])), float(np.max(arrays["p"]))],
            "mach": [float(np.min(arrays["mach"])), float(np.max(arrays["mach"]))],
            "level": [int(np.min(arrays["level"])), int(np.max(arrays["level"]))],
        },
        "generated": [str(path) for path in generated],
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def write_history_only_summary(
    *,
    input_dir: Path,
    output: Path,
    generated: list[Path],
    case_label: str,
    mach_inf: float,
    output_tag: str,
) -> None:
    summary: dict[str, object] = {
        "case_label": case_label,
        "mach_inf": mach_inf,
        "output_tag": output_tag,
        "solution_available": False,
        "missing_solution_manifest": str(input_dir / MANIFEST),
        "generated": [str(path) for path in generated],
    }

    history_path = input_dir / HISTORY
    if history_path.exists():
        history = numeric_table(history_path)
        final_history: dict[str, float] = {
            "rows": float(len(next(iter(history.values())))),
            "time": float(history["time"][-1]),
            "leaves": float(history["leaves"][-1]),
            "max_mach": float(history["max_mach"][-1]),
        }
        for column in ("drag_coefficient", "lift_coefficient"):
            if column in history:
                final_history[column] = float(history[column][-1])
        summary["history_final"] = final_history

    residual_path = input_dir / RESIDUAL_HISTORY
    if residual_path.exists():
        residual = numeric_table(residual_path)
        summary["residual_final"] = {
            "rows": float(len(next(iter(residual.values())))),
            "time": float(residual["time"][-1]),
            "residual_max_relative": float(residual["residual_max_relative"][-1]),
            "termination_requested": float(residual["termination_requested"][-1]),
        }

    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_arguments()
    if not math.isfinite(args.mach_inf) or args.mach_inf <= 0.0:
        raise ValueError("--mach-inf must be a positive finite number")
    if not (
        args.wake_xmin < args.wake_xmax
        and args.wake_ymin < args.wake_ymax
    ):
        raise ValueError("wake plotting bounds must be strictly increasing")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = infer_output_tag(input_dir, args.output_tag)

    bounds = (args.xmin, args.xmax, args.ymin, args.ymax)
    generated: list[Path] = []
    surface_counts: dict[str, int] = {}
    solution_available = (input_dir / MANIFEST).exists()

    if solution_available:
        snapshot = load_snapshot(input_dir)
        triangulation, triangle_levels = build_triangulation(snapshot)

        for field, label, cmap, quantity in (
            ("mach", "Mach", "turbo", "mach_near_field"),
            ("p", "pressure", "viridis", "pressure_near_field"),
            ("rho", "density", "magma", "density_near_field"),
            ("v", "vertical velocity v", "coolwarm", "vertical_velocity_near_field"),
        ):
            output = output_dir / output_name(tag, quantity, ".png")
            plot_scalar_field(
                snapshot=snapshot,
                triangulation=triangulation,
                field=field,
                label=label,
                case_label=args.case_label,
                output=output,
                bounds=bounds,
                levels=args.levels,
                cmap=cmap,
                symmetric=(field == "v"),
                dpi=args.dpi,
            )
            generated.append(output)

        output = output_dir / output_name(tag, "mach_full_domain", ".png")
        plot_scalar_field(
            snapshot=snapshot,
            triangulation=triangulation,
            field="mach",
            label="Mach",
            case_label=args.case_label,
            output=output,
            bounds=None,
            levels=args.levels,
            cmap="turbo",
            symmetric=False,
            dpi=args.dpi,
        )
        generated.append(output)

        wake_bounds = (
            args.wake_xmin,
            args.wake_xmax,
            args.wake_ymin,
            args.wake_ymax,
        )
        output = output_dir / output_name(tag, "mach_wake", ".png")
        plot_scalar_field(
            snapshot=snapshot,
            triangulation=triangulation,
            field="mach",
            label="Mach",
            case_label=args.case_label,
            output=output,
            bounds=wake_bounds,
            levels=args.levels,
            cmap="turbo",
            symmetric=False,
            dpi=args.dpi,
        )
        generated.append(output)

        output = output_dir / output_name(tag, "level_near_field", ".png")
        plot_level_field(
            snapshot=snapshot,
            triangulation=triangulation,
            triangle_levels=triangle_levels,
            output=output,
            bounds=bounds,
            case_label=args.case_label,
            dpi=args.dpi,
        )
        generated.append(output)

        output = output_dir / output_name(tag, "mesh_near_field", ".png")
        plot_mesh_near_field(
            snapshot=snapshot,
            output=output,
            bounds=bounds,
            case_label=args.case_label,
            dpi=args.dpi,
        )
        generated.append(output)

        output = output_dir / output_name(tag, "surface_cp", ".png")
        surface_counts = plot_surface_cp(
            snapshot=snapshot,
            output=output,
            tolerance=args.surface_tolerance,
            case_label=args.case_label,
            mach_inf=args.mach_inf,
            dpi=args.dpi,
        )
        generated.append(output)
    else:
        snapshot = None
        print(f"No {MANIFEST} found in {input_dir}; plotting history files only.")

    if (input_dir / HISTORY).exists():
        output = output_dir / output_name(tag, "history", ".png")
        plot_history(input_dir, output, args.case_label, args.dpi)
        generated.append(output)

    if (input_dir / RESIDUAL_HISTORY).exists():
        output = output_dir / output_name(tag, "residual_history", ".png")
        plot_residual_history(input_dir, output, args.case_label, args.dpi)
        generated.append(output)

    if not generated:
        raise FileNotFoundError(f"No plottable NACA0012 AMR CSV files found in {input_dir}")

    summary_path = output_dir / output_name(tag, "summary", ".json")
    if snapshot is None:
        write_history_only_summary(
            input_dir=input_dir,
            output=summary_path,
            generated=generated,
            case_label=args.case_label,
            mach_inf=args.mach_inf,
            output_tag=tag,
        )
    else:
        write_summary(
            snapshot=snapshot,
            output=summary_path,
            generated=generated,
            surface_counts=surface_counts,
            case_label=args.case_label,
            mach_inf=args.mach_inf,
            output_tag=tag,
        )
    generated.append(summary_path)

    if snapshot is not None:
        print(
            "Loaded "
            f"{snapshot.manifest['num_ranks']} ranks, "
            f"{snapshot.manifest['num_global_leaves']} leaves, "
            f"{len(snapshot.arrays['x'])} nodes at t={snapshot.manifest['time']:g}."
        )
    print(f"Wrote {len(generated)} files to {output_dir}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
