#!/usr/bin/env python3
"""Plot rank-sharded 2D Navier-Stokes shear-layer AMR MPI output."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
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
from matplotlib.ticker import ScalarFormatter


PREFIX = "dgsem2d_navier_stokes_shear_layer_amr_mpi"
MANIFEST = f"{PREFIX}_solution_manifest.csv"
ANALYSIS = "shear_layer_analysis.csv"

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
    ) -> None:
        self.arrays = arrays
        self.degree = degree
        self.manifest = manifest

    @property
    def nodes_per_leaf(self) -> int:
        return (self.degree + 1) ** 2


def parse_arguments() -> argparse.Namespace:
    default_input = Path.home() / "Desktop/dgsem_runs/shear_layer_amr_mpi/batch_001"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument("--case-label", default="2D shear layer AMR MPI")
    parser.add_argument(
        "--output-tag",
        help="Filename tag. Defaults to batchNNN inferred from --input-dir.",
    )
    parser.add_argument("--levels", type=int, default=64)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    return parser.parse_args()


def infer_output_tag(input_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested.strip().strip("_")
    match = re.search(r"batch[_-]?(\d+)", input_dir.name, flags=re.IGNORECASE)
    if match:
        return f"batch{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9]+", "_", input_dir.name).strip("_")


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
                if int(row["rank"]) != rank:
                    raise RuntimeError(f"{path.name} contains a mismatched rank row.")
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

    arrays["speed"] = np.hypot(arrays["u"], arrays["v"])
    manifest = {
        "format_version": int(first["format_version"]),
        "time": time,
        "mesh_revision": mesh_revision,
        "num_ranks": expected_ranks,
        "num_global_leaves": expected_leaves,
        "num_nodes_per_leaf": nodes_per_leaf,
        "nonempty_rank_files": nonempty_files,
    }
    snapshot = Snapshot(arrays=arrays, degree=degree, manifest=manifest)
    compute_vorticity(snapshot)
    return snapshot


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    weights = np.ones_like(nodes, dtype=float)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
    return weights


def derivative_matrix(nodes: np.ndarray) -> np.ndarray:
    weights = barycentric_weights(nodes)
    count = len(nodes)
    matrix = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            matrix[i, j] = weights[j] / (weights[i] * (nodes[i] - nodes[j]))
        matrix[i, i] = -float(np.sum(matrix[i, :]))
    return matrix


def reference_nodes_from_first_leaf(snapshot: Snapshot) -> np.ndarray:
    nodes_1d = snapshot.degree + 1
    x = snapshot.arrays["x"][: snapshot.nodes_per_leaf].reshape(nodes_1d, nodes_1d)
    x_line = x[0, :]
    center = 0.5 * (float(x_line[0]) + float(x_line[-1]))
    half_width = 0.5 * (float(x_line[-1]) - float(x_line[0]))
    if half_width <= 0.0:
        raise RuntimeError("Cannot infer reference nodes from the first leaf.")
    return (x_line - center) / half_width


def compute_vorticity(snapshot: Snapshot) -> None:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    nodes_per_leaf = snapshot.nodes_per_leaf
    reference_nodes = reference_nodes_from_first_leaf(snapshot)
    derivative = derivative_matrix(reference_nodes)
    vorticity = np.empty_like(arrays["u"], dtype=float)

    leaves, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    for leaf, start, count in zip(leaves, starts, counts):
        if count != nodes_per_leaf:
            raise RuntimeError(
                f"Leaf {leaf} has {count} nodes; expected {nodes_per_leaf}."
            )
        end = start + count
        if not np.array_equal(arrays["node"][start:end], np.arange(nodes_per_leaf)):
            raise RuntimeError(f"Leaf {leaf} has incomplete node numbering.")

        x = arrays["x"][start:end].reshape(nodes_1d, nodes_1d)
        y = arrays["y"][start:end].reshape(nodes_1d, nodes_1d)
        u = arrays["u"][start:end].reshape(nodes_1d, nodes_1d)
        v = arrays["v"][start:end].reshape(nodes_1d, nodes_1d)
        width_x = float(np.max(x) - np.min(x))
        width_y = float(np.max(y) - np.min(y))
        if width_x <= 0.0 or width_y <= 0.0:
            raise RuntimeError(f"Leaf {leaf} has non-positive physical size.")

        dv_dx = (v @ derivative.T) * (2.0 / width_x)
        du_dy = (derivative @ u) * (2.0 / width_y)
        vorticity[start:end] = (dv_dx - du_dy).reshape(nodes_per_leaf)

    arrays["vorticity"] = vorticity
    arrays["abs_vorticity"] = np.abs(vorticity)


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
        ids = np.arange(start, start + count, dtype=np.int64)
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
    bounds: tuple[float, float, float, float],
) -> tuple[mtri.Triangulation, np.ndarray]:
    xmin, xmax, ymin, ymax = bounds
    triangles = triangulation.triangles
    x = triangulation.x
    y = triangulation.y
    centroids_x = np.mean(x[triangles], axis=1)
    centroids_y = np.mean(y[triangles], axis=1)
    xpad = 0.02 * (xmax - xmin)
    ypad = 0.02 * (ymax - ymin)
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
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    mask = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    if not np.any(mask):
        return values
    return values[mask]


def scalar_levels(
    values: np.ndarray,
    count: int,
    *,
    symmetric: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("Cannot plot a field with no finite values.")
    if nonnegative:
        vmin = 0.0
        vmax = float(np.nanpercentile(finite, 99.5))
    else:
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


def figure_size(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, xmax, ymin, ymax = bounds
    aspect = (xmax - xmin) / max(ymax - ymin, 1.0e-12)
    width = 7.6
    height = width / max(aspect, 1.0e-12)
    return width, float(np.clip(height, 4.8, 7.6))


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, pad=0.018)
    formatter = ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_powerlimits((-4, 5))
    colorbar.formatter = formatter
    colorbar.update_ticks()
    colorbar.set_label(label)


def leaf_edge_segments(
    snapshot: Snapshot, bounds: tuple[float, float, float, float]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    nodes_per_leaf = snapshot.nodes_per_leaf
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    _, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    xmin, xmax, ymin, ymax = bounds

    def keep_segment(x0: float, y0: float, x1: float, y1: float) -> bool:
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
        corners = (
            ids[0],
            ids[nodes_1d - 1],
            ids[nodes_per_leaf - 1],
            ids[nodes_per_leaf - nodes_1d],
        )
        for a, b in zip(corners, (*corners[1:], corners[0])):
            x0 = float(arrays["x"][a])
            y0 = float(arrays["y"][a])
            x1 = float(arrays["x"][b])
            y1 = float(arrays["y"][b])
            if keep_segment(x0, y0, x1, y1):
                segments.append(((x0, y0), (x1, y1)))
    return segments


def finish_axes(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
) -> None:
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)


def plot_scalar_field(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    field: str,
    label: str,
    output: Path,
    bounds: tuple[float, float, float, float],
    case_label: str,
    levels: int,
    cmap: str,
    symmetric: bool,
    nonnegative: bool,
    dpi: int,
) -> None:
    values = snapshot.arrays[field]
    cropped, _ = crop_triangles(triangulation, bounds)
    source = values_in_bounds(snapshot.arrays["x"], snapshot.arrays["y"], values, bounds)
    contour_values = scalar_levels(
        source, levels, symmetric=symmetric, nonnegative=nonnegative
    )

    fig, ax = plt.subplots(figsize=figure_size(bounds), constrained_layout=True)
    filled = ax.tricontourf(
        cropped, values, levels=contour_values, cmap=cmap, extend="both"
    )
    sparse_levels = contour_values[:: max(1, levels // 10)]
    ax.tricontour(
        cropped,
        values,
        levels=sparse_levels,
        colors="black",
        linewidths=0.16,
        alpha=0.26,
    )
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.07,
            alpha=0.14,
        )
    )
    add_colorbar(fig, ax, filled, label)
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

    fig, ax = plt.subplots(figsize=figure_size(bounds), constrained_layout=True)
    colored = ax.tripcolor(
        cropped,
        facecolors=face_levels,
        shading="flat",
        cmap=cmap,
        norm=norm,
        alpha=0.90,
    )
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.11,
            alpha=0.42,
        )
    )
    colorbar = fig.colorbar(
        colored, ax=ax, pad=0.018, ticks=range(min_level, max_level + 1)
    )
    colorbar.set_label("AMR level")
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(ax, bounds, f"{case_label} AMR level, t={time:g}, rev={revision}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_mesh(
    *,
    snapshot: Snapshot,
    output: Path,
    bounds: tuple[float, float, float, float],
    case_label: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=figure_size(bounds), constrained_layout=True)
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.12,
            alpha=0.62,
        )
    )
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(ax, bounds, f"{case_label} leaf mesh, t={time:g}, rev={revision}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_refinement_check(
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
    level_cmap = plt.get_cmap("viridis", max_level - min_level + 1)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)

    abs_omega = snapshot.arrays["abs_vorticity"]
    abs_source = values_in_bounds(
        snapshot.arrays["x"], snapshot.arrays["y"], abs_omega, bounds
    )
    abs_levels = scalar_levels(abs_source, 24, nonnegative=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.3), constrained_layout=True)
    level_plot = axes[0].tripcolor(
        cropped,
        facecolors=face_levels,
        shading="flat",
        cmap=level_cmap,
        norm=level_norm,
        alpha=0.90,
    )
    axes[0].tricontour(
        cropped,
        abs_omega,
        levels=abs_levels[::3],
        colors="black",
        linewidths=0.25,
        alpha=0.45,
    )
    axes[0].add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.10,
            alpha=0.35,
        )
    )
    level_bar = fig.colorbar(
        level_plot,
        ax=axes[0],
        pad=0.018,
        ticks=range(min_level, max_level + 1),
    )
    level_bar.set_label("AMR level")

    omega_plot = axes[1].tricontourf(
        cropped,
        abs_omega,
        levels=abs_levels,
        cmap="magma",
        extend="max",
    )
    axes[1].add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.08,
            alpha=0.20,
        )
    )
    add_colorbar(fig, axes[1], omega_plot, r"$|\omega_z|$")

    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(
        axes[0],
        bounds,
        f"AMR level + |vorticity| contours, t={time:g}, rev={revision}",
    )
    finish_axes(axes[1], bounds, r"$|\omega_z|$ with leaf mesh")
    fig.suptitle(case_label)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def numeric_table(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv_rows(path)
    if not rows:
        raise RuntimeError(f"CSV is empty: {path}")
    columns = list(rows[0].keys())
    data: dict[str, list[float]] = {column: [] for column in columns}
    for row in rows:
        for column in columns:
            data[column].append(float(row[column]))
    return {column: np.asarray(values, dtype=float) for column, values in data.items()}


def plot_kinetic_enstrophy_history(
    data: dict[str, np.ndarray], output: Path, case_label: str, dpi: int
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.2), sharex=True, constrained_layout=True)
    time = data["time"]
    axes[0].plot(time, data["kinetic_energy"], color="tab:blue", linewidth=1.2)
    axes[0].set_ylabel("kinetic energy")
    axes[0].grid(True, linewidth=0.35, alpha=0.35)
    axes[1].plot(time, data["enstrophy"], color="tab:red", linewidth=1.2)
    axes[1].set_ylabel("enstrophy")
    axes[1].set_xlabel("time")
    axes[1].grid(True, linewidth=0.35, alpha=0.35)
    axes[0].set_title(f"{case_label} kinetic energy and enstrophy")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_amr_size_history(
    data: dict[str, np.ndarray], output: Path, case_label: str, dpi: int
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    time = data["time"]
    ax.step(time, data["leaves"], where="post", color="tab:blue", linewidth=1.2, label="leaves")
    if "mortars" in data:
        ax.step(
            time,
            data["mortars"],
            where="post",
            color="tab:orange",
            linewidth=1.0,
            label="mortars",
        )
    if "mesh_changed" in data:
        changed = data["mesh_changed"] > 0.5
        if np.any(changed):
            ax.scatter(
                time[changed],
                data["leaves"][changed],
                s=10,
                color="tab:red",
                alpha=0.55,
                label="mesh changed",
                zorder=4,
            )
    ax.set_xlabel("time")
    ax.set_ylabel("count")
    ax.set_title(f"{case_label} AMR mesh size history")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_max_vorticity_history(
    data: dict[str, np.ndarray], output: Path, case_label: str, dpi: int
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    ax.plot(
        data["time"],
        data["max_abs_vorticity"],
        color="tab:purple",
        linewidth=1.2,
    )
    ax.set_xlabel("time")
    ax.set_ylabel(r"max $|\omega_z|$")
    ax.set_title(f"{case_label} maximum vorticity history")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_conservation_history(
    data: dict[str, np.ndarray], output: Path, case_label: str, dpi: int
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True, constrained_layout=True)
    time = data["time"]
    for column, label in (("mass", "mass"), ("total_energy", "total energy")):
        reference = data[column][0]
        drift = data[column] - reference
        axes[0].plot(time, drift, linewidth=1.1, label=label)
    axes[0].set_ylabel("drift from t=0")
    axes[0].grid(True, linewidth=0.35, alpha=0.35)
    axes[0].legend(frameon=False)

    axes[1].plot(time, data["min_density"], linewidth=1.0, label="min rho")
    axes[1].plot(time, data["max_density"], linewidth=1.0, label="max rho")
    axes[1].plot(time, data["min_pressure"], linewidth=1.0, label="min p")
    axes[1].plot(time, data["max_pressure"], linewidth=1.0, label="max p")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("bounds")
    axes[1].grid(True, linewidth=0.35, alpha=0.35)
    axes[1].legend(frameon=False, ncol=2)
    axes[0].set_title(f"{case_label} conservation and physical bounds")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def leaf_statistics(snapshot: Snapshot) -> dict[str, object]:
    arrays = snapshot.arrays
    nodes_per_leaf = snapshot.nodes_per_leaf
    levels: list[int] = []
    leaf_max_omega: list[float] = []
    max_level_boxes: list[tuple[float, float, float, float]] = []
    high_omega_boxes: list[tuple[float, float, float, float]] = []
    leaves, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    for start, count in zip(starts, counts):
        if count != nodes_per_leaf:
            continue
        end = start + count
        levels.append(int(arrays["level"][start]))
        leaf_max_omega.append(float(np.max(arrays["abs_vorticity"][start:end])))
    level_array = np.asarray(levels, dtype=np.int64)
    omega_array = np.asarray(leaf_max_omega, dtype=float)
    max_level = int(np.max(level_array))
    threshold = float(np.nanpercentile(omega_array, 90.0))

    for start, count, level, omega in zip(starts, counts, level_array, omega_array):
        if count != nodes_per_leaf:
            continue
        end = start + count
        box = (
            float(np.min(arrays["x"][start:end])),
            float(np.max(arrays["x"][start:end])),
            float(np.min(arrays["y"][start:end])),
            float(np.max(arrays["y"][start:end])),
        )
        if level == max_level:
            max_level_boxes.append(box)
        if omega >= threshold:
            high_omega_boxes.append(box)

    def union_box(boxes: list[tuple[float, float, float, float]]) -> list[float] | None:
        if not boxes:
            return None
        return [
            min(box[0] for box in boxes),
            max(box[1] for box in boxes),
            min(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ]

    level_counts = {
        str(level): int(np.count_nonzero(level_array == level))
        for level in range(int(np.min(level_array)), max_level + 1)
    }
    high_omega = omega_array >= threshold
    near_max = level_array >= max_level - 1
    overlap = float(np.count_nonzero(high_omega & near_max) / max(np.count_nonzero(high_omega), 1))
    return {
        "level_counts_by_leaf": level_counts,
        "max_level": max_level,
        "leaf_max_abs_vorticity_p90": threshold,
        "high_vorticity_leaf_count": int(np.count_nonzero(high_omega)),
        "high_vorticity_near_max_level_overlap_fraction": overlap,
        "max_level_bbox": union_box(max_level_boxes),
        "high_vorticity_bbox": union_box(high_omega_boxes),
    }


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
    plt.style.use("seaborn-v0_8-white")


def resolve_bounds(
    args: argparse.Namespace, snapshot: Snapshot
) -> tuple[float, float, float, float]:
    arrays = snapshot.arrays
    xmin = float(np.min(arrays["x"])) if args.xmin is None else args.xmin
    xmax = float(np.max(arrays["x"])) if args.xmax is None else args.xmax
    ymin = float(np.min(arrays["y"])) if args.ymin is None else args.ymin
    ymax = float(np.max(arrays["y"])) if args.ymax is None else args.ymax
    if not (xmin < xmax and ymin < ymax):
        raise ValueError("Plotting bounds must be strictly increasing.")
    return xmin, xmax, ymin, ymax


def write_summary(
    *,
    snapshot: Snapshot,
    analysis: dict[str, np.ndarray] | None,
    output: Path,
    generated: list[Path],
    case_label: str,
    output_tag: str,
    refinement: dict[str, object],
) -> None:
    arrays = snapshot.arrays
    summary: dict[str, object] = {
        "case_label": case_label,
        "output_tag": output_tag,
        **snapshot.manifest,
        "degree": snapshot.degree,
        "num_solution_nodes": int(len(arrays["x"])),
        "num_triangles": int(
            snapshot.manifest["num_global_leaves"] * 2 * snapshot.degree**2
        ),
        "ranges": {
            "x": [float(np.min(arrays["x"])), float(np.max(arrays["x"]))],
            "y": [float(np.min(arrays["y"])), float(np.max(arrays["y"]))],
            "rho": [float(np.min(arrays["rho"])), float(np.max(arrays["rho"]))],
            "p": [float(np.min(arrays["p"])), float(np.max(arrays["p"]))],
            "mach": [float(np.min(arrays["mach"])), float(np.max(arrays["mach"]))],
            "vorticity": [
                float(np.min(arrays["vorticity"])),
                float(np.max(arrays["vorticity"])),
            ],
            "abs_vorticity": [
                float(np.min(arrays["abs_vorticity"])),
                float(np.max(arrays["abs_vorticity"])),
            ],
            "level": [int(np.min(arrays["level"])), int(np.max(arrays["level"]))],
        },
        "refinement_check": refinement,
        "generated": [str(path) for path in generated],
    }
    if analysis is not None:
        summary["analysis_final"] = {
            "rows": int(len(analysis["time"])),
            "time": float(analysis["time"][-1]),
            "leaves": int(round(float(analysis["leaves"][-1]))),
            "mortars": int(round(float(analysis["mortars"][-1]))),
            "kinetic_energy": float(analysis["kinetic_energy"][-1]),
            "enstrophy": float(analysis["enstrophy"][-1]),
            "max_abs_vorticity": float(analysis["max_abs_vorticity"][-1]),
            "mass": float(analysis["mass"][-1]),
            "total_energy": float(analysis["total_energy"][-1]),
        }
        summary["vorticity_max_comparison"] = {
            "analysis_final_max_abs_vorticity": float(
                analysis["max_abs_vorticity"][-1]
            ),
            "postprocessed_final_max_abs_vorticity": float(
                np.max(arrays["abs_vorticity"])
            ),
        }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_arguments()
    if args.levels < 2:
        raise ValueError("--levels must be at least 2.")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = infer_output_tag(input_dir, args.output_tag)

    configure_style()
    snapshot = load_snapshot(input_dir)
    bounds = resolve_bounds(args, snapshot)
    triangulation, triangle_levels = build_triangulation(snapshot)
    refinement = leaf_statistics(snapshot)

    generated: list[Path] = []
    for field, label, cmap, quantity, symmetric, nonnegative in (
        ("vorticity", r"vorticity $\omega_z$", "RdBu_r", "vorticity", True, False),
        ("abs_vorticity", r"$|\omega_z|$", "magma", "abs_vorticity", False, True),
        ("speed", "velocity magnitude", "plasma", "speed", False, False),
    ):
        output = output_dir / output_name(tag, quantity, ".png")
        plot_scalar_field(
            snapshot=snapshot,
            triangulation=triangulation,
            field=field,
            label=label,
            output=output,
            bounds=bounds,
            case_label=args.case_label,
            levels=args.levels,
            cmap=cmap,
            symmetric=symmetric,
            nonnegative=nonnegative,
            dpi=args.dpi,
        )
        generated.append(output)

    output = output_dir / output_name(tag, "amr_level", ".png")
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

    output = output_dir / output_name(tag, "mesh", ".png")
    plot_mesh(
        snapshot=snapshot,
        output=output,
        bounds=bounds,
        case_label=args.case_label,
        dpi=args.dpi,
    )
    generated.append(output)

    output = output_dir / output_name(tag, "refinement_check", ".png")
    plot_refinement_check(
        snapshot=snapshot,
        triangulation=triangulation,
        triangle_levels=triangle_levels,
        output=output,
        bounds=bounds,
        case_label=args.case_label,
        dpi=args.dpi,
    )
    generated.append(output)

    analysis = None
    analysis_path = input_dir / ANALYSIS
    if analysis_path.exists():
        analysis = numeric_table(analysis_path)
        for quantity, plotter in (
            ("kinetic_enstrophy_history", plot_kinetic_enstrophy_history),
            ("amr_size_history", plot_amr_size_history),
            ("max_vorticity_history", plot_max_vorticity_history),
            ("conservation_history", plot_conservation_history),
        ):
            output = output_dir / output_name(tag, quantity, ".png")
            plotter(analysis, output, args.case_label, args.dpi)
            generated.append(output)

    summary_path = output_dir / output_name(tag, "summary", ".json")
    write_summary(
        snapshot=snapshot,
        analysis=analysis,
        output=summary_path,
        generated=generated,
        case_label=args.case_label,
        output_tag=tag,
        refinement=refinement,
    )
    generated.append(summary_path)

    print(
        "Loaded "
        f"{snapshot.manifest['num_ranks']} ranks, "
        f"{snapshot.manifest['num_global_leaves']} leaves, "
        f"{len(snapshot.arrays['x'])} nodes at t={snapshot.manifest['time']:g}."
    )
    print(
        "Postprocessed max |vorticity| = "
        f"{float(np.max(snapshot.arrays['abs_vorticity'])):.8g}."
    )
    print(f"Wrote {len(generated)} files to {output_dir}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
