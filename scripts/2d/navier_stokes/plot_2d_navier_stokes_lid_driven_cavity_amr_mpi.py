#!/usr/bin/env python3
"""Plot rank-sharded lid-driven-cavity Navier-Stokes AMR MPI output."""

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
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter


PREFIX = "dgsem2d_navier_stokes_lid_driven_cavity_amr_mpi"
MANIFEST = f"{PREFIX}_solution_manifest.csv"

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
    default_input = (
        Path.home()
        / "Desktop/dgsem_runs/lid_driven_cavity_amr_mpi/batch_001"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument("--case-label", default="2D lid-driven cavity AMR MPI")
    parser.add_argument(
        "--output-tag",
        help="Filename tag. Defaults to batchNNN inferred from --input-dir.",
    )
    parser.add_argument("--lid-speed", type=float, default=1.0)
    parser.add_argument("--levels", type=int, default=64)
    parser.add_argument("--stream-grid", type=int, default=401)
    parser.add_argument("--profile-points", type=int, default=801)
    parser.add_argument("--dpi", type=int, default=300)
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
                f"{path.name} has {rows_in_file} rows; expected {expected_rows}."
            )
        if rows_in_file:
            nonempty_files += 1

    if owned_leaf_total != expected_leaves:
        raise RuntimeError(
            f"Manifest owned_leaves sum is {owned_leaf_total}; "
            f"expected {expected_leaves}."
        )

    arrays: dict[str, np.ndarray] = {}
    for column in FLOAT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=float)
    for column in INT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=np.int64)

    expected_nodes = expected_leaves * nodes_per_leaf
    if len(arrays["x"]) != expected_nodes:
        raise RuntimeError(
            f"Merged solution has {len(arrays['x'])} nodes; "
            f"expected {expected_nodes}."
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


def leaf_slices(snapshot: Snapshot) -> list[tuple[int, int]]:
    _, starts, counts = np.unique(
        snapshot.arrays["global_leaf_index"],
        return_index=True,
        return_counts=True,
    )
    result: list[tuple[int, int]] = []
    for start, count in zip(starts, counts):
        if count != snapshot.nodes_per_leaf:
            raise RuntimeError(
                f"Leaf at row {start} has {count} nodes; "
                f"expected {snapshot.nodes_per_leaf}."
            )
        result.append((int(start), int(start + count)))
    return result


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    weights = np.ones_like(nodes, dtype=float)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
    return weights


def barycentric_basis(nodes: np.ndarray, points: np.ndarray) -> np.ndarray:
    weights = barycentric_weights(nodes)
    basis = np.zeros((len(points), len(nodes)), dtype=float)
    tolerance = 64.0 * np.finfo(float).eps
    for row, point in enumerate(points):
        difference = point - nodes
        exact = np.flatnonzero(np.abs(difference) <= tolerance)
        if exact.size:
            basis[row, exact[0]] = 1.0
            continue
        terms = weights / difference
        basis[row, :] = terms / np.sum(terms)
    return basis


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


def reference_nodes(snapshot: Snapshot) -> np.ndarray:
    nodes_1d = snapshot.degree + 1
    x = snapshot.arrays["x"][: snapshot.nodes_per_leaf].reshape(
        nodes_1d, nodes_1d
    )
    x_line = x[0, :]
    center = 0.5 * (float(x_line[0]) + float(x_line[-1]))
    half_width = 0.5 * (float(x_line[-1]) - float(x_line[0]))
    if half_width <= 0.0:
        raise RuntimeError("Cannot infer reference nodes from the first leaf.")
    return (x_line - center) / half_width


def compute_vorticity(snapshot: Snapshot) -> None:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    derivative = derivative_matrix(reference_nodes(snapshot))
    vorticity = np.empty_like(arrays["u"], dtype=float)

    for start, end in leaf_slices(snapshot):
        x = arrays["x"][start:end].reshape(nodes_1d, nodes_1d)
        y = arrays["y"][start:end].reshape(nodes_1d, nodes_1d)
        u = arrays["u"][start:end].reshape(nodes_1d, nodes_1d)
        v = arrays["v"][start:end].reshape(nodes_1d, nodes_1d)
        width_x = float(np.max(x) - np.min(x))
        width_y = float(np.max(y) - np.min(y))
        if width_x <= 0.0 or width_y <= 0.0:
            raise RuntimeError("Encountered a leaf with non-positive size.")

        dv_dx = (v @ derivative.T) * (2.0 / width_x)
        du_dy = (derivative @ u) * (2.0 / width_y)
        vorticity[start:end] = (dv_dx - du_dy).reshape(snapshot.nodes_per_leaf)

    arrays["vorticity"] = vorticity
    arrays["abs_vorticity"] = np.abs(vorticity)


def domain_bounds(snapshot: Snapshot) -> tuple[float, float, float, float]:
    arrays = snapshot.arrays
    return (
        float(np.min(arrays["x"])),
        float(np.max(arrays["x"])),
        float(np.min(arrays["y"])),
        float(np.max(arrays["y"])),
    )


def leaf_edge_segments(
    snapshot: Snapshot,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for start, end in leaf_slices(snapshot):
        ids = np.arange(start, end, dtype=np.int64)
        corners = (
            ids[0],
            ids[nodes_1d - 1],
            ids[snapshot.nodes_per_leaf - 1],
            ids[snapshot.nodes_per_leaf - nodes_1d],
        )
        for a, b in zip(corners, (*corners[1:], corners[0])):
            segments.append(
                (
                    (float(arrays["x"][a]), float(arrays["y"][a])),
                    (float(arrays["x"][b]), float(arrays["y"][b])),
                )
            )
    return segments


def finish_spatial_axes(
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


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, pad=0.018)
    formatter = ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_powerlimits((-4, 5))
    colorbar.formatter = formatter
    colorbar.update_ticks()
    colorbar.set_label(label)


def robust_levels(
    values: np.ndarray,
    count: int,
    *,
    symmetric: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    finite = np.asarray(values)[np.isfinite(values)]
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


def interpolate_regular_grid(
    snapshot: Snapshot,
    field: str,
    bounds: tuple[float, float, float, float],
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ma.MaskedArray]:
    xmin, xmax, ymin, ymax = bounds
    grid_x = np.linspace(xmin, xmax, resolution)
    grid_y = np.linspace(ymin, ymax, resolution)
    sums = np.zeros((resolution, resolution), dtype=float)
    counts = np.zeros((resolution, resolution), dtype=np.int64)
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    reference = reference_nodes(snapshot)
    tolerance = 1.0e-12 * max(xmax - xmin, ymax - ymin, 1.0)

    for start, end in leaf_slices(snapshot):
        x = arrays["x"][start:end]
        y = arrays["y"][start:end]
        leaf_xmin = float(np.min(x))
        leaf_xmax = float(np.max(x))
        leaf_ymin = float(np.min(y))
        leaf_ymax = float(np.max(y))
        x_indices = np.flatnonzero(
            (grid_x >= leaf_xmin - tolerance)
            & (grid_x <= leaf_xmax + tolerance)
        )
        y_indices = np.flatnonzero(
            (grid_y >= leaf_ymin - tolerance)
            & (grid_y <= leaf_ymax + tolerance)
        )
        if x_indices.size == 0 or y_indices.size == 0:
            continue

        xi = (
            2.0
            * (grid_x[x_indices] - leaf_xmin)
            / (leaf_xmax - leaf_xmin)
            - 1.0
        )
        eta = (
            2.0
            * (grid_y[y_indices] - leaf_ymin)
            / (leaf_ymax - leaf_ymin)
            - 1.0
        )
        basis_x = barycentric_basis(reference, xi)
        basis_y = barycentric_basis(reference, eta)
        local = arrays[field][start:end].reshape(nodes_1d, nodes_1d)
        block = basis_y @ local @ basis_x.T
        index = np.ix_(y_indices, x_indices)
        sums[index] += block
        counts[index] += 1

    if np.any(counts == 0):
        missing = int(np.count_nonzero(counts == 0))
        raise RuntimeError(
            f"Regular-grid interpolation left {missing} samples uncovered."
        )
    grid_values = np.ma.asarray(sums / counts)
    return grid_x, grid_y, grid_values


def plot_velocity_streamlines(
    *,
    snapshot: Snapshot,
    output: Path,
    case_label: str,
    levels: int,
    stream_grid: int,
    dpi: int,
) -> None:
    bounds = domain_bounds(snapshot)
    grid_x, grid_y, grid_u = interpolate_regular_grid(
        snapshot, "u", bounds, stream_grid
    )
    _, _, grid_v = interpolate_regular_grid(snapshot, "v", bounds, stream_grid)
    grid_speed = np.ma.sqrt(grid_u * grid_u + grid_v * grid_v)
    contour_levels = robust_levels(grid_speed.compressed(), levels, nonnegative=True)

    fig, ax = plt.subplots(figsize=(7.4, 6.4), constrained_layout=True)
    filled = ax.contourf(
        grid_x,
        grid_y,
        grid_speed,
        levels=contour_levels,
        cmap="viridis",
        extend="max",
    )
    ax.streamplot(
        grid_x,
        grid_y,
        grid_u,
        grid_v,
        color="black",
        density=1.8,
        linewidth=0.55,
        arrowsize=0.70,
        minlength=0.08,
        maxlength=5.0,
    )
    add_colorbar(fig, ax, filled, r"speed $|\mathbf{u}|$")
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_spatial_axes(
        ax,
        bounds,
        f"{case_label} speed and streamlines, t={time:g}, rev={revision}",
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_vorticity(
    *,
    snapshot: Snapshot,
    output: Path,
    case_label: str,
    levels: int,
    stream_grid: int,
    dpi: int,
) -> None:
    bounds = domain_bounds(snapshot)
    values = snapshot.arrays["vorticity"]
    contour_levels = robust_levels(values, levels, symmetric=True)
    grid_x, grid_y, grid_vorticity = interpolate_regular_grid(
        snapshot, "vorticity", bounds, stream_grid
    )

    fig, ax = plt.subplots(figsize=(7.4, 6.4), constrained_layout=True)
    filled = ax.contourf(
        grid_x,
        grid_y,
        grid_vorticity,
        levels=contour_levels,
        cmap="coolwarm",
        extend="both",
    )
    sparse_levels = contour_levels[:: max(1, levels // 12)]
    ax.contour(
        grid_x,
        grid_y,
        grid_vorticity,
        levels=sparse_levels,
        colors="black",
        linewidths=0.18,
        alpha=0.25,
    )
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot),
            colors="black",
            linewidths=0.08,
            alpha=0.16,
        )
    )
    add_colorbar(fig, ax, filled, r"vorticity $\omega_z=\partial_xv-\partial_yu$")
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_spatial_axes(
        ax,
        bounds,
        f"{case_label} vorticity, t={time:g}, rev={revision}",
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def level_counts(snapshot: Snapshot) -> dict[int, int]:
    counts: dict[int, int] = {}
    for start, _ in leaf_slices(snapshot):
        level = int(snapshot.arrays["level"][start])
        counts[level] = counts.get(level, 0) + 1
    return counts


def plot_amr_level_and_mesh(
    *,
    snapshot: Snapshot,
    output: Path,
    case_label: str,
    dpi: int,
) -> None:
    bounds = domain_bounds(snapshot)
    counts = level_counts(snapshot)
    min_level = min(counts)
    max_level = max(counts)
    boundaries = np.arange(min_level - 0.5, max_level + 1.5, 1.0)
    cmap = plt.get_cmap("viridis", max_level - min_level + 1)
    norm = mcolors.BoundaryNorm(boundaries, cmap.N)
    segments = leaf_edge_segments(snapshot)
    arrays = snapshot.arrays
    rectangles: list[Rectangle] = []
    rectangle_levels: list[int] = []
    for start, end in leaf_slices(snapshot):
        leaf_xmin = float(np.min(arrays["x"][start:end]))
        leaf_xmax = float(np.max(arrays["x"][start:end]))
        leaf_ymin = float(np.min(arrays["y"][start:end]))
        leaf_ymax = float(np.max(arrays["y"][start:end]))
        rectangles.append(
            Rectangle(
                (leaf_xmin, leaf_ymin),
                leaf_xmax - leaf_xmin,
                leaf_ymax - leaf_ymin,
            )
        )
        rectangle_levels.append(int(arrays["level"][start]))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5), constrained_layout=True)
    colored = PatchCollection(
        rectangles,
        cmap=cmap,
        norm=norm,
        edgecolor="black",
        linewidth=0.22,
        alpha=0.94,
    )
    colored.set_array(np.asarray(rectangle_levels, dtype=float))
    axes[0].add_collection(colored)
    colorbar = fig.colorbar(
        colored,
        ax=axes[0],
        pad=0.018,
        ticks=range(min_level, max_level + 1),
    )
    colorbar.set_label("AMR level")

    axes[1].add_collection(
        LineCollection(
            segments,
            colors="black",
            linewidths=0.48,
            alpha=0.88,
        )
    )
    count_text = ", ".join(f"L{level}: {count}" for level, count in sorted(counts.items()))
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_spatial_axes(
        axes[0],
        bounds,
        f"AMR level, t={time:g}, rev={revision}",
    )
    finish_spatial_axes(
        axes[1],
        bounds,
        f"Leaf mesh: {snapshot.manifest['num_global_leaves']} leaves\n{count_text}",
    )
    fig.suptitle(case_label)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def evaluate_centerline(
    snapshot: Snapshot,
    *,
    orientation: str,
    points: int,
) -> dict[str, np.ndarray]:
    arrays = snapshot.arrays
    xmin, xmax, ymin, ymax = domain_bounds(snapshot)
    center_x = 0.5 * (xmin + xmax)
    center_y = 0.5 * (ymin + ymax)
    reference = reference_nodes(snapshot)
    nodes_1d = snapshot.degree + 1
    tolerance = 1.0e-12 * max(xmax - xmin, ymax - ymin, 1.0)

    if orientation == "vertical":
        coordinate = np.linspace(ymin, ymax, points)
        fixed = center_x
    elif orientation == "horizontal":
        coordinate = np.linspace(xmin, xmax, points)
        fixed = center_y
    else:
        raise ValueError(f"Unknown centerline orientation: {orientation}")

    sums = {field: np.zeros(points, dtype=float) for field in ("u", "v")}
    trace_count = np.zeros(points, dtype=np.int64)

    for start, end in leaf_slices(snapshot):
        x = arrays["x"][start:end].reshape(nodes_1d, nodes_1d)
        y = arrays["y"][start:end].reshape(nodes_1d, nodes_1d)
        leaf_xmin = float(np.min(x))
        leaf_xmax = float(np.max(x))
        leaf_ymin = float(np.min(y))
        leaf_ymax = float(np.max(y))

        if orientation == "vertical":
            if fixed < leaf_xmin - tolerance or fixed > leaf_xmax + tolerance:
                continue
            selected = (coordinate >= leaf_ymin - tolerance) & (
                coordinate <= leaf_ymax + tolerance
            )
            if not np.any(selected):
                continue
            xi = 2.0 * (fixed - leaf_xmin) / (leaf_xmax - leaf_xmin) - 1.0
            eta = (
                2.0
                * (coordinate[selected] - leaf_ymin)
                / (leaf_ymax - leaf_ymin)
                - 1.0
            )
            basis_fixed = barycentric_basis(reference, np.asarray([xi]))[0]
            basis_variable = barycentric_basis(reference, eta)
            for field in ("u", "v"):
                local = arrays[field][start:end].reshape(nodes_1d, nodes_1d)
                sums[field][selected] += basis_variable @ local @ basis_fixed
        else:
            if fixed < leaf_ymin - tolerance or fixed > leaf_ymax + tolerance:
                continue
            selected = (coordinate >= leaf_xmin - tolerance) & (
                coordinate <= leaf_xmax + tolerance
            )
            if not np.any(selected):
                continue
            eta = 2.0 * (fixed - leaf_ymin) / (leaf_ymax - leaf_ymin) - 1.0
            xi = (
                2.0
                * (coordinate[selected] - leaf_xmin)
                / (leaf_xmax - leaf_xmin)
                - 1.0
            )
            basis_fixed = barycentric_basis(reference, np.asarray([eta]))[0]
            basis_variable = barycentric_basis(reference, xi)
            for field in ("u", "v"):
                local = arrays[field][start:end].reshape(nodes_1d, nodes_1d)
                sums[field][selected] += basis_variable @ (basis_fixed @ local)
        trace_count[selected] += 1

    if np.any(trace_count == 0):
        missing = int(np.count_nonzero(trace_count == 0))
        raise RuntimeError(
            f"Centerline interpolation left {missing} of {points} samples uncovered."
        )

    normalized = (
        (coordinate - ymin) / (ymax - ymin)
        if orientation == "vertical"
        else (coordinate - xmin) / (xmax - xmin)
    )
    return {
        "coordinate": coordinate,
        "normalized_coordinate": normalized,
        "u": sums["u"] / trace_count,
        "v": sums["v"] / trace_count,
        "trace_count": trace_count,
    }


def write_profile_csv(
    path: Path,
    profile: dict[str, np.ndarray],
    *,
    orientation: str,
    lid_speed: float,
) -> None:
    coordinate_name = "y" if orientation == "vertical" else "x"
    normalized_name = f"{coordinate_name}_normalized"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                coordinate_name,
                normalized_name,
                "u",
                "v",
                "u_over_lid_speed",
                "v_over_lid_speed",
                "trace_count",
            )
        )
        for coordinate, normalized, u, v, count in zip(
            profile["coordinate"],
            profile["normalized_coordinate"],
            profile["u"],
            profile["v"],
            profile["trace_count"],
        ):
            writer.writerow(
                (
                    f"{coordinate:.17g}",
                    f"{normalized:.17g}",
                    f"{u:.17g}",
                    f"{v:.17g}",
                    f"{u / lid_speed:.17g}",
                    f"{v / lid_speed:.17g}",
                    int(count),
                )
            )


def plot_centerline_profiles(
    *,
    vertical: dict[str, np.ndarray],
    horizontal: dict[str, np.ndarray],
    output: Path,
    case_label: str,
    time: float,
    lid_speed: float,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), constrained_layout=True)
    axes[0].plot(
        vertical["u"] / lid_speed,
        vertical["normalized_coordinate"],
        color="tab:blue",
        linewidth=1.5,
    )
    axes[0].axvline(0.0, color="black", linewidth=0.6, alpha=0.45)
    axes[0].set_xlabel(r"$u/U_{\mathrm{lid}}$")
    axes[0].set_ylabel(r"$y_c=(y-y_{\min})/(y_{\max}-y_{\min})$")
    axes[0].set_title("Vertical centerline: x=0")

    axes[1].plot(
        horizontal["normalized_coordinate"],
        horizontal["v"] / lid_speed,
        color="tab:red",
        linewidth=1.5,
    )
    axes[1].axhline(0.0, color="black", linewidth=0.6, alpha=0.45)
    axes[1].set_xlabel(r"$x_c=(x-x_{\min})/(x_{\max}-x_{\min})$")
    axes[1].set_ylabel(r"$v/U_{\mathrm{lid}}$")
    axes[1].set_title("Horizontal centerline: y=0")

    for ax in axes:
        ax.grid(True, linewidth=0.35, alpha=0.35)
    fig.suptitle(f"{case_label} centerline velocity profiles, t={time:g}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    path: Path,
    snapshot: Snapshot,
    vertical: dict[str, np.ndarray],
    horizontal: dict[str, np.ndarray],
    lid_speed: float,
) -> None:
    arrays = snapshot.arrays
    counts = level_counts(snapshot)
    summary = {
        "case": PREFIX,
        "time": snapshot.manifest["time"],
        "mesh_revision": snapshot.manifest["mesh_revision"],
        "num_ranks": snapshot.manifest["num_ranks"],
        "nonempty_rank_files": snapshot.manifest["nonempty_rank_files"],
        "num_global_leaves": snapshot.manifest["num_global_leaves"],
        "degree": snapshot.degree,
        "domain_bounds": list(domain_bounds(snapshot)),
        "lid_speed": lid_speed,
        "level_counts": {str(level): count for level, count in sorted(counts.items())},
        "speed_min": float(np.min(arrays["speed"])),
        "speed_max": float(np.max(arrays["speed"])),
        "vorticity_min": float(np.min(arrays["vorticity"])),
        "vorticity_max": float(np.max(arrays["vorticity"])),
        "max_abs_vorticity": float(np.max(arrays["abs_vorticity"])),
        "vertical_centerline_u_min": float(np.min(vertical["u"])),
        "vertical_centerline_u_max": float(np.max(vertical["u"])),
        "horizontal_centerline_v_min": float(np.min(horizontal["v"])),
        "horizontal_centerline_v_max": float(np.max(horizontal["v"])),
        "centerline_trace_averaging": True,
    }
    with path.open("w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_arguments()
    if args.lid_speed == 0.0:
        raise ValueError("--lid-speed must be nonzero.")
    if args.levels < 8:
        raise ValueError("--levels must be at least 8.")
    if args.stream_grid < 51:
        raise ValueError("--stream-grid must be at least 51.")
    if args.profile_points < 51:
        raise ValueError("--profile-points must be at least 51.")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = infer_output_tag(input_dir, args.output_tag)

    snapshot = load_snapshot(input_dir)
    vertical = evaluate_centerline(
        snapshot, orientation="vertical", points=args.profile_points
    )
    horizontal = evaluate_centerline(
        snapshot, orientation="horizontal", points=args.profile_points
    )

    outputs = {
        "velocity_streamlines": output_dir
        / output_name(tag, "velocity_streamlines", ".png"),
        "vorticity": output_dir / output_name(tag, "vorticity", ".png"),
        "amr_level_leaf_mesh": output_dir
        / output_name(tag, "amr_level_leaf_mesh", ".png"),
        "centerline_velocity_profiles": output_dir
        / output_name(tag, "centerline_velocity_profiles", ".png"),
        "vertical_centerline_profile": output_dir
        / output_name(tag, "vertical_centerline_profile", ".csv"),
        "horizontal_centerline_profile": output_dir
        / output_name(tag, "horizontal_centerline_profile", ".csv"),
        "summary": output_dir / output_name(tag, "summary", ".json"),
    }

    plot_velocity_streamlines(
        snapshot=snapshot,
        output=outputs["velocity_streamlines"],
        case_label=args.case_label,
        levels=args.levels,
        stream_grid=args.stream_grid,
        dpi=args.dpi,
    )
    plot_vorticity(
        snapshot=snapshot,
        output=outputs["vorticity"],
        case_label=args.case_label,
        levels=args.levels,
        stream_grid=args.stream_grid,
        dpi=args.dpi,
    )
    plot_amr_level_and_mesh(
        snapshot=snapshot,
        output=outputs["amr_level_leaf_mesh"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    plot_centerline_profiles(
        vertical=vertical,
        horizontal=horizontal,
        output=outputs["centerline_velocity_profiles"],
        case_label=args.case_label,
        time=float(snapshot.manifest["time"]),
        lid_speed=args.lid_speed,
        dpi=args.dpi,
    )
    write_profile_csv(
        outputs["vertical_centerline_profile"],
        vertical,
        orientation="vertical",
        lid_speed=args.lid_speed,
    )
    write_profile_csv(
        outputs["horizontal_centerline_profile"],
        horizontal,
        orientation="horizontal",
        lid_speed=args.lid_speed,
    )
    write_summary(
        outputs["summary"],
        snapshot,
        vertical,
        horizontal,
        args.lid_speed,
    )

    print(
        "Loaded "
        f"{snapshot.manifest['num_ranks']} ranks, "
        f"{snapshot.manifest['num_global_leaves']} leaves, "
        f"{len(snapshot.arrays['x'])} nodes at t={snapshot.manifest['time']:g}."
    )
    print(
        f"Vorticity range: [{np.min(snapshot.arrays['vorticity']):.8g}, "
        f"{np.max(snapshot.arrays['vorticity']):.8g}]."
    )
    print(f"Wrote {len(outputs)} files to {output_dir}.")


if __name__ == "__main__":
    main()
