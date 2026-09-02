#!/usr/bin/env python3
"""Plot rank-sharded 2D Navier-Stokes viscous shock tube AMR MPI output."""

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


PREFIX = "dgsem2d_navier_stokes_viscous_shock_tube_amr_mpi"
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
        Path.home() / "Desktop/dgsem_runs/viscous_shock_tube_amr_mpi/batch_001"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument("--case-label", default="2D viscous shock tube AMR MPI")
    parser.add_argument(
        "--output-tag",
        help="Filename tag. Defaults to batchNNN inferred from --input-dir.",
    )
    parser.add_argument("--levels", type=int, default=56)
    parser.add_argument(
        "--contour-lines",
        type=int,
        default=100,
        help="Number of black density-contour lines in schlieren-style plots.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--xmin", type=float, default=0.0)
    parser.add_argument("--xmax", type=float, default=1.0)
    parser.add_argument("--ymin", type=float, default=0.0)
    parser.add_argument("--ymax", type=float, default=1.0)
    parser.add_argument("--zoom-xmin", type=float, default=0.35)
    parser.add_argument("--zoom-xmax", type=float, default=0.65)
    parser.add_argument("--zoom-ymin", type=float, default=0.0)
    parser.add_argument("--zoom-ymax", type=float, default=1.0)
    parser.add_argument(
        "--no-zoom",
        action="store_true",
        help="Only plot the full-domain views.",
    )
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

    manifest = {
        "format_version": int(first["format_version"]),
        "time": time,
        "mesh_revision": mesh_revision,
        "num_ranks": expected_ranks,
        "num_global_leaves": expected_leaves,
        "num_nodes_per_leaf": nodes_per_leaf,
        "nonempty_rank_files": nonempty_files,
    }
    return Snapshot(arrays=arrays, degree=degree, manifest=manifest)


def build_triangulation(
    snapshot: Snapshot,
) -> tuple[mtri.Triangulation, np.ndarray, np.ndarray]:
    arrays = snapshot.arrays
    degree = snapshot.degree
    nodes_1d = degree + 1
    nodes_per_leaf = snapshot.nodes_per_leaf

    leaves, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    triangles: list[tuple[int, int, int]] = []
    triangle_levels: list[int] = []
    triangle_leaves: list[int] = []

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
                triangle_leaves.extend((int(leaf), int(leaf)))

    triangulation = mtri.Triangulation(
        arrays["x"], arrays["y"], np.asarray(triangles, dtype=np.int64)
    )
    return (
        triangulation,
        np.asarray(triangle_levels, dtype=np.int64),
        np.asarray(triangle_leaves, dtype=np.int64),
    )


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


def scalar_levels(values: np.ndarray, count: int) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("Cannot plot a field with no finite values.")
    vmin = float(np.nanpercentile(finite, 0.25))
    vmax = float(np.nanpercentile(finite, 99.75))
    if vmax <= vmin:
        padding = max(1.0, abs(vmin)) * 1.0e-12
        vmin -= padding
        vmax += padding
    return np.linspace(vmin, vmax, count)


def figure_size(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, xmax, ymin, ymax = bounds
    aspect = (xmax - xmin) / max(ymax - ymin, 1.0e-12)
    width = 8.0
    height = width / max(aspect, 1.0e-12)
    return width, float(np.clip(height, 4.2, 7.2))


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, pad=0.018)
    formatter = ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_powerlimits((-4, 5))
    colorbar.formatter = formatter
    colorbar.update_ticks()
    colorbar.set_label(label)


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
    case_label: str,
    output: Path,
    bounds: tuple[float, float, float, float],
    levels: int,
    cmap: str,
    dpi: int,
) -> None:
    values = snapshot.arrays[field]
    cropped, _ = crop_triangles(triangulation, bounds)
    source = values_in_bounds(snapshot.arrays["x"], snapshot.arrays["y"], values, bounds)
    contour_values = scalar_levels(source, levels)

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
        linewidths=0.20,
        alpha=0.32,
    )
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.08,
            alpha=0.18,
        )
    )
    add_colorbar(fig, ax, filled, label)
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(ax, bounds, f"{case_label} {label}, t={time:g}, rev={revision}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_density_contours(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    contour_values: np.ndarray,
    output: Path,
    bounds: tuple[float, float, float, float],
    dpi: int,
) -> None:
    density = snapshot.arrays["rho"]
    cropped, _ = crop_triangles(triangulation, bounds)
    time = snapshot.manifest["time"]
    ranks = snapshot.manifest["num_ranks"]
    leaves = snapshot.manifest["num_global_leaves"]

    fig, ax = plt.subplots(figsize=figure_size(bounds), constrained_layout=True)
    ax.tricontour(
        cropped,
        density,
        levels=contour_values,
        colors="black",
        linewidths=0.38,
        linestyles="solid",
    )
    finish_axes(
        ax,
        bounds,
        f"Density contours (t={time:g}, {leaves} AMR leaves, {ranks} MPI ranks)",
    )
    ax.minorticks_on()
    ax.tick_params(which="major", length=6.0, width=1.0)
    ax.tick_params(which="minor", length=3.0, width=0.8)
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
        alpha=0.92,
    )
    ax.add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.16,
            alpha=0.52,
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


def leaf_statistics(snapshot: Snapshot) -> list[dict[str, float | int]]:
    arrays = snapshot.arrays
    nodes_per_leaf = snapshot.nodes_per_leaf
    leaves, starts, counts = np.unique(
        arrays["global_leaf_index"], return_index=True, return_counts=True
    )
    rho_range = max(float(np.ptp(arrays["rho"])), 1.0e-300)
    p_range = max(float(np.ptp(arrays["p"])), 1.0e-300)
    stats: list[dict[str, float | int]] = []

    for leaf, start, count in zip(leaves, starts, counts):
        if count != nodes_per_leaf:
            continue
        ids = np.arange(start, start + count, dtype=np.int64)
        x = arrays["x"][ids]
        y = arrays["y"][ids]
        rho = arrays["rho"][ids]
        p = arrays["p"][ids]
        rho_span = float(np.ptp(rho))
        p_span = float(np.ptp(p))
        score = math.hypot(rho_span / rho_range, p_span / p_range)
        stats.append(
            {
                "leaf": int(leaf),
                "level": int(arrays["level"][start]),
                "x_center": float(np.mean(x)),
                "y_center": float(np.mean(y)),
                "x_min": float(np.min(x)),
                "x_max": float(np.max(x)),
                "y_min": float(np.min(y)),
                "y_max": float(np.max(y)),
                "rho_span": rho_span,
                "p_span": p_span,
                "feature_score": score,
            }
        )
    return stats


def leaf_bbox(stats: list[dict[str, float | int]]) -> list[float] | None:
    if not stats:
        return None
    return [
        float(min(item["x_min"] for item in stats)),
        float(max(item["x_max"] for item in stats)),
        float(min(item["y_min"] for item in stats)),
        float(max(item["y_max"] for item in stats)),
    ]


def plot_refinement_check(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    triangle_levels: np.ndarray,
    triangle_leaves: np.ndarray,
    stats: list[dict[str, float | int]],
    output: Path,
    bounds: tuple[float, float, float, float],
    case_label: str,
    dpi: int,
) -> None:
    score_by_leaf = {
        int(item["leaf"]): float(item["feature_score"]) for item in stats
    }
    triangle_scores = np.asarray(
        [score_by_leaf[int(leaf)] for leaf in triangle_leaves], dtype=float
    )
    cropped_level, keep = crop_triangles(triangulation, bounds)
    face_levels = triangle_levels[keep]
    face_scores = triangle_scores[keep]

    min_level = int(np.min(triangle_levels))
    max_level = int(np.max(triangle_levels))
    boundaries = np.arange(min_level - 0.5, max_level + 1.5, 1.0)
    level_cmap = plt.get_cmap("viridis", max_level - min_level + 1)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)
    score_max = float(np.nanpercentile(face_scores, 99.5))
    if score_max <= 0.0:
        score_max = 1.0

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.5), constrained_layout=True)

    level_plot = axes[0].tripcolor(
        cropped_level,
        facecolors=face_levels,
        shading="flat",
        cmap=level_cmap,
        norm=level_norm,
        alpha=0.90,
    )
    density = snapshot.arrays["rho"]
    density_values = values_in_bounds(
        snapshot.arrays["x"], snapshot.arrays["y"], density, bounds
    )
    density_levels = scalar_levels(density_values, 18)
    axes[0].tricontour(
        cropped_level,
        density,
        levels=density_levels[::2],
        colors="black",
        linewidths=0.25,
        alpha=0.42,
    )
    axes[0].add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.12,
            alpha=0.42,
        )
    )
    level_bar = fig.colorbar(
        level_plot,
        ax=axes[0],
        pad=0.018,
        ticks=range(min_level, max_level + 1),
    )
    level_bar.set_label("AMR level")

    score_plot = axes[1].tripcolor(
        cropped_level,
        facecolors=face_scores,
        shading="flat",
        cmap="magma",
        vmin=0.0,
        vmax=score_max,
        alpha=0.92,
    )
    axes[1].add_collection(
        LineCollection(
            leaf_edge_segments(snapshot, bounds),
            colors="black",
            linewidths=0.12,
            alpha=0.42,
        )
    )
    score_bar = fig.colorbar(score_plot, ax=axes[1], pad=0.018)
    score_bar.set_label("normalized local rho/p variation")

    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_axes(
        axes[0],
        bounds,
        f"AMR level + density contours, t={time:g}, rev={revision}",
    )
    finish_axes(axes[1], bounds, "local density/pressure variation")
    fig.suptitle(case_label)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def refinement_summary(stats: list[dict[str, float | int]]) -> dict[str, object]:
    if not stats:
        return {}
    levels = np.asarray([int(item["level"]) for item in stats], dtype=np.int64)
    scores = np.asarray([float(item["feature_score"]) for item in stats], dtype=float)
    max_level = int(np.max(levels))
    threshold = float(np.nanpercentile(scores, 90.0))
    high_feature = [
        item for item in stats if float(item["feature_score"]) >= threshold
    ]
    high_or_near_max = [
        item for item in stats if int(item["level"]) >= max_level - 1
    ]
    max_level_stats = [item for item in stats if int(item["level"]) == max_level]
    high_feature_leaf_ids = {int(item["leaf"]) for item in high_feature}
    near_max_leaf_ids = {int(item["leaf"]) for item in high_or_near_max}
    overlap = (
        len(high_feature_leaf_ids.intersection(near_max_leaf_ids))
        / max(len(high_feature_leaf_ids), 1)
    )
    level_counts = {
        str(level): int(np.count_nonzero(levels == level))
        for level in range(int(np.min(levels)), max_level + 1)
    }
    return {
        "level_counts_by_leaf": level_counts,
        "max_level": max_level,
        "feature_score_p90": threshold,
        "high_feature_leaf_count": len(high_feature),
        "high_or_near_max_level_leaf_count": len(high_or_near_max),
        "high_feature_near_max_level_overlap_fraction": float(overlap),
        "high_feature_bbox": leaf_bbox(high_feature),
        "max_level_bbox": leaf_bbox(max_level_stats),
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


def write_summary(
    *,
    snapshot: Snapshot,
    output: Path,
    generated: list[Path],
    case_label: str,
    output_tag: str,
    refinement: dict[str, object],
) -> None:
    arrays = snapshot.arrays
    summary = {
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
            "level": [int(np.min(arrays["level"])), int(np.max(arrays["level"]))],
        },
        "refinement_check": refinement,
        "generated": [str(path) for path in generated],
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_arguments()
    if args.levels < 2:
        raise ValueError("--levels must be at least 2.")
    if args.contour_lines < 10:
        raise ValueError("--contour-lines must be at least 10.")
    full_bounds = (args.xmin, args.xmax, args.ymin, args.ymax)
    zoom_bounds = (args.zoom_xmin, args.zoom_xmax, args.zoom_ymin, args.zoom_ymax)
    for name, bounds in (("full", full_bounds), ("zoom", zoom_bounds)):
        xmin, xmax, ymin, ymax = bounds
        if not (xmin < xmax and ymin < ymax):
            raise ValueError(f"{name} plotting bounds must be strictly increasing")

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
    triangulation, triangle_levels, triangle_leaves = build_triangulation(snapshot)
    stats = leaf_statistics(snapshot)
    refinement = refinement_summary(stats)

    generated: list[Path] = []
    plot_bounds: list[tuple[str, tuple[float, float, float, float]]] = [
        ("full_domain", full_bounds)
    ]
    if not args.no_zoom:
        plot_bounds.append(("zoom", zoom_bounds))

    for suffix, bounds in plot_bounds:
        for field, label, cmap, quantity in (
            ("rho", "density", "magma", "density"),
            ("p", "pressure", "viridis", "pressure"),
        ):
            output = output_dir / output_name(tag, f"{quantity}_{suffix}", ".png")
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
                dpi=args.dpi,
            )
            generated.append(output)

        output = output_dir / output_name(tag, f"amr_level_{suffix}", ".png")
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

    density_contour_values = scalar_levels(
        snapshot.arrays["rho"], args.contour_lines
    )
    contour_views = (
        ("density_contours_full_domain", full_bounds),
        ("density_contours_lower_right_zoom", (0.5, 1.0, 0.0, 0.45)),
    )
    for quantity, bounds in contour_views:
        output = output_dir / output_name(tag, quantity, ".png")
        plot_density_contours(
            snapshot=snapshot,
            triangulation=triangulation,
            contour_values=density_contour_values,
            output=output,
            bounds=bounds,
            dpi=args.dpi,
        )
        generated.append(output)

    output = output_dir / output_name(tag, "refinement_check", ".png")
    plot_refinement_check(
        snapshot=snapshot,
        triangulation=triangulation,
        triangle_levels=triangle_levels,
        triangle_leaves=triangle_leaves,
        stats=stats,
        output=output,
        bounds=zoom_bounds if not args.no_zoom else full_bounds,
        case_label=args.case_label,
        dpi=args.dpi,
    )
    generated.append(output)

    summary_path = output_dir / output_name(tag, "summary", ".json")
    write_summary(
        snapshot=snapshot,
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
    print(f"Wrote {len(generated)} files to {output_dir}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
