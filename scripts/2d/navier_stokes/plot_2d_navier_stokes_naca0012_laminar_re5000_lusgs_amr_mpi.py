#!/usr/bin/env python3
"""Plot laminar NACA0012 Re=5000 steady MPI output."""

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


PREFIX = "naca0012_laminar_re5000_amr"
MANIFEST = f"{PREFIX}_solution_manifest.csv"
SURFACE = f"{PREFIX}_surface.csv"
HISTORY = f"{PREFIX}_history.csv"
LUSGS_HISTORY = f"{PREFIX}_lusgs_history.csv"
FORWARD_EULER_LTS_HISTORY = f"{PREFIX}_forward_euler_lts_history.csv"
SSPRK3_LTS_HISTORY = f"{PREFIX}_ssprk3_lts_history.csv"
TRAILING_EDGE_ROOT = 1.0089304113651427

FLOAT_COLUMNS = ("time", "x", "y", "rho", "u", "v", "p", "mach")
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
        manifest: dict[str, int | float],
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
        / "Desktop/dgsem_runs/naca0012_laminar_re5000_amr_mpi"
        / "lusgs/batch_001"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument(
        "--output-tag",
        help="Filename tag; inferred as <solver>_batchNNN by default.",
    )
    parser.add_argument(
        "--prefix",
        default=PREFIX,
        help=(
            "Solver output prefix (default: %(default)s); use "
            "naca0012_laminar_re5000_fixed for the fixed-grid case."
        ),
    )
    parser.add_argument("--case-label", default="NACA0012 M=0.5 Re=5000 LU-SGS")
    parser.add_argument("--xmin", type=float, default=-0.2)
    parser.add_argument("--xmax", type=float, default=1.5)
    parser.add_argument("--ymin", type=float, default=-0.5)
    parser.add_argument("--ymax", type=float, default=0.5)
    parser.add_argument("--wake-xmin", type=float, default=0.75)
    parser.add_argument("--wake-xmax", type=float, default=3.0)
    parser.add_argument("--wake-ymin", type=float, default=-0.5)
    parser.add_argument("--wake-ymax", type=float, default=0.5)
    parser.add_argument("--levels", type=int, default=64)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def infer_output_tag(input_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested.strip().strip("_")
    match = re.search(r"batch[_-]?(\d+)", input_dir.name, flags=re.IGNORECASE)
    batch = f"batch{int(match.group(1)):03d}" if match else input_dir.name
    solver = input_dir.parent.name
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{solver}_{batch}").strip("_")


def output_name(tag: str, quantity: str, extension: str = ".png") -> str:
    parts = (PREFIX, tag, quantity)
    return "_".join(part for part in parts if part) + extension


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def infer_degree(nodes_per_leaf: int) -> int:
    nodes_1d = math.isqrt(nodes_per_leaf)
    if nodes_1d * nodes_1d != nodes_per_leaf or nodes_1d < 2:
        raise RuntimeError(
            f"nodes_per_leaf={nodes_per_leaf} is not a tensor-product count"
        )
    return nodes_1d - 1


def load_snapshot(input_dir: Path) -> Snapshot:
    manifest_rows = read_rows(input_dir / MANIFEST)
    if not manifest_rows:
        raise RuntimeError("empty solution manifest")
    first = manifest_rows[0]
    expected_ranks = int(first["num_ranks"])
    expected_leaves = int(first["num_global_leaves"])
    nodes_per_leaf = int(first["num_nodes_per_leaf"])
    degree = infer_degree(nodes_per_leaf)
    time = float(first["time"])
    revision = int(first["mesh_revision"])
    if len(manifest_rows) != expected_ranks:
        raise RuntimeError(
            f"manifest lists {len(manifest_rows)} ranks; expected {expected_ranks}"
        )

    values: dict[str, list[float | int]] = {
        column: [] for column in (*FLOAT_COLUMNS, *INT_COLUMNS)
    }
    owned_leaf_total = 0
    nonempty_ranks = 0
    for entry in sorted(manifest_rows, key=lambda row: int(row["rank"])):
        rank = int(entry["rank"])
        owned_leaves = int(entry["owned_leaves"])
        owned_leaf_total += owned_leaves
        nonempty_ranks += int(owned_leaves > 0)
        path = input_dir / entry["file"]
        rows_in_file = 0
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_SOLUTION_COLUMNS.difference(reader.fieldnames or ())
            if missing:
                raise RuntimeError(
                    f"{path.name} is missing columns: {', '.join(sorted(missing))}"
                )
            for row in reader:
                if int(row["rank"]) != rank:
                    raise RuntimeError(f"{path.name} contains a mismatched rank")
                rows_in_file += 1
                for column in FLOAT_COLUMNS:
                    values[column].append(float(row[column]))
                for column in INT_COLUMNS:
                    values[column].append(int(row[column]))
        expected_rows = owned_leaves * nodes_per_leaf
        if rows_in_file != expected_rows:
            raise RuntimeError(
                f"{path.name} has {rows_in_file} rows; expected {expected_rows}"
            )

    if owned_leaf_total != expected_leaves:
        raise RuntimeError(
            f"owned leaves sum to {owned_leaf_total}; expected {expected_leaves}"
        )
    arrays: dict[str, np.ndarray] = {}
    for column in FLOAT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=float)
    for column in INT_COLUMNS:
        arrays[column] = np.asarray(values[column], dtype=np.int64)

    order = np.lexsort((arrays["node"], arrays["global_leaf_index"]))
    for column, array in arrays.items():
        arrays[column] = array[order]
    expected_nodes = expected_leaves * nodes_per_leaf
    if arrays["x"].size != expected_nodes:
        raise RuntimeError(
            f"merged solution has {arrays['x'].size} nodes; expected {expected_nodes}"
        )
    keys = arrays["global_leaf_index"] * nodes_per_leaf + arrays["node"]
    if np.unique(keys).size != expected_nodes:
        raise RuntimeError("duplicate or missing global_leaf_index/node keys")
    if not np.allclose(arrays["time"], time, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("rank shards disagree on solution time")
    if not np.all(arrays["mesh_revision"] == revision):
        raise RuntimeError("rank shards disagree on mesh revision")

    arrays["speed"] = np.hypot(arrays["u"], arrays["v"])
    metadata: dict[str, int | float] = {
        "time": time,
        "mesh_revision": revision,
        "num_ranks": expected_ranks,
        "nonempty_ranks": nonempty_ranks,
        "num_global_leaves": expected_leaves,
        "num_nodes": expected_nodes,
        "nodes_per_leaf": nodes_per_leaf,
    }
    snapshot = Snapshot(arrays=arrays, degree=degree, manifest=metadata)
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
                f"leaf at row {start} has {count} nodes; "
                f"expected {snapshot.nodes_per_leaf}"
            )
        result.append((int(start), int(start + count)))
    return result


def legendre_gauss_lobatto_nodes(degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("degree must be at least one")
    if degree == 1:
        return np.asarray((-1.0, 1.0))
    polynomial = np.polynomial.legendre.Legendre.basis(degree)
    interior = np.sort(polynomial.deriv().roots())
    return np.concatenate(([-1.0], interior, [1.0]))


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    weights = np.ones_like(nodes)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
    return weights


def derivative_matrix(nodes: np.ndarray) -> np.ndarray:
    weights = barycentric_weights(nodes)
    count = len(nodes)
    derivative = np.zeros((count, count), dtype=float)
    for i in range(count):
        for j in range(count):
            if i != j:
                derivative[i, j] = (
                    weights[j] / (weights[i] * (nodes[i] - nodes[j]))
                )
        derivative[i, i] = -float(np.sum(derivative[i]))
    return derivative


def compute_vorticity(snapshot: Snapshot) -> None:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    derivative = derivative_matrix(
        legendre_gauss_lobatto_nodes(snapshot.degree)
    )
    vorticity = np.empty_like(arrays["u"])
    for start, end in leaf_slices(snapshot):
        x = arrays["x"][start:end].reshape(nodes_1d, nodes_1d)
        y = arrays["y"][start:end].reshape(nodes_1d, nodes_1d)
        u = arrays["u"][start:end].reshape(nodes_1d, nodes_1d)
        v = arrays["v"][start:end].reshape(nodes_1d, nodes_1d)

        x_xi = x @ derivative.T
        x_eta = derivative @ x
        y_xi = y @ derivative.T
        y_eta = derivative @ y
        u_xi = u @ derivative.T
        u_eta = derivative @ u
        v_xi = v @ derivative.T
        v_eta = derivative @ v
        jacobian = x_xi * y_eta - x_eta * y_xi
        scale = max(1.0, float(np.max(np.abs(jacobian))))
        if np.any(np.abs(jacobian) <= 1.0e-13 * scale):
            raise RuntimeError("near-singular curved leaf in vorticity calculation")

        du_dy = (-x_eta * u_xi + x_xi * u_eta) / jacobian
        dv_dx = (y_eta * v_xi - y_xi * v_eta) / jacobian
        vorticity[start:end] = (dv_dx - du_dy).reshape(
            snapshot.nodes_per_leaf
        )
    arrays["vorticity"] = vorticity
    arrays["abs_vorticity"] = np.abs(vorticity)


def triangulate(
    snapshot: Snapshot,
) -> tuple[mtri.Triangulation, np.ndarray]:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    triangles: list[tuple[int, int, int]] = []
    triangle_levels: list[int] = []

    def append_triangle(a: int, b: int, c: int, level: int) -> None:
        signed_area = (
            (arrays["x"][b] - arrays["x"][a])
            * (arrays["y"][c] - arrays["y"][a])
            - (arrays["y"][b] - arrays["y"][a])
            * (arrays["x"][c] - arrays["x"][a])
        )
        if abs(float(signed_area)) <= 1.0e-22:
            return
        if signed_area < 0.0:
            b, c = c, b
        triangles.append((a, b, c))
        triangle_levels.append(level)

    for start, end in leaf_slices(snapshot):
        ids = np.arange(start, end, dtype=np.int64)
        level = int(arrays["level"][start])
        for j in range(snapshot.degree):
            for i in range(snapshot.degree):
                n00 = int(ids[j * nodes_1d + i])
                n10 = int(ids[j * nodes_1d + i + 1])
                n01 = int(ids[(j + 1) * nodes_1d + i])
                n11 = int(ids[(j + 1) * nodes_1d + i + 1])
                append_triangle(n00, n10, n11, level)
                append_triangle(n00, n11, n01, level)
    return (
        mtri.Triangulation(
            arrays["x"],
            arrays["y"],
            np.asarray(triangles, dtype=np.int64),
        ),
        np.asarray(triangle_levels, dtype=np.int64),
    )


def cropped_triangulation(
    triangulation: mtri.Triangulation,
    bounds: tuple[float, float, float, float],
) -> tuple[mtri.Triangulation, np.ndarray]:
    xmin, xmax, ymin, ymax = bounds
    triangles = triangulation.triangles
    triangle_x = triangulation.x[triangles]
    triangle_y = triangulation.y[triangles]
    keep = (
        (np.max(triangle_x, axis=1) >= xmin)
        & (np.min(triangle_x, axis=1) <= xmax)
        & (np.max(triangle_y, axis=1) >= ymin)
        & (np.min(triangle_y, axis=1) <= ymax)
    )
    if not np.any(keep):
        raise RuntimeError(f"no triangles overlap bounds {bounds}")
    return (
        mtri.Triangulation(
            triangulation.x,
            triangulation.y,
            triangles[keep],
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


def field_mask(
    arrays: dict[str, np.ndarray],
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    return (
        (arrays["x"] >= xmin)
        & (arrays["x"] <= xmax)
        & (arrays["y"] >= ymin)
        & (arrays["y"] <= ymax)
    )


def robust_levels(
    values: np.ndarray,
    count: int,
    *,
    symmetric: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("cannot plot a field with no finite values")
    if nonnegative:
        lower = 0.0
        upper = float(np.nanpercentile(finite, 99.5))
    else:
        lower = float(np.nanpercentile(finite, 0.5))
        upper = float(np.nanpercentile(finite, 99.5))
    if symmetric:
        extent = max(abs(lower), abs(upper))
        lower = -extent
        upper = extent
    if upper <= lower:
        padding = max(1.0, abs(lower)) * 1.0e-12
        lower -= padding
        upper += padding
    return np.linspace(lower, upper, count)


def figure_size(
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    aspect = (bounds[1] - bounds[0]) / max(bounds[3] - bounds[2], 1.0e-12)
    width = 8.8
    return width, float(np.clip(width / aspect, 4.8, 8.0))


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, pad=0.018)
    formatter = ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_powerlimits((-4, 5))
    colorbar.formatter = formatter
    colorbar.update_ticks()
    colorbar.set_label(label)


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
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    bounds: tuple[float, float, float, float],
    field: str,
    label: str,
    output: Path,
    case_label: str,
    levels: int,
    cmap: str,
    symmetric: bool,
    nonnegative: bool,
    draw_mesh: bool,
    dpi: int,
) -> None:
    cropped, _ = cropped_triangulation(triangulation, bounds)
    visible = snapshot.arrays[field][field_mask(snapshot.arrays, bounds)]
    contour_levels = robust_levels(
        visible,
        levels,
        symmetric=symmetric,
        nonnegative=nonnegative,
    )
    fig, ax = plt.subplots(
        figsize=figure_size(bounds),
        constrained_layout=True,
    )
    filled = ax.tricontourf(
        cropped,
        snapshot.arrays[field],
        levels=contour_levels,
        cmap=cmap,
        extend="both" if not nonnegative else "max",
    )
    sparse_levels = contour_levels[:: max(1, levels // 10)]
    ax.tricontour(
        cropped,
        snapshot.arrays[field],
        levels=sparse_levels,
        colors="black",
        linewidths=0.16,
        alpha=0.23,
    )
    if draw_mesh:
        ax.add_collection(
            LineCollection(
                leaf_segments(snapshot, bounds),
                colors="black",
                linewidths=0.06,
                alpha=0.12,
            )
        )
    add_colorbar(fig, ax, filled, label)
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_field_axes(
        ax,
        bounds,
        f"{case_label} {label}, t={time:g}, rev={revision}",
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def leaf_segments(
    snapshot: Snapshot,
    bounds: tuple[float, float, float, float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    arrays = snapshot.arrays
    nodes_1d = snapshot.degree + 1
    xmin, xmax, ymin, ymax = bounds
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for start, end in leaf_slices(snapshot):
        ids = np.arange(start, end, dtype=np.int64)
        edges = (
            ids[:nodes_1d],
            ids[nodes_1d - 1 :: nodes_1d],
            ids[-nodes_1d:],
            ids[::nodes_1d],
        )
        for edge in edges:
            for first, second in zip(edge[:-1], edge[1:]):
                x0 = float(arrays["x"][first])
                y0 = float(arrays["y"][first])
                x1 = float(arrays["x"][second])
                y1 = float(arrays["y"][second])
                if (
                    min(x0, x1) <= xmax
                    and max(x0, x1) >= xmin
                    and min(y0, y1) <= ymax
                    and max(y0, y1) >= ymin
                ):
                    segments.append(((x0, y0), (x1, y1)))
    return segments


def leaf_level_counts(snapshot: Snapshot) -> dict[int, int]:
    levels = [
        int(snapshot.arrays["level"][start])
        for start, _ in leaf_slices(snapshot)
    ]
    return {
        level: levels.count(level)
        for level in sorted(set(levels))
    }


def plot_amr_level_and_mesh(
    *,
    snapshot: Snapshot,
    triangulation: mtri.Triangulation,
    triangle_levels: np.ndarray,
    bounds: tuple[float, float, float, float],
    output: Path,
    case_label: str,
    adaptive_mesh: bool,
    dpi: int,
) -> None:
    cropped, keep = cropped_triangulation(triangulation, bounds)
    visible_levels = triangle_levels[keep]
    min_level = int(np.min(triangle_levels))
    max_level = int(np.max(triangle_levels))
    boundaries = np.arange(min_level - 0.5, max_level + 1.5, 1.0)
    cmap = plt.get_cmap("viridis", max_level - min_level + 1)
    norm = mcolors.BoundaryNorm(boundaries, cmap.N)
    segments = leaf_segments(snapshot, bounds)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.2),
        constrained_layout=True,
    )
    colored = axes[0].tripcolor(
        cropped,
        facecolors=visible_levels,
        shading="flat",
        cmap=cmap,
        norm=norm,
        edgecolors="none",
        antialiased=False,
    )
    axes[0].add_collection(
        LineCollection(
            segments,
            colors="black",
            linewidths=0.08,
            alpha=0.42,
        )
    )
    colorbar = fig.colorbar(
        colored,
        ax=axes[0],
        pad=0.018,
        ticks=range(min_level, max_level + 1),
    )
    level_label = "AMR level" if adaptive_mesh else "mesh level"
    colorbar.set_label(level_label)
    axes[1].add_collection(
        LineCollection(
            segments,
            colors="black",
            linewidths=0.16,
            alpha=0.80,
        )
    )
    counts = leaf_level_counts(snapshot)
    count_text = ", ".join(
        f"L{level}: {count}" for level, count in counts.items()
    )
    time = snapshot.manifest["time"]
    revision = snapshot.manifest["mesh_revision"]
    finish_field_axes(
        axes[0],
        bounds,
        f"{level_label}, t={time:g}, rev={revision}",
    )
    finish_field_axes(
        axes[1],
        bounds,
        f"Leaf mesh: {snapshot.manifest['num_global_leaves']} leaves\n{count_text}",
    )
    fig.suptitle(case_label)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def averaged_surface(
    rows: list[dict[str, str]],
    side: str,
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
    data: list[tuple[float, float, float]] = []
    for (x, _), values in groups.items():
        data.append(
            (
                x,
                float(np.mean([value[0] for value in values])),
                float(np.mean([value[1] for value in values])),
            )
        )
    data.sort()
    if not data:
        raise RuntimeError(f"no {side} airfoil surface samples")
    columns = tuple(np.asarray(column) for column in zip(*data))
    return columns


def surface_statistics(rows: list[dict[str, str]]) -> dict[str, float]:
    xu, cpu, cfu = averaged_surface(rows, "upper")
    xl, cpl, cfl = averaged_surface(rows, "lower")
    return {
        "cp_min": float(min(np.min(cpu), np.min(cpl))),
        "cp_max": float(max(np.max(cpu), np.max(cpl))),
        "cf_min": float(min(np.min(cfu), np.min(cfl))),
        "cf_max": float(max(np.max(cfu), np.max(cfl))),
        "surface_rows": len(rows),
    }


def plot_surface_quantity(
    *,
    rows: list[dict[str, str]],
    quantity: str,
    output: Path,
    case_label: str,
    dpi: int,
) -> None:
    xu, cpu, cfu = averaged_surface(rows, "upper")
    xl, cpl, cfl = averaged_surface(rows, "lower")
    if quantity == "cp":
        upper = cpu
        lower = cpl
        ylabel = r"$C_p$"
        title = "surface pressure coefficient"
    elif quantity == "cf":
        upper = cfu
        lower = cfl
        ylabel = r"$C_f$"
        title = "surface skin-friction coefficient"
    else:
        raise ValueError(f"unknown surface quantity: {quantity}")

    fig, ax = plt.subplots(figsize=(8.0, 4.9), constrained_layout=True)
    ax.plot(xu, upper, "-", linewidth=1.35, label="upper surface")
    ax.plot(xl, lower, "--", linewidth=1.35, label="lower surface")
    if quantity == "cp":
        ax.invert_yaxis()
    else:
        ax.axhline(0.0, color="black", linewidth=0.65, alpha=0.55)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("x/c")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{case_label} {title}")
    ax.grid(True, linewidth=0.35, alpha=0.30)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_surface_reference_quantity(
    *,
    rows: list[dict[str, str]],
    quantity: str,
    output: Path,
    case_label: str,
    dpi: int,
) -> None:
    xu, cpu, cfu = averaged_surface(rows, "upper")
    xl, cpl, cfl = averaged_surface(rows, "lower")
    common_x = np.linspace(0.0, 1.0, 600)
    cp_mean = 0.5 * (
        np.interp(common_x, xu, cpu) + np.interp(common_x, xl, cpl)
    )
    cf_mean = 0.5 * (
        np.interp(common_x, xu, cfu) + np.interp(common_x, xl, cfl)
    )
    upper_signed_cf = cfu
    lower_signed_cf = -cfl
    upper_markevery = max(1, len(xu) // 24)
    lower_markevery = max(1, len(xl) // 24)

    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
        }
    ):
        fig, ax = plt.subplots(figsize=(5.1, 4.8), constrained_layout=True)
        if quantity == "cp":
            ax.plot(
                common_x,
                cp_mean,
                color="black",
                linewidth=1.25,
                label="symmetric mean",
            )
            ax.plot(
                xu,
                cpu,
                linestyle="none",
                marker="^",
                markevery=upper_markevery,
                markersize=4.2,
                markerfacecolor="none",
                markeredgecolor="red",
                markeredgewidth=0.9,
                label="upper surface",
            )
            ax.plot(
                xl,
                cpl,
                linestyle="none",
                marker="s",
                markevery=lower_markevery,
                markersize=3.8,
                markerfacecolor="none",
                markeredgecolor="blue",
                markeredgewidth=0.9,
                label="lower surface",
            )
            ax.set_ylim(-0.45, 1.16)
            ax.set_ylabel(r"$C_p$")
            ax.legend(frameon=False, loc="center right")
            title = "surface pressure coefficient distribution"
        elif quantity == "cf":
            ax.plot(
                common_x,
                cf_mean,
                color="black",
                linewidth=1.25,
                label="symmetric mean",
            )
            ax.plot(
                common_x,
                -cf_mean,
                color="black",
                linewidth=1.25,
            )
            ax.plot(
                xu,
                upper_signed_cf,
                linestyle="none",
                marker="^",
                markevery=upper_markevery,
                markersize=4.2,
                markerfacecolor="none",
                markeredgecolor="red",
                markeredgewidth=0.9,
                label="upper surface",
            )
            ax.plot(
                xl,
                lower_signed_cf,
                linestyle="none",
                marker="s",
                markevery=lower_markevery,
                markersize=3.8,
                markerfacecolor="none",
                markeredgecolor="blue",
                markeredgewidth=0.9,
                label="lower surface",
            )
            ax.axhline(0.0, color="black", linewidth=0.55)
            ax.set_ylim(-0.15, 0.15)
            ax.set_ylabel(r"$C_f$")
            ax.legend(frameon=False, loc="upper right")
            title = "surface skin-friction coefficient distribution"
        else:
            raise ValueError(f"unknown surface quantity: {quantity}")

        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("x/c")
        ax.set_box_aspect(1.0)
        ax.minorticks_on()
        ax.tick_params(direction="in", which="both")
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        fig.suptitle(f"{case_label} {title}", fontsize=11)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def numeric_table(path: Path) -> dict[str, np.ndarray]:
    rows = read_rows(path)
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    columns = list(rows[0].keys())
    data: dict[str, list[float]] = {column: [] for column in columns}
    for row in rows:
        for column in columns:
            data[column].append(float(row[column]))
    return {
        column: np.asarray(values, dtype=float)
        for column, values in data.items()
    }


def positive_for_log(values: np.ndarray) -> np.ndarray:
    absolute = np.abs(values)
    positive = absolute[np.isfinite(absolute) & (absolute > 0.0)]
    if positive.size == 0:
        return np.ones_like(absolute)
    floor = 0.5 * float(np.min(positive))
    return np.maximum(absolute, floor)


def plot_lusgs_history(
    *,
    data: dict[str, np.ndarray],
    output: Path,
    case_label: str,
    steady_solver_label: str,
    dpi: int,
) -> None:
    iteration = data["iteration"]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 7.4),
        constrained_layout=True,
    )
    residuals = (
        ("residual_rho", r"$\rho$"),
        ("residual_rho_u", r"$\rho u$"),
        ("residual_rho_v", r"$\rho v$"),
        ("residual_energy", r"$E$"),
        ("residual_max", "maximum"),
    )
    for column, label in residuals:
        axes[0, 0].semilogy(
            iteration,
            positive_for_log(data[column]),
            linewidth=1.0,
            label=label,
        )
    changed = data.get("mesh_changed", np.zeros_like(iteration)) > 0.5
    if np.any(changed):
        axes[0, 0].scatter(
            iteration[changed],
            positive_for_log(data["residual_max"][changed]),
            s=8,
            color="black",
            alpha=0.35,
            label="mesh changed",
            zorder=4,
        )
    axes[0, 0].set_ylabel("scaled residual")
    axes[0, 0].set_title(f"{steady_solver_label} residual components")
    axes[0, 0].legend(frameon=False, ncol=2)

    axes[0, 1].semilogy(
        iteration,
        positive_for_log(data["max_correction"]),
        color="tab:purple",
        linewidth=1.1,
    )
    axes[0, 1].set_ylabel("maximum correction")
    axes[0, 1].set_title(f"{steady_solver_label} correction")

    axes[1, 0].plot(
        iteration,
        data["cfl"],
        color="tab:blue",
        linewidth=1.1,
        label="CFL",
    )
    axes[1, 0].plot(
        iteration,
        data["relaxation"],
        color="tab:orange",
        linewidth=1.0,
        label="relaxation",
    )
    axes[1, 0].set_xlabel("iteration")
    axes[1, 0].set_ylabel("value")
    axes[1, 0].set_title("Pseudo-time controls")
    axes[1, 0].legend(frameon=False)

    drag_axis = axes[1, 1]
    lift_axis = drag_axis.twinx()
    drag_axis.plot(
        iteration,
        data["drag_coefficient"],
        color="tab:blue",
        linewidth=1.1,
        label=r"$C_D$",
    )
    lift_axis.plot(
        iteration,
        data["lift_coefficient"],
        color="tab:red",
        linewidth=1.0,
        label=r"$C_L$",
    )
    drag_axis.set_xlabel("iteration")
    drag_axis.set_ylabel(r"$C_D$")
    lift_axis.set_ylabel(r"$C_L$")
    drag_axis.set_title("Aerodynamic coefficients")
    lines = drag_axis.lines + lift_axis.lines
    drag_axis.legend(
        lines,
        [line.get_label() for line in lines],
        frameon=False,
    )

    for ax in axes.flat:
        ax.grid(True, linewidth=0.35, alpha=0.30)
    final_residual = data["residual_max"][-1]
    fig.suptitle(
        f"{case_label} convergence, final residual={final_residual:.4e}"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_density_residual_time_steps(
    *,
    data: dict[str, np.ndarray],
    output: Path,
    case_label: str,
    steady_solver_label: str,
    dpi: int,
) -> None:
    iteration = data["iteration"]
    residual = positive_for_log(data["residual_rho"])
    sample_count = min(iteration.size, 3000)
    sample = np.unique(
        np.linspace(0, iteration.size - 1, sample_count, dtype=int)
    )
    marker_count = min(sample.size, 45)
    markers = sample[
        np.linspace(0, sample.size - 1, marker_count, dtype=int)
    ]

    fig, ax = plt.subplots(
        figsize=(7.2, 5.2),
        constrained_layout=True,
    )
    ax.semilogy(
        iteration[sample],
        residual[sample],
        color="black",
        linewidth=1.05,
        label=steady_solver_label,
    )
    ax.semilogy(
        iteration[markers],
        residual[markers],
        linestyle="none",
        marker="s",
        markersize=3.2,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.65,
    )
    ax.set_xlim(0.0, float(iteration[-1]))
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Residual for density")
    ax.set_title(f"{case_label} density-residual convergence")
    ax.legend(frameon=False)
    ax.grid(False)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_physical_history(
    *,
    data: dict[str, np.ndarray],
    output: Path,
    case_label: str,
    dpi: int,
) -> None:
    time = data.get("time", data.get("pseudo_time"))
    if time is None:
        raise KeyError("physical history requires time or pseudo_time")
    leaves = data.get("leaves", data.get("elements"))
    if leaves is None:
        raise KeyError("physical history requires leaves or elements")
    mortars = data.get("mortars", np.zeros_like(leaves))
    fixed_grid = "leaves" not in data
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 7.4),
        constrained_layout=True,
    )
    drag_axis = axes[0, 0]
    lift_axis = drag_axis.twinx()
    drag_axis.plot(
        time,
        data["drag_coefficient"],
        color="tab:blue",
        linewidth=1.1,
        label=r"$C_D$",
    )
    lift_axis.plot(
        time,
        data["lift_coefficient"],
        color="tab:red",
        linewidth=1.0,
        label=r"$C_L$",
    )
    drag_axis.set_ylabel(r"$C_D$")
    lift_axis.set_ylabel(r"$C_L$")
    drag_axis.set_title("Aerodynamic coefficients")
    lines = drag_axis.lines + lift_axis.lines
    drag_axis.legend(
        lines,
        [line.get_label() for line in lines],
        frameon=False,
    )

    axes[0, 1].step(
        time,
        leaves,
        where="post",
        linewidth=1.1,
        label="leaves",
    )
    axes[0, 1].step(
        time,
        mortars,
        where="post",
        linewidth=1.0,
        label="mortars",
    )
    axes[0, 1].set_ylabel("count")
    axes[0, 1].set_title(
        "Fixed mesh size" if fixed_grid else "AMR mesh size"
    )
    axes[0, 1].legend(frameon=False)

    vorticity_axis = axes[1, 0]
    mach_axis = vorticity_axis.twinx()
    vorticity_axis.semilogy(
        time,
        positive_for_log(data["max_abs_vorticity"]),
        color="tab:purple",
        linewidth=1.1,
        label=r"max $|\omega_z|$",
    )
    mach_axis.plot(
        time,
        data["max_mach"],
        color="tab:green",
        linewidth=1.0,
        label="max Mach",
    )
    vorticity_axis.set_xlabel("pseudo-time")
    vorticity_axis.set_ylabel(r"max $|\omega_z|$")
    mach_axis.set_ylabel("max Mach")
    vorticity_axis.set_title("Flow extrema")
    lines = vorticity_axis.lines + mach_axis.lines
    vorticity_axis.legend(
        lines,
        [line.get_label() for line in lines],
        frameon=False,
    )

    for column, label in (
        ("min_density", r"min $\rho$"),
        ("max_density", r"max $\rho$"),
        ("min_pressure", "min p"),
        ("max_pressure", "max p"),
    ):
        axes[1, 1].plot(time, data[column], linewidth=1.0, label=label)
    axes[1, 1].set_xlabel("pseudo-time")
    axes[1, 1].set_ylabel("bound")
    axes[1, 1].set_title("Physical bounds")
    axes[1, 1].legend(frameon=False, ncol=2)

    for ax in axes.flat:
        ax.grid(True, linewidth=0.35, alpha=0.30)
    fig.suptitle(f"{case_label} physical and mesh history")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    *,
    path: Path,
    snapshot: Snapshot,
    surface_stats: dict[str, float],
    history: dict[str, np.ndarray],
    lusgs_history: dict[str, np.ndarray],
    steady_solver_label: str,
) -> None:
    arrays = snapshot.arrays
    full_bounds = (
        float(np.min(arrays["x"])),
        float(np.max(arrays["x"])),
        float(np.min(arrays["y"])),
        float(np.max(arrays["y"])),
    )
    residual_initial = float(lusgs_history["residual_max"][0])
    residual_final = float(lusgs_history["residual_max"][-1])
    summary: dict[str, object] = {
        "case": PREFIX,
        **snapshot.manifest,
        "degree": snapshot.degree,
        "domain_bounds": list(full_bounds),
        "level_counts": {
            str(level): count
            for level, count in leaf_level_counts(snapshot).items()
        },
        "density_min": float(np.min(arrays["rho"])),
        "density_max": float(np.max(arrays["rho"])),
        "pressure_min": float(np.min(arrays["p"])),
        "pressure_max": float(np.max(arrays["p"])),
        "mach_min": float(np.min(arrays["mach"])),
        "mach_max": float(np.max(arrays["mach"])),
        "vorticity_min": float(np.min(arrays["vorticity"])),
        "vorticity_max": float(np.max(arrays["vorticity"])),
        "max_abs_vorticity_from_solution": float(
            np.max(arrays["abs_vorticity"])
        ),
        "final_drag_coefficient": float(history["drag_coefficient"][-1]),
        "final_lift_coefficient": float(history["lift_coefficient"][-1]),
        "final_history_max_abs_vorticity": float(
            history["max_abs_vorticity"][-1]
        ),
        "steady_solver": steady_solver_label,
        "steady_final_iteration": int(lusgs_history["iteration"][-1]),
        "steady_final_cfl": float(lusgs_history["cfl"][-1]),
        "steady_final_relaxation": float(
            lusgs_history["relaxation"][-1]
        ),
        "steady_initial_residual_max": residual_initial,
        "steady_final_residual_max": residual_final,
        "steady_residual_reduction_factor": (
            residual_final / residual_initial
            if residual_initial != 0.0
            else None
        ),
        "steady_final_max_correction": float(
            lusgs_history["max_correction"][-1]
        ),
        **surface_stats,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def main() -> None:
    global PREFIX, MANIFEST, SURFACE, HISTORY, LUSGS_HISTORY
    global FORWARD_EULER_LTS_HISTORY, SSPRK3_LTS_HISTORY
    args = parse_arguments()
    PREFIX = args.prefix.strip()
    if not PREFIX:
        raise ValueError("--prefix cannot be empty")
    MANIFEST = f"{PREFIX}_solution_manifest.csv"
    SURFACE = f"{PREFIX}_surface.csv"
    HISTORY = f"{PREFIX}_history.csv"
    LUSGS_HISTORY = f"{PREFIX}_lusgs_history.csv"
    FORWARD_EULER_LTS_HISTORY = f"{PREFIX}_forward_euler_lts_history.csv"
    SSPRK3_LTS_HISTORY = f"{PREFIX}_ssprk3_lts_history.csv"
    if args.levels < 8:
        raise ValueError("--levels must be at least 8")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = infer_output_tag(input_dir, args.output_tag)

    snapshot = load_snapshot(input_dir)
    triangulation, triangle_levels = triangulate(snapshot)
    near_bounds = (args.xmin, args.xmax, args.ymin, args.ymax)
    wake_bounds = (
        args.wake_xmin,
        args.wake_xmax,
        args.wake_ymin,
        args.wake_ymax,
    )
    arrays = snapshot.arrays
    full_bounds = (
        float(np.min(arrays["x"])),
        float(np.max(arrays["x"])),
        float(np.min(arrays["y"])),
        float(np.max(arrays["y"])),
    )
    surface_rows = read_rows(input_dir / SURFACE)
    history = numeric_table(input_dir / HISTORY)
    lusgs_history_path = input_dir / LUSGS_HISTORY
    forward_euler_lts_history_path = input_dir / FORWARD_EULER_LTS_HISTORY
    ssprk3_lts_history_path = input_dir / SSPRK3_LTS_HISTORY
    if lusgs_history_path.exists():
        steady_solver_label = "LU-SGS"
        steady_solver_tag = "lusgs"
        steady_history_path = lusgs_history_path
    elif forward_euler_lts_history_path.exists():
        steady_solver_label = "Forward Euler LTS"
        steady_solver_tag = "forward_euler_lts"
        steady_history_path = forward_euler_lts_history_path
    elif ssprk3_lts_history_path.exists():
        steady_solver_label = "SSPRK3 LTS"
        steady_solver_tag = "ssprk3_lts"
        steady_history_path = ssprk3_lts_history_path
    else:
        raise FileNotFoundError(
            "missing steady convergence history; expected "
            f"{lusgs_history_path.name}, "
            f"{forward_euler_lts_history_path.name}, or "
            f"{ssprk3_lts_history_path.name}"
        )
    lusgs_history = numeric_table(steady_history_path)
    if "cfl" not in lusgs_history:
        lusgs_history["cfl"] = lusgs_history["accepted_cfl"]
    adaptive_mesh = "leaves" in history

    outputs = {
        "mach_full": output_dir / output_name(tag, "mach_full"),
        "mach_nearfield": output_dir / output_name(tag, "mach_nearfield"),
        "pressure_nearfield": output_dir
        / output_name(tag, "pressure_nearfield"),
        "density_nearfield": output_dir
        / output_name(tag, "density_nearfield"),
        "vorticity_nearfield": output_dir
        / output_name(tag, "vorticity_nearfield"),
        "vorticity_wake": output_dir
        / output_name(tag, "vorticity_wake"),
        "level_leaf_mesh": output_dir
        / output_name(
            tag,
            "amr_level_leaf_mesh"
            if adaptive_mesh
            else "fixed_level_leaf_mesh",
        ),
        "cp_surface": output_dir / output_name(tag, "cp_surface"),
        "cf_surface": output_dir / output_name(tag, "cf_surface"),
        "cp_reference_style": output_dir
        / output_name(tag, "cp_reference_style"),
        "cf_reference_style": output_dir
        / output_name(tag, "cf_reference_style"),
        "steady_convergence": output_dir
        / output_name(tag, f"{steady_solver_tag}_convergence"),
        "density_residual_time_steps": output_dir
        / output_name(
            tag,
            f"{steady_solver_tag}_density_residual_time_steps",
        ),
        "physical_history": output_dir
        / output_name(tag, "physical_history"),
        "summary": output_dir / output_name(tag, "summary", ".json"),
    }

    plot_field(
        snapshot=snapshot,
        triangulation=triangulation,
        bounds=full_bounds,
        field="mach",
        label="Mach",
        output=outputs["mach_full"],
        case_label=args.case_label,
        levels=args.levels,
        cmap="turbo",
        symmetric=False,
        nonnegative=True,
        draw_mesh=False,
        dpi=args.dpi,
    )
    for field, label, key, cmap, symmetric, nonnegative in (
        (
            "mach",
            "Mach",
            "mach_nearfield",
            "turbo",
            False,
            True,
        ),
        (
            "p",
            "pressure",
            "pressure_nearfield",
            "turbo",
            False,
            False,
        ),
        (
            "rho",
            "density",
            "density_nearfield",
            "turbo",
            False,
            False,
        ),
        (
            "vorticity",
            r"vorticity $\omega_z$",
            "vorticity_nearfield",
            "coolwarm",
            True,
            False,
        ),
    ):
        plot_field(
            snapshot=snapshot,
            triangulation=triangulation,
            bounds=near_bounds,
            field=field,
            label=label,
            output=outputs[key],
            case_label=args.case_label,
            levels=args.levels,
            cmap=cmap,
            symmetric=symmetric,
            nonnegative=nonnegative,
            draw_mesh=field == "vorticity",
            dpi=args.dpi,
        )
    plot_field(
        snapshot=snapshot,
        triangulation=triangulation,
        bounds=wake_bounds,
        field="vorticity",
        label=r"vorticity $\omega_z$",
        output=outputs["vorticity_wake"],
        case_label=args.case_label,
        levels=args.levels,
        cmap="coolwarm",
        symmetric=True,
        nonnegative=False,
        draw_mesh=True,
        dpi=args.dpi,
    )
    plot_amr_level_and_mesh(
        snapshot=snapshot,
        triangulation=triangulation,
        triangle_levels=triangle_levels,
        bounds=near_bounds,
        output=outputs["level_leaf_mesh"],
        case_label=args.case_label,
        adaptive_mesh=adaptive_mesh,
        dpi=args.dpi,
    )
    surface_stats = surface_statistics(surface_rows)
    plot_surface_quantity(
        rows=surface_rows,
        quantity="cp",
        output=outputs["cp_surface"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    plot_surface_quantity(
        rows=surface_rows,
        quantity="cf",
        output=outputs["cf_surface"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    plot_surface_reference_quantity(
        rows=surface_rows,
        quantity="cp",
        output=outputs["cp_reference_style"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    plot_surface_reference_quantity(
        rows=surface_rows,
        quantity="cf",
        output=outputs["cf_reference_style"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    plot_lusgs_history(
        data=lusgs_history,
        output=outputs["steady_convergence"],
        case_label=args.case_label,
        steady_solver_label=steady_solver_label,
        dpi=args.dpi,
    )
    plot_density_residual_time_steps(
        data=lusgs_history,
        output=outputs["density_residual_time_steps"],
        case_label=args.case_label,
        steady_solver_label=steady_solver_label,
        dpi=args.dpi,
    )
    plot_physical_history(
        data=history,
        output=outputs["physical_history"],
        case_label=args.case_label,
        dpi=args.dpi,
    )
    write_summary(
        path=outputs["summary"],
        snapshot=snapshot,
        surface_stats=surface_stats,
        history=history,
        lusgs_history=lusgs_history,
        steady_solver_label=steady_solver_label,
    )

    print(
        "Loaded "
        f"{snapshot.manifest['num_ranks']} ranks, "
        f"{snapshot.manifest['num_global_leaves']} leaves, "
        f"{snapshot.manifest['num_nodes']} nodes at t="
        f"{snapshot.manifest['time']:g}."
    )
    print(
        f"{steady_solver_label} final iteration/residual/Cd/Cl: "
        f"{int(lusgs_history['iteration'][-1])} / "
        f"{lusgs_history['residual_max'][-1]:.8g} / "
        f"{history['drag_coefficient'][-1]:.8g} / "
        f"{history['lift_coefficient'][-1]:.8g}."
    )
    print(f"Wrote {len(outputs)} files to {output_dir}.")


if __name__ == "__main__":
    main()
