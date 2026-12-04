#!/usr/bin/env python3

"""Post-process distributed 3D Sedov blast-wave VTK output.

The solver writes one ASCII VTU shard per MPI rank and a PVTU index for each
saved time. This script reads those shards directly, averages coincident DG
surface nodes on Cartesian center planes, and produces slice, radial-profile,
symmetry, shock-propagation, and conservation diagnostics.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
import numpy as np


POINT_FIELDS = (
    "density",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "pressure",
    "mach",
    "shock_indicator_alpha",
    "radius",
    "entropy_measure",
)

FIELD_STYLE = {
    "density": (r"Density $\rho$", "viridis"),
    "pressure": (r"Pressure $p$ (log scale)", "magma"),
    "mach": (r"Mach number $M$", "turbo"),
    "shock_indicator_alpha": (r"Shock indicator $\alpha$", "cividis"),
    "entropy_measure": ("Entropy measure", "plasma"),
    "radial_velocity": (r"Radial velocity $u_r$", "RdBu_r"),
}

STEP_PATTERN = re.compile(r"step_(\d+)\.pvtu$")


@dataclass
class Snapshot:
    step: int
    time: float
    pvtu_path: Path
    mpi_ranks: int
    visualization_cells: int
    points: np.ndarray
    fields: dict[str, np.ndarray]


@dataclass
class PlaneSlice:
    name: str
    coordinate: float
    horizontal_label: str
    vertical_label: str
    horizontal: np.ndarray
    vertical: np.ndarray
    fields: dict[str, np.ndarray]


@dataclass
class SnapshotProduct:
    step: int
    time: float
    mpi_ranks: int
    visualization_cells: int
    point_count: int
    bounds: list[list[float]]
    field_ranges: dict[str, list[float]]
    planes: dict[str, PlaneSlice]
    radial: dict[str, np.ndarray]


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#20252b",
            "axes.labelcolor": "#20252b",
            "axes.titleweight": "semibold",
            "axes.grid": False,
            "font.size": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
        }
    )


def discover_snapshots(input_dir: Path) -> list[Path]:
    candidates = sorted(input_dir.rglob("sedov_blast_wave_3d_step_*.pvtu"))
    if not candidates:
        raise FileNotFoundError(
            f"No sedov_blast_wave_3d_step_*.pvtu files found below {input_dir}"
        )
    parents = {path.parent for path in candidates}
    if len(parents) != 1:
        locations = "\n".join(f"  - {path}" for path in sorted(parents))
        raise ValueError(
            "Input contains more than one Sedov output directory; pass one job "
            f"directory explicitly:\n{locations}"
        )
    return sorted(candidates, key=step_from_path)


def step_from_path(path: Path) -> int:
    match = STEP_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Cannot extract step number from {path.name}")
    return int(match.group(1))


def read_ascii_array(node: ET.Element, path: Path) -> np.ndarray:
    if node.get("format", "ascii") != "ascii":
        raise ValueError(f"Only ASCII VTU arrays are supported: {path}")
    values = np.fromstring(node.text or "", sep=" ", dtype=np.float64)
    if values.size == 0:
        raise ValueError(f"Empty DataArray in {path}")
    return values


def load_snapshot(pvtu_path: Path) -> Snapshot:
    pvtu_root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in pvtu_root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid Piece sources in {pvtu_path}")

    point_chunks: list[np.ndarray] = []
    field_chunks: dict[str, list[np.ndarray]] = {name: [] for name in POINT_FIELDS}
    time_value: float | None = None
    visualization_cells = 0

    for index, source in enumerate(sources):
        shard_path = pvtu_path.parent / str(source)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard_path}")
        root = ET.parse(shard_path).getroot()
        piece = root.find(".//Piece")
        if piece is None:
            raise ValueError(f"No Piece element in {shard_path}")
        visualization_cells += int(piece.get("NumberOfCells", "0"))

        time_node = root.find(".//FieldData/DataArray[@Name='TimeValue']")
        if time_node is not None:
            shard_time = float(read_ascii_array(time_node, shard_path)[0])
            if time_value is None:
                time_value = shard_time
            elif not np.isclose(time_value, shard_time, rtol=0.0, atol=1.0e-13):
                raise ValueError(f"Inconsistent TimeValue in {shard_path}")

        point_node = piece.find("./Points/DataArray")
        if point_node is None:
            raise ValueError(f"No point coordinates in {shard_path}")
        points = read_ascii_array(point_node, shard_path).reshape(-1, 3)
        point_chunks.append(points)

        point_data = piece.find("./PointData")
        if point_data is None:
            raise ValueError(f"No PointData in {shard_path}")
        for name in POINT_FIELDS:
            data_node = point_data.find(f"./DataArray[@Name='{name}']")
            if data_node is None:
                raise ValueError(f"Missing point field '{name}' in {shard_path}")
            values = read_ascii_array(data_node, shard_path)
            if values.size != points.shape[0]:
                raise ValueError(
                    f"Field '{name}' has {values.size} values but "
                    f"{points.shape[0]} points in {shard_path}"
                )
            field_chunks[name].append(values)

        if (index + 1) % 64 == 0 or index + 1 == len(sources):
            print(
                f"  loaded {index + 1:4d}/{len(sources)} MPI shards for "
                f"{pvtu_path.name}",
                flush=True,
            )

    points = np.concatenate(point_chunks)
    fields = {name: np.concatenate(chunks) for name, chunks in field_chunks.items()}
    radius = fields["radius"]
    radial_velocity = np.zeros_like(radius)
    nonzero = radius > 10.0 * np.finfo(np.float64).eps
    radial_velocity[nonzero] = (
        fields["velocity_x"][nonzero] * points[nonzero, 0]
        + fields["velocity_y"][nonzero] * points[nonzero, 1]
        + fields["velocity_z"][nonzero] * points[nonzero, 2]
    ) / radius[nonzero]
    fields["radial_velocity"] = radial_velocity

    return Snapshot(
        step=step_from_path(pvtu_path),
        time=float(time_value if time_value is not None else np.nan),
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        visualization_cells=visualization_cells,
        points=points,
        fields=fields,
    )


def build_plane_slice(
    snapshot: Snapshot,
    plane_name: str,
    normal_axis: int,
    horizontal_axis: int,
    vertical_axis: int,
) -> PlaneSlice:
    axis_names = ("x", "y", "z")
    normal_values = np.unique(np.round(snapshot.points[:, normal_axis], 12))
    coordinate = float(normal_values[np.argmin(np.abs(normal_values))])
    tolerance = 5.0e-11 * max(1.0, abs(coordinate))
    selected = np.abs(snapshot.points[:, normal_axis] - coordinate) <= tolerance
    if not np.any(selected):
        raise ValueError(f"No points found on requested {plane_name} center plane")

    horizontal_samples = np.round(snapshot.points[selected, horizontal_axis], 12)
    vertical_samples = np.round(snapshot.points[selected, vertical_axis], 12)
    horizontal = np.unique(horizontal_samples)
    vertical = np.unique(vertical_samples)
    horizontal_index = np.searchsorted(horizontal, horizontal_samples)
    vertical_index = np.searchsorted(vertical, vertical_samples)
    flat_index = vertical_index * horizontal.size + horizontal_index
    shape = (vertical.size, horizontal.size)
    counts = np.bincount(flat_index, minlength=horizontal.size * vertical.size)
    if np.any(counts == 0):
        raise ValueError(f"DG nodes do not form a complete Cartesian {plane_name} slice")

    grids: dict[str, np.ndarray] = {}
    for name, values in snapshot.fields.items():
        sums = np.bincount(
            flat_index,
            weights=values[selected],
            minlength=horizontal.size * vertical.size,
        )
        grids[name] = (sums / counts).reshape(shape)

    return PlaneSlice(
        name=plane_name,
        coordinate=coordinate,
        horizontal_label=axis_names[horizontal_axis],
        vertical_label=axis_names[vertical_axis],
        horizontal=horizontal,
        vertical=vertical,
        fields=grids,
    )


def radial_shell_statistics(snapshot: Snapshot, bins: int = 260) -> dict[str, np.ndarray]:
    bounds = np.column_stack(
        (np.min(snapshot.points, axis=0), np.max(snapshot.points, axis=0))
    )
    center = np.mean(bounds, axis=1)
    face_radius = float(np.min((bounds[:, 1] - bounds[:, 0]) / 2.0))
    radius = np.linalg.norm(snapshot.points - center, axis=1)
    edges = np.linspace(0.0, face_radius, bins + 1)
    shell = np.searchsorted(edges, radius, side="right") - 1
    valid = (shell >= 0) & (shell < bins)
    shell = shell[valid]
    counts = np.bincount(shell, minlength=bins).astype(np.float64)
    populated = counts > 0.0

    result: dict[str, np.ndarray] = {
        "radius": 0.5 * (edges[:-1] + edges[1:]),
        "count": counts,
        "populated": populated,
    }
    for name in (
        "density",
        "pressure",
        "mach",
        "radial_velocity",
        "shock_indicator_alpha",
        "entropy_measure",
    ):
        samples = snapshot.fields[name][valid]
        sums = np.bincount(shell, weights=samples, minlength=bins)
        sums_sq = np.bincount(shell, weights=samples * samples, minlength=bins)
        mean = np.full(bins, np.nan)
        std = np.full(bins, np.nan)
        mean[populated] = sums[populated] / counts[populated]
        variance = np.zeros(bins)
        variance[populated] = (
            sums_sq[populated] / counts[populated] - mean[populated] ** 2
        )
        std[populated] = np.sqrt(np.maximum(variance[populated], 0.0))
        result[f"{name}_mean"] = mean
        result[f"{name}_std"] = std
    return result


def compact_snapshot(snapshot: Snapshot) -> SnapshotProduct:
    planes = {
        "xy": build_plane_slice(snapshot, "xy", 2, 0, 1),
        "xz": build_plane_slice(snapshot, "xz", 1, 0, 2),
        "yz": build_plane_slice(snapshot, "yz", 0, 1, 2),
    }
    bounds = [
        [float(np.min(snapshot.points[:, axis])), float(np.max(snapshot.points[:, axis]))]
        for axis in range(3)
    ]
    ranges = {
        name: [float(np.nanmin(values)), float(np.nanmax(values))]
        for name, values in snapshot.fields.items()
    }
    return SnapshotProduct(
        step=snapshot.step,
        time=snapshot.time,
        mpi_ranks=snapshot.mpi_ranks,
        visualization_cells=snapshot.visualization_cells,
        point_count=snapshot.points.shape[0],
        bounds=bounds,
        field_ranges=ranges,
        planes=planes,
        radial=radial_shell_statistics(snapshot),
    )


def numerical_schlieren(plane: PlaneSlice) -> np.ndarray:
    density = plane.fields["density"]
    grad_vertical, grad_horizontal = np.gradient(
        density, plane.vertical, plane.horizontal, edge_order=2
    )
    magnitude = np.hypot(grad_horizontal, grad_vertical)
    finite = magnitude[np.isfinite(magnitude)]
    scale = float(np.quantile(finite, 0.995)) if finite.size else 1.0
    if scale <= np.finfo(np.float64).eps:
        return np.zeros_like(magnitude)
    return np.clip(magnitude / scale, 0.0, 1.0)


def field_norm(name: str, arrays: list[np.ndarray]):
    finite_arrays = [array[np.isfinite(array)] for array in arrays]
    finite = np.concatenate([array for array in finite_arrays if array.size])
    value_min = float(np.min(finite))
    value_max = float(np.max(finite))
    if name == "pressure" and value_min > 0.0 and value_max / value_min > 50.0:
        return LogNorm(vmin=value_min, vmax=value_max)
    if name == "radial_velocity" and value_min < 0.0 < value_max:
        limit = max(abs(value_min), abs(value_max))
        return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    if np.isclose(value_min, value_max):
        padding = max(abs(value_min) * 1.0e-6, 1.0e-12)
        value_min -= padding
        value_max += padding
    return Normalize(vmin=value_min, vmax=value_max)


def time_token(time_value: float) -> str:
    token = f"{time_value:.6f}".rstrip("0").rstrip(".")
    return token.replace("-", "m").replace(".", "p") or "0"


def snapshot_title(product: SnapshotProduct, case_label: str) -> str:
    return (
        f"{case_label} | t = {product.time:g} | "
        f"{product.mpi_ranks} MPI ranks"
    )


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def draw_plane_field(
    figure: plt.Figure,
    axis: plt.Axes,
    plane: PlaneSlice,
    values: np.ndarray,
    label: str,
    color_map: str,
    norm,
    add_colorbar: bool = True,
) -> None:
    image = axis.pcolormesh(
        plane.horizontal,
        plane.vertical,
        values,
        shading="auto",
        cmap=color_map,
        norm=norm,
        rasterized=True,
    )
    if add_colorbar:
        colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.88)
        colorbar.set_label(label)
    axis.set_xlabel(plane.horizontal_label)
    axis.set_ylabel(plane.vertical_label)
    axis.set_aspect("equal")
    axis.set_xlim(plane.horizontal[0], plane.horizontal[-1])
    axis.set_ylim(plane.vertical[0], plane.vertical[-1])


def plot_snapshot_field(
    product: SnapshotProduct,
    field: str,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    plane = product.planes["xy"]
    values = plane.fields[field]
    label, color_map = FIELD_STYLE[field]
    figure, axis = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    draw_plane_field(
        figure, axis, plane, values, label, color_map, field_norm(field, [values])
    )
    axis.set_title(
        f"{label} on z = {plane.coordinate:g}\n{snapshot_title(product, case_label)}"
    )
    save_figure(figure, output_path, dpi)


def plot_snapshot_schlieren(
    product: SnapshotProduct,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    plane = product.planes["xy"]
    schlieren = numerical_schlieren(plane)
    figure, axis = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    draw_plane_field(
        figure,
        axis,
        plane,
        schlieren,
        r"$|\nabla\rho|$ / 99.5th percentile",
        "gray_r",
        Normalize(vmin=0.0, vmax=1.0),
    )
    axis.set_title(
        "Numerical schlieren on z = "
        f"{plane.coordinate:g}\n{snapshot_title(product, case_label)}"
    )
    save_figure(figure, output_path, dpi)


def plot_snapshot_overview(
    product: SnapshotProduct,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    plane = product.planes["xy"]
    schlieren = numerical_schlieren(plane)
    panels = (
        ("density", plane.fields["density"]),
        ("pressure", plane.fields["pressure"]),
        ("mach", plane.fields["mach"]),
        ("radial_velocity", plane.fields["radial_velocity"]),
        ("shock_indicator_alpha", plane.fields["shock_indicator_alpha"]),
        ("schlieren", schlieren),
    )
    figure, axes = plt.subplots(
        2, 3, figsize=(15.2, 9.6), constrained_layout=True
    )
    for axis, (name, values) in zip(axes.flat, panels):
        if name == "schlieren":
            label = r"$|\nabla\rho|$ / 99.5th percentile"
            color_map = "gray_r"
            norm = Normalize(vmin=0.0, vmax=1.0)
            title = "Numerical schlieren"
        else:
            label, color_map = FIELD_STYLE[name]
            norm = field_norm(name, [values])
            title = label
        draw_plane_field(figure, axis, plane, values, label, color_map, norm)
        axis.set_title(title)
    figure.suptitle(
        f"Center-plane diagnostics (z = {plane.coordinate:g})\n"
        f"{snapshot_title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def plot_time_comparison(
    products: list[SnapshotProduct],
    field: str,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    arrays = [product.planes["xy"].fields[field] for product in products]
    norm = field_norm(field, arrays)
    label, color_map = FIELD_STYLE[field]
    columns = min(3, len(products))
    rows = int(np.ceil(len(products) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.1 * columns, 4.6 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    for axis, product, values in zip(axes.flat, products, arrays):
        plane = product.planes["xy"]
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            values,
            shading="auto",
            cmap=color_map,
            norm=norm,
            rasterized=True,
        )
        axis.set_title(f"t = {product.time:g}, step = {product.step}")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal")
    for axis in axes.flat[len(products) :]:
        axis.set_visible(False)
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes.flat[: len(products)], shrink=0.86)
        colorbar.set_label(label)
    figure.suptitle(
        f"{case_label}: {label} evolution on z = 0",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def plot_orthogonal_density(
    product: SnapshotProduct,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    arrays = [product.planes[name].fields["density"] for name in ("xy", "xz", "yz")]
    norm = field_norm("density", arrays)
    figure, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), constrained_layout=True)
    image = None
    for axis, plane, values in zip(
        axes, (product.planes[name] for name in ("xy", "xz", "yz")), arrays
    ):
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            values,
            shading="auto",
            cmap="viridis",
            norm=norm,
            rasterized=True,
        )
        normal = ({"x", "y", "z"} - {plane.horizontal_label, plane.vertical_label}).pop()
        axis.set_title(f"{plane.name.upper()} plane ({normal} = {plane.coordinate:g})")
        axis.set_xlabel(plane.horizontal_label)
        axis.set_ylabel(plane.vertical_label)
        axis.set_aspect("equal")
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.84)
        colorbar.set_label(r"Density $\rho$")
    figure.suptitle(
        f"Orthogonal density slices\n{snapshot_title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def symmetrize_axis(coordinate: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radius = np.round(np.abs(coordinate), 12)
    unique_radius = np.unique(radius)
    index = np.searchsorted(unique_radius, radius)
    count = np.bincount(index, minlength=unique_radius.size)
    total = np.bincount(index, weights=values, minlength=unique_radius.size)
    return unique_radius, total / count


def axis_samples(product: SnapshotProduct, field: str):
    xy = product.planes["xy"]
    xz = product.planes["xz"]
    xy_y0 = int(np.argmin(np.abs(xy.vertical)))
    xy_x0 = int(np.argmin(np.abs(xy.horizontal)))
    xz_x0 = int(np.argmin(np.abs(xz.horizontal)))
    return {
        "x axis": symmetrize_axis(xy.horizontal, xy.fields[field][xy_y0, :]),
        "y axis": symmetrize_axis(xy.vertical, xy.fields[field][:, xy_x0]),
        "z axis": symmetrize_axis(xz.vertical, xz.fields[field][:, xz_x0]),
    }


def plot_axis_symmetry(
    product: SnapshotProduct,
    shock_radius: float | None,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    panels = (
        ("density", r"Density $\rho$"),
        ("pressure", r"Pressure $p$"),
        ("radial_velocity", r"Radial velocity $u_r$"),
    )
    colors = ("#0072B2", "#D55E00", "#009E73")
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), constrained_layout=True)
    for axis, (field, label) in zip(axes, panels):
        for color, (direction, (radius, values)) in zip(
            colors, axis_samples(product, field).items()
        ):
            axis.plot(radius, values, color=color, linewidth=1.6, label=direction)
        if shock_radius is not None and np.isfinite(shock_radius):
            axis.axvline(
                shock_radius,
                color="#333333",
                linestyle="--",
                linewidth=1.0,
                label=r"history $R_s$" if field == "density" else None,
            )
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.set_xlim(0.0, min(1.35, product.bounds[0][1]))
        axis.grid(True, alpha=0.25, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"Coordinate-axis symmetry check\n{snapshot_title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def plot_radial_profiles(
    product: SnapshotProduct,
    shock_radius: float | None,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    radial = product.radial
    radius = radial["radius"]
    populated = radial["populated"].astype(bool)
    panels = (
        ("density", r"Density $\rho$"),
        ("pressure", r"Pressure $p$"),
        ("radial_velocity", r"Radial velocity $u_r$"),
        ("mach", r"Mach number $M$"),
        ("shock_indicator_alpha", r"Shock indicator $\alpha$"),
        ("entropy_measure", "Entropy measure"),
    )
    figure, axes = plt.subplots(
        2, 3, figsize=(15.0, 8.5), constrained_layout=True
    )
    for axis, (field, label) in zip(axes.flat, panels):
        mean = radial[f"{field}_mean"]
        std = radial[f"{field}_std"]
        axis.plot(radius[populated], mean[populated], color="#005F73", linewidth=1.7)
        axis.fill_between(
            radius[populated],
            mean[populated] - std[populated],
            mean[populated] + std[populated],
            color="#94D2BD",
            alpha=0.42,
            linewidth=0.0,
            label=r"shell mean $\pm$ 1 std",
        )
        if shock_radius is not None and np.isfinite(shock_radius):
            axis.axvline(shock_radius, color="#BB3E03", linestyle="--", linewidth=1.1)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.set_xlim(0.0, min(1.35, product.bounds[0][1]))
        axis.grid(True, alpha=0.25, linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"Nodal spherical-shell statistics\n{snapshot_title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def load_history(input_dir: Path) -> tuple[Path | None, np.ndarray | None]:
    candidates = sorted(input_dir.rglob("sedov_blast_wave_3d_mpi_history.csv"))
    if not candidates:
        return None, None
    if len(candidates) > 1:
        raise ValueError(f"More than one Sedov history file found below {input_dir}")
    history = np.genfromtxt(candidates[0], delimiter=",", names=True)
    return candidates[0], np.atleast_1d(history)


def late_shock_exponent(history: np.ndarray | None) -> float | None:
    if history is None or history.size < 4:
        return None
    time = history["time"]
    radius = history["shock_radius"]
    valid = (
        np.isfinite(time)
        & np.isfinite(radius)
        & (time > 0.35 * np.nanmax(time))
        & (radius > 0.0)
    )
    if np.count_nonzero(valid) < 3:
        return None
    exponent, _ = np.polyfit(np.log(time[valid]), np.log(radius[valid]), 1)
    return float(exponent)


def plot_flow_history(
    history: np.ndarray,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(12.2, 8.4), constrained_layout=True
    )

    axes[0, 0].plot(time, history["shock_radius"], color="#005F73", linewidth=1.8)
    positive = time > 0.0
    if np.any(positive):
        final_time = float(time[-1])
        final_radius = float(history["shock_radius"][-1])
        theory = final_radius * (time[positive] / final_time) ** 0.4
        axes[0, 0].plot(
            time[positive], theory, "--", color="#BB3E03", linewidth=1.3,
            label=r"$R_s\propto t^{2/5}$ anchored at final time",
        )
        exponent = late_shock_exponent(history)
        if exponent is not None:
            axes[0, 0].text(
                0.04,
                0.92,
                f"late-time fitted exponent = {exponent:.4f}",
                transform=axes[0, 0].transAxes,
                va="top",
                fontsize=9,
            )
    axes[0, 0].set_ylabel(r"Shock radius $R_s$")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")

    axes[0, 1].plot(time, history["minimum_density"], label=r"$\rho_{min}$")
    axes[0, 1].plot(time, history["maximum_density"], label=r"$\rho_{max}$")
    axes[0, 1].set_ylabel("Density extrema")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].semilogy(time, history["minimum_pressure"], label=r"$p_{min}$")
    axes[1, 0].semilogy(time, history["maximum_pressure"], label=r"$p_{max}$")
    axes[1, 0].set_ylabel("Pressure extrema")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(time, history["maximum_mach"], color="#CA6702", label=r"$M_{max}$")
    axes[1, 1].plot(
        time,
        history["maximum_velocity"],
        color="#0A9396",
        label=r"$|u|_{max}$",
    )
    axes[1, 1].set_ylabel("Maximum value")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
    figure.suptitle(
        f"{case_label}: flow and shock history",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def plot_sensor_history(
    history: np.ndarray,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)
    axes[0].plot(time, history["alpha_max"], label=r"$\alpha_{max}$", color="#9B2226")
    axes[0].plot(time, history["alpha_mean"], label=r"$\alpha_{mean}$", color="#0A9396")
    axes[0].plot(time, history["alpha_min"], label=r"$\alpha_{min}$", color="#005F73")
    axes[0].set_ylabel(r"Shock indicator $\alpha$")
    axes[0].legend(frameon=False)

    axes[1].plot(
        time,
        100.0 * history["troubled_fraction"],
        color="#CA6702",
        linewidth=1.7,
    )
    axes[1].set_ylabel("Troubled elements (%)")
    for axis in axes:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
    figure.suptitle(
        f"{case_label}: shock sensor history",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def relative_change(values: np.ndarray) -> np.ndarray:
    scale = max(abs(float(values[0])), np.finfo(np.float64).eps)
    return (values - values[0]) / scale


def plot_conservation_history(
    history: np.ndarray,
    output_path: Path,
    case_label: str,
    dpi: int,
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(12.2, 8.2), constrained_layout=True
    )
    axes[0, 0].plot(time, relative_change(history["total_mass"]), color="#005F73")
    axes[0, 0].set_ylabel(r"$(m-m_0)/m_0$")
    axes[0, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    axes[0, 1].plot(time, relative_change(history["total_energy"]), color="#BB3E03")
    axes[0, 1].set_ylabel(r"$(E-E_0)/E_0$")
    axes[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    momentum_scale = max(abs(float(history["total_mass"][0])), 1.0)
    for name, label, color in (
        ("total_momentum_x", r"$P_x/m_0$", "#0072B2"),
        ("total_momentum_y", r"$P_y/m_0$", "#D55E00"),
        ("total_momentum_z", r"$P_z/m_0$", "#009E73"),
    ):
        axes[1, 0].plot(time, history[name] / momentum_scale, label=label, color=color)
    axes[1, 0].set_ylabel("Normalized total momentum")
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].plot(time, history["dt"], color="#6A4C93")
    axes[1, 1].set_ylabel(r"Time step $\Delta t$")
    axes[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for axis in axes.flat:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
    figure.suptitle(
        f"{case_label}: conservation and time-step history",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, output_path, dpi)


def shock_radius_at_time(history: np.ndarray | None, time_value: float) -> float | None:
    if history is None or history.size == 0:
        return None
    index = int(np.argmin(np.abs(history["time"] - time_value)))
    return float(history["shock_radius"][index])


def build_summary(
    input_dir: Path,
    output_dir: Path,
    history_path: Path | None,
    history: np.ndarray | None,
    products: list[SnapshotProduct],
    generated_files: list[Path],
) -> dict:
    summary: dict = {
        "case": "3D Sedov blast wave MPI",
        "input_directory": str(input_dir.resolve()),
        "output_directory": str(output_dir.resolve()),
        "snapshot_count": len(products),
        "snapshots": [],
        "generated_png_files": [str(path.resolve()) for path in generated_files],
    }
    for product in products:
        summary["snapshots"].append(
            {
                "step": product.step,
                "time": product.time,
                "mpi_ranks": product.mpi_ranks,
                "point_samples": product.point_count,
                "visualization_cells": product.visualization_cells,
                "bounds": product.bounds,
                "field_ranges": product.field_ranges,
                "center_plane_shapes": {
                    name: list(plane.fields["density"].shape)
                    for name, plane in product.planes.items()
                },
            }
        )
    if history is not None:
        initial_mass = float(history["total_mass"][0])
        initial_energy = float(history["total_energy"][0])
        summary["history"] = {
            "path": str(history_path.resolve()) if history_path else None,
            "rows": int(history.size),
            "final_step": int(history["step"][-1]),
            "final_time": float(history["time"][-1]),
            "wall_time_seconds": float(history["wall_time_seconds"][-1]),
            "final_shock_radius": float(history["shock_radius"][-1]),
            "late_time_shock_radius_exponent": late_shock_exponent(history),
            "final_maximum_mach": float(history["maximum_mach"][-1]),
            "final_troubled_fraction": float(history["troubled_fraction"][-1]),
            "relative_mass_drift": float(
                (history["total_mass"][-1] - initial_mass) / initial_mass
            ),
            "relative_energy_drift": float(
                (history["total_energy"][-1] - initial_energy) / initial_energy
            ),
            "final_total_momentum": [
                float(history[name][-1])
                for name in (
                    "total_momentum_x",
                    "total_momentum_y",
                    "total_momentum_z",
                )
            ],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot distributed 3D Euler Sedov blast-wave output."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Job directory containing PVTU/VTU output and the history CSV.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tag", default="sedov_blast_wave_mpi", help="Prefix used for output files."
    )
    parser.add_argument(
        "--case-label", default="3D Sedov blast wave", help="Figure title label."
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    configure_plot_style()
    snapshots = discover_snapshots(args.input_dir)
    history_path, history = load_history(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    products: list[SnapshotProduct] = []
    generated_files: list[Path] = []
    for pvtu_path in snapshots:
        print(f"Reading {pvtu_path}", flush=True)
        snapshot = load_snapshot(pvtu_path)
        product = compact_snapshot(snapshot)
        products.append(product)
        stem = (
            f"{args.tag}_step{product.step:08d}_t{time_token(product.time)}"
        )

        for field in (
            "density",
            "pressure",
            "mach",
            "shock_indicator_alpha",
            "entropy_measure",
        ):
            path = args.output_dir / f"{stem}_{field}_xy.png"
            plot_snapshot_field(product, field, path, args.case_label, args.dpi)
            generated_files.append(path)
        path = args.output_dir / f"{stem}_numerical_schlieren_xy.png"
        plot_snapshot_schlieren(product, path, args.case_label, args.dpi)
        generated_files.append(path)
        path = args.output_dir / f"{stem}_center_plane_overview.png"
        plot_snapshot_overview(product, path, args.case_label, args.dpi)
        generated_files.append(path)

        del snapshot
        gc.collect()

    for field in ("density", "pressure", "mach"):
        path = args.output_dir / f"{args.tag}_{field}_evolution_xy.png"
        plot_time_comparison(products, field, path, args.case_label, args.dpi)
        generated_files.append(path)

    final = products[-1]
    final_shock_radius = shock_radius_at_time(history, final.time)
    path = args.output_dir / f"{args.tag}_final_orthogonal_density_slices.png"
    plot_orthogonal_density(final, path, args.case_label, args.dpi)
    generated_files.append(path)
    path = args.output_dir / f"{args.tag}_final_coordinate_axis_symmetry.png"
    plot_axis_symmetry(
        final, final_shock_radius, path, args.case_label, args.dpi
    )
    generated_files.append(path)
    path = args.output_dir / f"{args.tag}_final_radial_profiles.png"
    plot_radial_profiles(
        final, final_shock_radius, path, args.case_label, args.dpi
    )
    generated_files.append(path)

    if history is not None:
        path = args.output_dir / f"{args.tag}_flow_history.png"
        plot_flow_history(history, path, args.case_label, args.dpi)
        generated_files.append(path)
        path = args.output_dir / f"{args.tag}_shock_sensor_history.png"
        plot_sensor_history(history, path, args.case_label, args.dpi)
        generated_files.append(path)
        path = args.output_dir / f"{args.tag}_conservation_history.png"
        plot_conservation_history(history, path, args.case_label, args.dpi)
        generated_files.append(path)

    summary = build_summary(
        args.input_dir,
        args.output_dir,
        history_path,
        history,
        products,
        generated_files,
    )
    summary_path = args.output_dir / f"{args.tag}_plot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(generated_files)} PNG files and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
