#!/usr/bin/env python3

"""Memory-bounded post-processing for the 64^3 MPI Sedov blast-wave run.

This batch writes 1024 ASCII VTU shards per snapshot. The script processes one
shard at a time and retains only center-plane samples, radial shell statistics,
and global extrema. It therefore avoids assembling the full 3D point cloud.
"""

from __future__ import annotations

import argparse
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


INPUT_FIELDS = (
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
DERIVED_FIELDS = ("radial_velocity",)
ALL_FIELDS = INPUT_FIELDS + DERIVED_FIELDS

FIELD_STYLE = {
    "density": (r"Density $\rho$", "viridis"),
    "pressure": (r"Pressure $p$ (log scale)", "magma"),
    "mach": (r"Mach number $M$", "turbo"),
    "shock_indicator_alpha": (r"Shock indicator $\alpha$", "cividis"),
    "entropy_measure": ("Entropy measure", "plasma"),
    "radial_velocity": (r"Radial velocity $u_r$", "RdBu_r"),
}

PLANE_DEFINITIONS = {
    "xy": (2, 0, 1),
    "xz": (1, 0, 2),
    "yz": (0, 1, 2),
}
AXIS_NAMES = ("x", "y", "z")
STEP_PATTERN = re.compile(r"step_(\d+)\.pvtu$")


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
    point_count: int
    visualization_cells: int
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
            "font.size": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
        }
    )


def step_from_path(path: Path) -> int:
    match = STEP_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Cannot extract step number from {path.name}")
    return int(match.group(1))


def discover_snapshots(input_dir: Path) -> list[Path]:
    paths = sorted(
        input_dir.rglob("sedov_blast_wave_3d_step_*.pvtu"), key=step_from_path
    )
    if not paths:
        raise FileNotFoundError(f"No Sedov PVTU snapshots found below {input_dir}")
    parents = {path.parent for path in paths}
    if len(parents) != 1:
        raise ValueError("Pass a single Sedov job directory as --input-dir")
    return paths


def read_ascii_array(node: ET.Element, path: Path) -> np.ndarray:
    if node.get("format", "ascii") != "ascii":
        raise ValueError(f"Only ASCII VTK arrays are supported: {path}")
    values = np.fromstring(node.text or "", sep=" ", dtype=np.float64)
    if values.size == 0:
        raise ValueError(f"Empty VTK DataArray in {path}")
    return values


def new_plane_buffers() -> dict:
    return {
        name: {
            "horizontal": [],
            "vertical": [],
            "fields": {field: [] for field in ALL_FIELDS},
        }
        for name in PLANE_DEFINITIONS
    }


def accumulate_plane_samples(
    buffers: dict,
    points: np.ndarray,
    fields: dict[str, np.ndarray],
    center: float,
) -> None:
    tolerance = 5.0e-11 * max(1.0, abs(center))
    for name, (normal_axis, horizontal_axis, vertical_axis) in PLANE_DEFINITIONS.items():
        selected = np.abs(points[:, normal_axis] - center) <= tolerance
        if not np.any(selected):
            continue
        buffer = buffers[name]
        buffer["horizontal"].append(points[selected, horizontal_axis])
        buffer["vertical"].append(points[selected, vertical_axis])
        for field in ALL_FIELDS:
            buffer["fields"][field].append(fields[field][selected])


def finalize_plane(name: str, buffer: dict, center: float) -> PlaneSlice:
    if not buffer["horizontal"]:
        raise ValueError(f"No samples found for the {name} center plane")
    horizontal_samples = np.round(np.concatenate(buffer["horizontal"]), 12)
    vertical_samples = np.round(np.concatenate(buffer["vertical"]), 12)
    horizontal = np.unique(horizontal_samples)
    vertical = np.unique(vertical_samples)
    horizontal_index = np.searchsorted(horizontal, horizontal_samples)
    vertical_index = np.searchsorted(vertical, vertical_samples)
    flat_index = vertical_index * horizontal.size + horizontal_index
    cell_count = horizontal.size * vertical.size
    counts = np.bincount(flat_index, minlength=cell_count)
    if np.any(counts == 0):
        raise ValueError(f"Incomplete Cartesian center plane for {name}")

    grids: dict[str, np.ndarray] = {}
    for field in ALL_FIELDS:
        samples = np.concatenate(buffer["fields"][field])
        total = np.bincount(flat_index, weights=samples, minlength=cell_count)
        grids[field] = (total / counts).reshape(vertical.size, horizontal.size)

    normal_axis, horizontal_axis, vertical_axis = PLANE_DEFINITIONS[name]
    del normal_axis
    return PlaneSlice(
        name=name,
        coordinate=center,
        horizontal_label=AXIS_NAMES[horizontal_axis],
        vertical_label=AXIS_NAMES[vertical_axis],
        horizontal=horizontal,
        vertical=vertical,
        fields=grids,
    )


def aggregate_snapshot(
    pvtu_path: Path,
    center: float,
    radial_limit: float,
    radial_bins: int,
) -> SnapshotProduct:
    pvtu_root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in pvtu_root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid MPI pieces in {pvtu_path}")

    plane_buffers = new_plane_buffers()
    edges = np.linspace(0.0, radial_limit, radial_bins + 1)
    radial_count = np.zeros(radial_bins, dtype=np.float64)
    radial_sum = {field: np.zeros(radial_bins) for field in ALL_FIELDS}
    radial_sum_sq = {field: np.zeros(radial_bins) for field in ALL_FIELDS}
    field_min = {field: np.inf for field in ALL_FIELDS}
    field_max = {field: -np.inf for field in ALL_FIELDS}
    bounds_min = np.full(3, np.inf)
    bounds_max = np.full(3, -np.inf)
    point_count = 0
    visualization_cells = 0
    time_value: float | None = None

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
        point_data = piece.find("./PointData")
        if point_node is None or point_data is None:
            raise ValueError(f"Incomplete point data in {shard_path}")
        points = read_ascii_array(point_node, shard_path).reshape(-1, 3)
        fields: dict[str, np.ndarray] = {}
        for field in INPUT_FIELDS:
            data_node = point_data.find(f"./DataArray[@Name='{field}']")
            if data_node is None:
                raise ValueError(f"Missing field '{field}' in {shard_path}")
            values = read_ascii_array(data_node, shard_path)
            if values.size != points.shape[0]:
                raise ValueError(f"Field size mismatch for '{field}' in {shard_path}")
            fields[field] = values

        radius = fields["radius"]
        radial_velocity = np.zeros_like(radius)
        nonzero = radius > 10.0 * np.finfo(np.float64).eps
        radial_velocity[nonzero] = (
            fields["velocity_x"][nonzero] * points[nonzero, 0]
            + fields["velocity_y"][nonzero] * points[nonzero, 1]
            + fields["velocity_z"][nonzero] * points[nonzero, 2]
        ) / radius[nonzero]
        fields["radial_velocity"] = radial_velocity

        point_count += points.shape[0]
        bounds_min = np.minimum(bounds_min, np.min(points, axis=0))
        bounds_max = np.maximum(bounds_max, np.max(points, axis=0))
        for field in ALL_FIELDS:
            field_min[field] = min(field_min[field], float(np.nanmin(fields[field])))
            field_max[field] = max(field_max[field], float(np.nanmax(fields[field])))

        valid = np.isfinite(radius) & (radius >= 0.0) & (radius <= radial_limit)
        shell = np.searchsorted(edges, radius[valid], side="right") - 1
        shell = np.clip(shell, 0, radial_bins - 1)
        radial_count += np.bincount(shell, minlength=radial_bins)
        for field in ALL_FIELDS:
            samples = fields[field][valid]
            radial_sum[field] += np.bincount(
                shell, weights=samples, minlength=radial_bins
            )
            radial_sum_sq[field] += np.bincount(
                shell, weights=samples * samples, minlength=radial_bins
            )

        accumulate_plane_samples(plane_buffers, points, fields, center)
        if (index + 1) % 64 == 0 or index + 1 == len(sources):
            print(
                f"  streamed {index + 1:4d}/{len(sources)} MPI shards for "
                f"{pvtu_path.name}",
                flush=True,
            )

    populated = radial_count > 0.0
    radial: dict[str, np.ndarray] = {
        "radius": 0.5 * (edges[:-1] + edges[1:]),
        "count": radial_count,
        "populated": populated,
    }
    for field in ALL_FIELDS:
        mean = np.full(radial_bins, np.nan)
        std = np.full(radial_bins, np.nan)
        mean[populated] = radial_sum[field][populated] / radial_count[populated]
        variance = np.zeros(radial_bins)
        variance[populated] = (
            radial_sum_sq[field][populated] / radial_count[populated]
            - mean[populated] ** 2
        )
        std[populated] = np.sqrt(np.maximum(variance[populated], 0.0))
        radial[f"{field}_mean"] = mean
        radial[f"{field}_std"] = std

    planes = {
        name: finalize_plane(name, buffer, center)
        for name, buffer in plane_buffers.items()
    }
    return SnapshotProduct(
        step=step_from_path(pvtu_path),
        time=float(time_value if time_value is not None else np.nan),
        mpi_ranks=len(sources),
        point_count=point_count,
        visualization_cells=visualization_cells,
        bounds=[
            [float(bounds_min[axis]), float(bounds_max[axis])] for axis in range(3)
        ],
        field_ranges={
            field: [field_min[field], field_max[field]] for field in ALL_FIELDS
        },
        planes=planes,
        radial=radial,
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


def field_norm(field: str, arrays: list[np.ndarray]):
    finite = np.concatenate(
        [array[np.isfinite(array)] for array in arrays if np.any(np.isfinite(array))]
    )
    value_min = float(np.min(finite))
    value_max = float(np.max(finite))
    if field == "pressure" and value_min > 0.0 and value_max / value_min > 50.0:
        return LogNorm(vmin=value_min, vmax=value_max)
    if field == "radial_velocity" and value_min < 0.0 < value_max:
        limit = max(abs(value_min), abs(value_max))
        return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    if np.isclose(value_min, value_max):
        padding = max(abs(value_min) * 1.0e-6, 1.0e-12)
        value_min -= padding
        value_max += padding
    return Normalize(vmin=value_min, vmax=value_max)


def time_token(value: float) -> str:
    token = f"{value:.6f}".rstrip("0").rstrip(".")
    return token.replace("-", "m").replace(".", "p") or "0"


def title(product: SnapshotProduct, case_label: str) -> str:
    return f"{case_label} | t = {product.time:g} | {product.mpi_ranks} MPI ranks"


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def draw_field(
    figure: plt.Figure,
    axis: plt.Axes,
    plane: PlaneSlice,
    values: np.ndarray,
    label: str,
    color_map: str,
    norm,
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
    path: Path,
    case_label: str,
    dpi: int,
) -> None:
    plane = product.planes["xy"]
    values = plane.fields[field]
    label, color_map = FIELD_STYLE[field]
    figure, axis = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    draw_field(
        figure, axis, plane, values, label, color_map, field_norm(field, [values])
    )
    axis.set_title(f"{label} on z = {plane.coordinate:g}\n{title(product, case_label)}")
    save_figure(figure, path, dpi)


def plot_snapshot_schlieren(
    product: SnapshotProduct, path: Path, case_label: str, dpi: int
) -> None:
    plane = product.planes["xy"]
    values = numerical_schlieren(plane)
    figure, axis = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    draw_field(
        figure,
        axis,
        plane,
        values,
        r"$|\nabla\rho|$ / 99.5th percentile",
        "gray_r",
        Normalize(vmin=0.0, vmax=1.0),
    )
    axis.set_title(
        f"Numerical schlieren on z = {plane.coordinate:g}\n{title(product, case_label)}"
    )
    save_figure(figure, path, dpi)


def plot_overview(
    product: SnapshotProduct, path: Path, case_label: str, dpi: int
) -> None:
    plane = product.planes["xy"]
    panels = (
        ("density", plane.fields["density"]),
        ("pressure", plane.fields["pressure"]),
        ("mach", plane.fields["mach"]),
        ("radial_velocity", plane.fields["radial_velocity"]),
        ("shock_indicator_alpha", plane.fields["shock_indicator_alpha"]),
        ("schlieren", numerical_schlieren(plane)),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15.2, 9.6), constrained_layout=True)
    for axis, (field, values) in zip(axes.flat, panels):
        if field == "schlieren":
            label = r"$|\nabla\rho|$ / 99.5th percentile"
            color_map = "gray_r"
            norm = Normalize(vmin=0.0, vmax=1.0)
            panel_title = "Numerical schlieren"
        else:
            label, color_map = FIELD_STYLE[field]
            norm = field_norm(field, [values])
            panel_title = label
        draw_field(figure, axis, plane, values, label, color_map, norm)
        axis.set_title(panel_title)
    figure.suptitle(
        f"Center-plane diagnostics (z = {plane.coordinate:g})\n"
        f"{title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, path, dpi)


def plot_evolution(
    products: list[SnapshotProduct],
    field: str,
    path: Path,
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
    save_figure(figure, path, dpi)


def plot_orthogonal_density(
    product: SnapshotProduct, path: Path, case_label: str, dpi: int
) -> None:
    names = ("xy", "xz", "yz")
    arrays = [product.planes[name].fields["density"] for name in names]
    norm = field_norm("density", arrays)
    figure, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), constrained_layout=True)
    image = None
    for axis, name, values in zip(axes, names, arrays):
        plane = product.planes[name]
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
        axis.set_title(f"{name.upper()} plane ({normal} = {plane.coordinate:g})")
        axis.set_xlabel(plane.horizontal_label)
        axis.set_ylabel(plane.vertical_label)
        axis.set_aspect("equal")
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.84)
        colorbar.set_label(r"Density $\rho$")
    figure.suptitle(
        f"Orthogonal density slices\n{title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, path, dpi)


def symmetrize_axis(coordinate: np.ndarray, values: np.ndarray):
    radius = np.round(np.abs(coordinate), 12)
    unique_radius = np.unique(radius)
    index = np.searchsorted(unique_radius, radius)
    count = np.bincount(index, minlength=unique_radius.size)
    total = np.bincount(index, weights=values, minlength=unique_radius.size)
    return unique_radius, total / count


def axis_samples(product: SnapshotProduct, field: str) -> dict:
    xy = product.planes["xy"]
    xz = product.planes["xz"]
    y0 = int(np.argmin(np.abs(xy.vertical)))
    x0_xy = int(np.argmin(np.abs(xy.horizontal)))
    x0_xz = int(np.argmin(np.abs(xz.horizontal)))
    return {
        "x axis": symmetrize_axis(xy.horizontal, xy.fields[field][y0, :]),
        "y axis": symmetrize_axis(xy.vertical, xy.fields[field][:, x0_xy]),
        "z axis": symmetrize_axis(xz.vertical, xz.fields[field][:, x0_xz]),
    }


def plot_axis_symmetry(
    product: SnapshotProduct,
    shock_radius: float | None,
    path: Path,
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
            axis.plot(radius, values, color=color, linewidth=1.5, label=direction)
        if shock_radius is not None:
            axis.axvline(shock_radius, color="#333333", linestyle="--", linewidth=1.0)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.set_xlim(0.0, 1.35)
        axis.grid(True, alpha=0.25, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"Coordinate-axis symmetry check\n{title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, path, dpi)


def plot_radial_profiles(
    product: SnapshotProduct,
    shock_radius: float | None,
    path: Path,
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
    figure, axes = plt.subplots(2, 3, figsize=(15.0, 8.5), constrained_layout=True)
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
        if shock_radius is not None:
            axis.axvline(shock_radius, color="#BB3E03", linestyle="--", linewidth=1.1)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.set_xlim(0.0, 1.35)
        axis.grid(True, alpha=0.25, linewidth=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        f"Nodal spherical-shell statistics\n{title(product, case_label)}",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, path, dpi)


def load_history(input_dir: Path):
    paths = sorted(input_dir.rglob("sedov_blast_wave_3d_mpi_history.csv"))
    if not paths:
        return None, None
    if len(paths) != 1:
        raise ValueError("Pass a job directory containing one history CSV")
    return paths[0], np.atleast_1d(np.genfromtxt(paths[0], delimiter=",", names=True))


def late_shock_exponent(history: np.ndarray | None) -> float | None:
    if history is None or history.size < 4:
        return None
    time = history["time"]
    radius = history["shock_radius"]
    valid = (time > 0.35 * np.max(time)) & (radius > 0.0)
    if np.count_nonzero(valid) < 3:
        return None
    exponent, _ = np.polyfit(np.log(time[valid]), np.log(radius[valid]), 1)
    return float(exponent)


def plot_flow_history(
    history: np.ndarray, path: Path, case_label: str, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    axes[0, 0].plot(time, history["shock_radius"], color="#005F73", linewidth=1.8)
    positive = time > 0.0
    if np.any(positive):
        theory = history["shock_radius"][-1] * (time[positive] / time[-1]) ** 0.4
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
    axes[1, 1].plot(time, history["maximum_mach"], label=r"$M_{max}$")
    axes[1, 1].plot(time, history["maximum_velocity"], label=r"$|u|_{max}$")
    axes[1, 1].set_ylabel("Maximum value")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
    figure.suptitle(
        f"{case_label}: flow and shock history", fontsize=15, fontweight="semibold"
    )
    save_figure(figure, path, dpi)


def plot_sensor_history(
    history: np.ndarray, path: Path, case_label: str, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)
    axes[0].plot(time, history["alpha_max"], label=r"$\alpha_{max}$")
    axes[0].plot(time, history["alpha_mean"], label=r"$\alpha_{mean}$")
    axes[0].plot(time, history["alpha_min"], label=r"$\alpha_{min}$")
    axes[0].set_ylabel(r"Shock indicator $\alpha$")
    axes[0].legend(frameon=False)
    axes[1].plot(time, 100.0 * history["troubled_fraction"], color="#CA6702")
    axes[1].set_ylabel("Troubled elements (%)")
    for axis in axes:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
    figure.suptitle(
        f"{case_label}: shock sensor history", fontsize=15, fontweight="semibold"
    )
    save_figure(figure, path, dpi)


def relative_change(values: np.ndarray) -> np.ndarray:
    scale = max(abs(float(values[0])), np.finfo(np.float64).eps)
    return (values - values[0]) / scale


def plot_conservation_history(
    history: np.ndarray, path: Path, case_label: str, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    axes[0, 0].plot(time, relative_change(history["total_mass"]))
    axes[0, 0].set_ylabel(r"$(m-m_0)/m_0$")
    axes[0, 1].plot(time, relative_change(history["total_energy"]), color="#BB3E03")
    axes[0, 1].set_ylabel(r"$(E-E_0)/E_0$")
    momentum_scale = max(abs(float(history["total_mass"][0])), 1.0)
    for field, label in (
        ("total_momentum_x", r"$P_x/m_0$"),
        ("total_momentum_y", r"$P_y/m_0$"),
        ("total_momentum_z", r"$P_z/m_0$"),
    ):
        axes[1, 0].plot(time, history[field] / momentum_scale, label=label)
    axes[1, 0].set_ylabel("Normalized total momentum")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].plot(time, history["dt"], color="#6A4C93")
    axes[1, 1].set_ylabel(r"Time step $\Delta t$")
    for axis in axes.flat:
        axis.set_xlabel("Time")
        axis.grid(True, alpha=0.25, linewidth=0.6)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    figure.suptitle(
        f"{case_label}: conservation and time-step history",
        fontsize=15,
        fontweight="semibold",
    )
    save_figure(figure, path, dpi)


def shock_radius_at_time(history: np.ndarray | None, value: float) -> float | None:
    if history is None or history.size == 0:
        return None
    index = int(np.argmin(np.abs(history["time"] - value)))
    return float(history["shock_radius"][index])


def write_summary(
    path: Path,
    input_dir: Path,
    output_dir: Path,
    history_path: Path | None,
    history: np.ndarray | None,
    products: list[SnapshotProduct],
    figures: list[Path],
) -> None:
    summary: dict = {
        "case": "3D Sedov blast wave MPI batch002",
        "processing": "streaming VTU aggregation",
        "input_directory": str(input_dir.resolve()),
        "output_directory": str(output_dir.resolve()),
        "generated_png_files": [str(item.resolve()) for item in figures],
        "snapshots": [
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
            for product in products
        ],
    }
    if history is not None:
        mass0 = float(history["total_mass"][0])
        energy0 = float(history["total_energy"][0])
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
                (history["total_mass"][-1] - mass0) / mass0
            ),
            "relative_energy_drift": float(
                (history["total_energy"][-1] - energy0) / energy0
            ),
            "final_total_momentum": [
                float(history[field][-1])
                for field in (
                    "total_momentum_x",
                    "total_momentum_y",
                    "total_momentum_z",
                )
            ],
        }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and plot the 64^3 MPI Sedov batch002 output."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tag", default="sedov_blast_wave_mpi_batch002_64x64x64")
    parser.add_argument("--case-label", default="3D Sedov blast wave, 64^3 root mesh")
    parser.add_argument("--center", type=float, default=0.0)
    parser.add_argument("--radial-limit", type=float, default=2.0)
    parser.add_argument("--radial-bins", type=int, default=360)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    configure_plot_style()
    snapshots = discover_snapshots(args.input_dir)
    history_path, history = load_history(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    products: list[SnapshotProduct] = []
    figures: list[Path] = []

    for pvtu_path in snapshots:
        print(f"Reading {pvtu_path}", flush=True)
        product = aggregate_snapshot(
            pvtu_path, args.center, args.radial_limit, args.radial_bins
        )
        products.append(product)
        stem = f"{args.tag}_step{product.step:08d}_t{time_token(product.time)}"
        for field in (
            "density",
            "pressure",
            "mach",
            "shock_indicator_alpha",
            "entropy_measure",
        ):
            path = args.output_dir / f"{stem}_{field}_xy.png"
            plot_snapshot_field(product, field, path, args.case_label, args.dpi)
            figures.append(path)
        path = args.output_dir / f"{stem}_numerical_schlieren_xy.png"
        plot_snapshot_schlieren(product, path, args.case_label, args.dpi)
        figures.append(path)
        path = args.output_dir / f"{stem}_center_plane_overview.png"
        plot_overview(product, path, args.case_label, args.dpi)
        figures.append(path)

    for field in ("density", "pressure", "mach"):
        path = args.output_dir / f"{args.tag}_{field}_evolution_xy.png"
        plot_evolution(products, field, path, args.case_label, args.dpi)
        figures.append(path)

    final = products[-1]
    shock_radius = shock_radius_at_time(history, final.time)
    path = args.output_dir / f"{args.tag}_final_orthogonal_density_slices.png"
    plot_orthogonal_density(final, path, args.case_label, args.dpi)
    figures.append(path)
    path = args.output_dir / f"{args.tag}_final_coordinate_axis_symmetry.png"
    plot_axis_symmetry(final, shock_radius, path, args.case_label, args.dpi)
    figures.append(path)
    path = args.output_dir / f"{args.tag}_final_radial_profiles.png"
    plot_radial_profiles(final, shock_radius, path, args.case_label, args.dpi)
    figures.append(path)

    if history is not None:
        path = args.output_dir / f"{args.tag}_flow_history.png"
        plot_flow_history(history, path, args.case_label, args.dpi)
        figures.append(path)
        path = args.output_dir / f"{args.tag}_shock_sensor_history.png"
        plot_sensor_history(history, path, args.case_label, args.dpi)
        figures.append(path)
        path = args.output_dir / f"{args.tag}_conservation_history.png"
        plot_conservation_history(history, path, args.case_label, args.dpi)
        figures.append(path)

    summary_path = args.output_dir / f"{args.tag}_plot_summary.json"
    write_summary(
        summary_path,
        args.input_dir,
        args.output_dir,
        history_path,
        history,
        products,
        figures,
    )
    print(f"Wrote {len(figures)} PNG files and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
