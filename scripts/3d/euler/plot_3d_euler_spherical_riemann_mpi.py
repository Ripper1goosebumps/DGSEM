#!/usr/bin/env python3

"""Post-process the 3D MPI spherical Riemann problem.

The plotting choices follow Pan and Xu, Journal of Scientific Computing 88:8
(2021), Section 4.3: three-dimensional density views and density/pressure
profiles along y=z=0 at t=0.25. Extra plots quantify axis symmetry, finite-bin
shell scatter, radial and tangential velocities, shock sensing, conservation,
and run history.

The solver's uncompressed appended-raw VTU shards are read directly, so VTK,
PyVista, and meshio are not required.
"""

from __future__ import annotations

import argparse
import csv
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
from matplotlib import cm
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


STEP_PATTERN = re.compile(r"step_(\d+)\.pvtu$")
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
    "radial_velocity",
    "tangential_speed",
)
PLANE_DEFINITIONS = {
    "xy": (2, 0, 1, "x", "y"),
    "xz": (1, 0, 2, "x", "z"),
    "yz": (0, 1, 2, "y", "z"),
}
VTK_DTYPES = {
    "Float32": np.dtype("f4"),
    "Float64": np.dtype("f8"),
    "Int32": np.dtype("i4"),
    "Int64": np.dtype("i8"),
    "UInt8": np.dtype("u1"),
    "UInt32": np.dtype("u4"),
    "UInt64": np.dtype("u8"),
}


@dataclass
class PlaneGrid:
    name: str
    coordinate: float
    horizontal_label: str
    vertical_label: str
    horizontal: np.ndarray
    vertical: np.ndarray
    fields: dict[str, np.ndarray]


@dataclass
class Snapshot:
    step: int
    time: float
    pvtu_path: Path
    mpi_ranks: int
    point_count: int
    cell_count: int
    bounds: list[list[float]]
    field_ranges: dict[str, list[float]]
    planes: dict[str, PlaneGrid]


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#252a30",
            "axes.labelcolor": "#252a30",
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linewidth": 0.55,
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
        raise ValueError(f"Cannot extract a step number from {path.name}")
    return int(match.group(1))


def discover_snapshot(input_dir: Path) -> Path:
    candidates = sorted(
        input_dir.rglob("spherical_riemann_3d_step_*.pvtu"), key=step_from_path
    )
    if not candidates:
        raise FileNotFoundError(
            f"No spherical_riemann_3d_step_*.pvtu below {input_dir}"
        )
    parents = {path.parent for path in candidates}
    if len(parents) != 1:
        locations = "\n".join(f"  - {path}" for path in sorted(parents))
        raise ValueError(
            "More than one spherical-Riemann job was found. Pass one job "
            f"directory as --input-dir:\n{locations}"
        )
    return candidates[-1]


def discover_single(directory: Path, pattern: str) -> Path:
    candidates = sorted(directory.glob(pattern))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '{pattern}' in {directory}, found {len(candidates)}"
        )
    return candidates[0]


def read_data_array(
    node: ET.Element,
    path: Path,
    raw_data: bytes | None,
    appended_base: int | None,
    byte_order: str,
    header_type: str,
) -> np.ndarray:
    vtk_type = node.get("type", "Float64")
    if vtk_type not in VTK_DTYPES:
        raise ValueError(f"Unsupported VTK type '{vtk_type}' in {path}")
    endian = "<" if byte_order == "LittleEndian" else ">"
    dtype = VTK_DTYPES[vtk_type].newbyteorder(endian)
    data_format = node.get("format", "ascii")
    if data_format == "ascii":
        return np.fromstring(node.text or "", sep=" ", dtype=dtype)
    if data_format != "appended" or raw_data is None or appended_base is None:
        raise ValueError(f"Unsupported VTK DataArray format '{data_format}' in {path}")
    offset = int(node.get("offset", "-1"))
    if offset < 0:
        raise ValueError(f"Missing appended-data offset in {path}")
    header_dtype = VTK_DTYPES.get(header_type)
    if header_dtype is None:
        raise ValueError(f"Unsupported VTK header type '{header_type}' in {path}")
    header_dtype = header_dtype.newbyteorder(endian)
    block_start = appended_base + offset
    byte_count = int(
        np.frombuffer(raw_data, dtype=header_dtype, count=1, offset=block_start)[0]
    )
    payload_start = block_start + header_dtype.itemsize
    payload_end = payload_start + byte_count
    if payload_end > len(raw_data) or byte_count % dtype.itemsize != 0:
        raise ValueError(f"Invalid appended-data block in {path}")
    return np.frombuffer(
        raw_data,
        dtype=dtype,
        count=byte_count // dtype.itemsize,
        offset=payload_start,
    )


def read_vtu_shard(
    path: Path, requested_fields: set[str]
) -> tuple[np.ndarray, dict[str, np.ndarray], float | None, int]:
    raw_data = path.read_bytes()
    appended_marker = raw_data.find(b"<AppendedData")
    if appended_marker >= 0:
        tag_end = raw_data.find(b">", appended_marker)
        underscore = raw_data.find(b"_", tag_end)
        if tag_end < 0 or underscore < 0:
            raise ValueError(f"Malformed AppendedData section in {path}")
        root = ET.fromstring(
            (raw_data[:appended_marker] + b"</VTKFile>").decode("ascii")
        )
        appended_base: int | None = underscore + 1
    else:
        root = ET.fromstring(raw_data)
        appended_base = None
    if root.get("compressor"):
        raise ValueError(f"Compressed VTU is not supported: {path}")
    byte_order = root.get("byte_order", "LittleEndian")
    header_type = root.get("header_type", "UInt32")
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"No Piece element in {path}")
    point_node = piece.find("./Points/DataArray")
    if point_node is None:
        raise ValueError(f"No point coordinates in {path}")
    point_values = read_data_array(
        point_node, path, raw_data, appended_base, byte_order, header_type
    )
    points = point_values.reshape(-1, 3)
    point_data = piece.find("./PointData")
    if point_data is None:
        raise ValueError(f"No PointData in {path}")
    fields: dict[str, np.ndarray] = {}
    for node in point_data.findall("./DataArray"):
        name = node.get("Name")
        if name not in requested_fields:
            continue
        values = read_data_array(
            node, path, raw_data, appended_base, byte_order, header_type
        )
        if values.size != points.shape[0]:
            raise ValueError(
                f"Field '{name}' has {values.size} values for "
                f"{points.shape[0]} points in {path}"
            )
        fields[str(name)] = values
    time_node = root.find(".//FieldData/DataArray[@Name='TimeValue']")
    time_value: float | None = None
    if time_node is not None:
        values = read_data_array(
            time_node, path, raw_data, appended_base, byte_order, header_type
        )
        if values.size:
            time_value = float(values[0])
    return points, fields, time_value, int(piece.get("NumberOfCells", "0"))


def finalize_plane(name: str, buffer: dict[str, object]) -> PlaneGrid:
    normal_axis, horizontal_axis, vertical_axis, horizontal_label, vertical_label = (
        PLANE_DEFINITIONS[name]
    )
    del normal_axis, horizontal_axis, vertical_axis
    horizontal_chunks = buffer["horizontal"]
    vertical_chunks = buffer["vertical"]
    field_chunks = buffer["fields"]
    if not horizontal_chunks:
        raise ValueError(f"No samples found on the {name} symmetry plane")
    horizontal_samples = np.round(np.concatenate(horizontal_chunks), 12)
    vertical_samples = np.round(np.concatenate(vertical_chunks), 12)
    horizontal = np.unique(horizontal_samples)
    vertical = np.unique(vertical_samples)
    horizontal_index = np.searchsorted(horizontal, horizontal_samples)
    vertical_index = np.searchsorted(vertical, vertical_samples)
    flat_index = vertical_index * horizontal.size + horizontal_index
    grid_size = horizontal.size * vertical.size
    counts = np.bincount(flat_index, minlength=grid_size)
    if np.any(counts == 0):
        raise ValueError(f"Incomplete Cartesian grid on the {name} plane")
    fields: dict[str, np.ndarray] = {}
    for field, chunks in field_chunks.items():
        samples = np.concatenate(chunks)
        total = np.bincount(flat_index, weights=samples, minlength=grid_size)
        fields[field] = (total / counts).reshape(vertical.size, horizontal.size)
    return PlaneGrid(
        name=name,
        coordinate=0.0,
        horizontal_label=horizontal_label,
        vertical_label=vertical_label,
        horizontal=horizontal,
        vertical=vertical,
        fields=fields,
    )


def aggregate_snapshot(pvtu_path: Path) -> Snapshot:
    pvtu_root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in pvtu_root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid MPI pieces in {pvtu_path}")
    available = {
        str(node.get("Name"))
        for node in pvtu_root.findall(".//PPointData/PDataArray")
        if node.get("Name")
    }
    missing = set(POINT_FIELDS) - available
    if missing:
        raise ValueError(f"Missing PVTU point fields: {', '.join(sorted(missing))}")

    plane_buffers = {
        name: {
            "horizontal": [],
            "vertical": [],
            "fields": {field: [] for field in POINT_FIELDS},
        }
        for name in PLANE_DEFINITIONS
    }
    bounds_min = np.full(3, np.inf)
    bounds_max = np.full(3, -np.inf)
    field_min = {field: np.inf for field in POINT_FIELDS}
    field_max = {field: -np.inf for field in POINT_FIELDS}
    point_count = 0
    cell_count = 0
    time_value: float | None = None

    for shard_index, source in enumerate(sources):
        shard_path = pvtu_path.parent / str(source)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard_path}")
        points, fields, shard_time, shard_cells = read_vtu_shard(
            shard_path, set(POINT_FIELDS)
        )
        for name, (normal_axis, horizontal_axis, vertical_axis, _, _) in (
            PLANE_DEFINITIONS.items()
        ):
            selected = np.isclose(
                points[:, normal_axis], 0.0, rtol=0.0, atol=5.0e-12
            )
            if not np.any(selected):
                continue
            plane_buffers[name]["horizontal"].append(
                points[selected, horizontal_axis].copy()
            )
            plane_buffers[name]["vertical"].append(
                points[selected, vertical_axis].copy()
            )
            for field in POINT_FIELDS:
                plane_buffers[name]["fields"][field].append(
                    fields[field][selected].copy()
                )
        bounds_min = np.minimum(bounds_min, np.min(points, axis=0))
        bounds_max = np.maximum(bounds_max, np.max(points, axis=0))
        for field in POINT_FIELDS:
            field_min[field] = min(field_min[field], float(np.min(fields[field])))
            field_max[field] = max(field_max[field], float(np.max(fields[field])))
        point_count += points.shape[0]
        cell_count += shard_cells
        if shard_time is not None:
            if time_value is None:
                time_value = shard_time
            elif not np.isclose(time_value, shard_time, rtol=0.0, atol=1.0e-13):
                raise ValueError(f"Inconsistent TimeValue in {shard_path}")
        if (shard_index + 1) % 64 == 0 or shard_index + 1 == len(sources):
            print(
                f"  loaded {shard_index + 1:4d}/{len(sources)} MPI shards",
                flush=True,
            )
    if time_value is None:
        raise ValueError(f"No TimeValue in shards referenced by {pvtu_path}")
    return Snapshot(
        step=step_from_path(pvtu_path),
        time=time_value,
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        point_count=point_count,
        cell_count=cell_count,
        bounds=[[float(bounds_min[i]), float(bounds_max[i])] for i in range(3)],
        field_ranges={
            field: [float(field_min[field]), float(field_max[field])]
            for field in POINT_FIELDS
        },
        planes={
            name: finalize_plane(name, plane_buffers[name])
            for name in PLANE_DEFINITIONS
        },
    )


def load_table(path: Path) -> np.ndarray:
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def axis_profiles(snapshot: Snapshot) -> dict[str, dict[str, np.ndarray]]:
    xy = snapshot.planes["xy"]
    xz = snapshot.planes["xz"]
    y_zero = int(np.argmin(np.abs(xy.vertical)))
    x_zero_xy = int(np.argmin(np.abs(xy.horizontal)))
    x_zero_xz = int(np.argmin(np.abs(xz.horizontal)))
    profiles: dict[str, dict[str, np.ndarray]] = {
        "x axis (y=z=0)": {"radius": xy.horizontal.copy()},
        "y axis (x=z=0)": {"radius": xy.vertical.copy()},
        "z axis (x=y=0)": {"radius": xz.vertical.copy()},
    }
    for field in POINT_FIELDS:
        profiles["x axis (y=z=0)"][field] = xy.fields[field][y_zero, :].copy()
        profiles["y axis (x=z=0)"][field] = xy.fields[field][:, x_zero_xy].copy()
        profiles["z axis (x=y=0)"][field] = xz.fields[field][:, x_zero_xz].copy()
    return profiles


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def robust_norm(values: np.ndarray, symmetric: bool = False):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return Normalize(0.0, 1.0)
    if symmetric:
        limit = float(np.quantile(np.abs(finite), 0.995))
        limit = max(limit, np.finfo(np.float64).eps)
        return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if np.isclose(minimum, maximum):
        padding = max(abs(minimum) * 1.0e-6, 1.0e-12)
        minimum -= padding
        maximum += padding
    return Normalize(vmin=minimum, vmax=maximum)


def draw_plane_field(
    figure: plt.Figure,
    axis: plt.Axes,
    plane: PlaneGrid,
    field: str,
    label: str,
    color_map: str,
    norm=None,
    contour_lines: bool = False,
) -> None:
    values = plane.fields[field]
    image = axis.pcolormesh(
        plane.horizontal,
        plane.vertical,
        values,
        shading="auto",
        cmap=color_map,
        norm=norm if norm is not None else robust_norm(values),
        rasterized=True,
    )
    if contour_lines:
        axis.contour(
            plane.horizontal,
            plane.vertical,
            values,
            levels=18,
            colors="#252525",
            linewidths=0.28,
            alpha=0.42,
        )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.86)
    colorbar.set_label(label)
    axis.set_xlabel(plane.horizontal_label)
    axis.set_ylabel(plane.vertical_label)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_aspect("equal")


def plot_center_plane_field(
    snapshot: Snapshot,
    field: str,
    label: str,
    color_map: str,
    output_path: Path,
    dpi: int,
) -> None:
    plane = snapshot.planes["xy"]
    figure, axis = plt.subplots(figsize=(7.8, 6.8), constrained_layout=True)
    draw_plane_field(
        figure,
        axis,
        plane,
        field,
        label,
        color_map,
        contour_lines=field in {"density", "pressure"},
    )
    axis.set_title(
        f"Spherical Riemann {label.lower()} on z=0\n"
        f"t={snapshot.time:g}, fixed-grid DGSEM, {snapshot.mpi_ranks} MPI ranks"
    )
    save_figure(figure, output_path, dpi)


def plot_center_plane_overview(
    snapshot: Snapshot, output_path: Path, dpi: int
) -> None:
    panels = (
        ("density", r"Density $\rho$", "viridis"),
        ("pressure", r"Pressure $p$", "magma"),
        ("mach", "Mach number", "turbo"),
        ("radial_velocity", r"Radial velocity $u_r$", "RdBu_r"),
        ("tangential_speed", r"Tangential speed $|u_t|$", "cividis"),
        ("shock_indicator_alpha", r"Shock indicator $\alpha$", "inferno"),
    )
    plane = snapshot.planes["xy"]
    figure, axes = plt.subplots(
        2, 3, figsize=(15.5, 9.8), constrained_layout=True
    )
    for axis, (field, label, color_map) in zip(axes.flat, panels):
        norm = robust_norm(
            plane.fields[field], symmetric=field == "radial_velocity"
        )
        draw_plane_field(
            figure, axis, plane, field, label, color_map, norm=norm
        )
        axis.set_title(label)
    figure.suptitle(
        f"Spherical Riemann center-plane diagnostics (z=0), t={snapshot.time:g}",
        fontsize=15,
    )
    save_figure(figure, output_path, dpi)


def plot_orthogonal_density(
    snapshot: Snapshot, output_path: Path, dpi: int
) -> None:
    arrays = [snapshot.planes[name].fields["density"] for name in ("xy", "xz", "yz")]
    common = np.concatenate([array.ravel() for array in arrays])
    norm = robust_norm(common)
    figure, axes = plt.subplots(1, 3, figsize=(15.2, 5.1), constrained_layout=True)
    image = None
    for axis, name, values in zip(axes, ("xy", "xz", "yz"), arrays):
        plane = snapshot.planes[name]
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            values,
            shading="auto",
            cmap="viridis",
            norm=norm,
            rasterized=True,
        )
        axis.contour(
            plane.horizontal,
            plane.vertical,
            values,
            levels=16,
            colors="#202020",
            linewidths=0.25,
            alpha=0.38,
        )
        axis.set_title(f"{name.upper()} symmetry plane")
        axis.set_xlabel(plane.horizontal_label)
        axis.set_ylabel(plane.vertical_label)
        axis.set_aspect("equal")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.84)
        colorbar.set_label(r"Density $\rho$")
    figure.suptitle(
        f"Orthogonal density slices at t={snapshot.time:g}", fontsize=15
    )
    save_figure(figure, output_path, dpi)


def plot_three_dimensional_density_planes(
    snapshot: Snapshot, output_path: Path, dpi: int
) -> None:
    values = np.concatenate(
        [snapshot.planes[name].fields["density"].ravel() for name in ("xy", "xz", "yz")]
    )
    norm = robust_norm(values)
    color_map = matplotlib.colormaps["viridis"]
    figure = plt.figure(figsize=(9.2, 8.1), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    for name in ("xy", "xz", "yz"):
        plane = snapshot.planes[name]
        horizontal, vertical = np.meshgrid(plane.horizontal, plane.vertical)
        if name == "xy":
            x, y, z = horizontal, vertical, np.zeros_like(horizontal)
        elif name == "xz":
            x, y, z = horizontal, np.zeros_like(horizontal), vertical
        else:
            x, y, z = np.zeros_like(horizontal), horizontal, vertical
        axis.plot_surface(
            x,
            y,
            z,
            facecolors=color_map(norm(plane.fields["density"])),
            rstride=1,
            cstride=1,
            linewidth=0.0,
            antialiased=False,
            shade=False,
        )
    scalar_map = cm.ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(values)
    colorbar = figure.colorbar(scalar_map, ax=axis, shrink=0.72, pad=0.08)
    colorbar.set_label(r"Density $\rho$")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("z")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_zlim(0.0, 1.0)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    axis.view_init(elev=25.0, azim=38.0)
    axis.set_title(
        "Spherical Riemann density on three symmetry planes\n"
        f"t={snapshot.time:g}; fixed Cartesian mesh"
    )
    save_figure(figure, output_path, dpi)


def numerical_schlieren(plane: PlaneGrid) -> np.ndarray:
    density = plane.fields["density"]
    gradient_vertical, gradient_horizontal = np.gradient(
        density, plane.vertical, plane.horizontal, edge_order=2
    )
    magnitude = np.hypot(gradient_horizontal, gradient_vertical)
    scale = float(np.quantile(magnitude[np.isfinite(magnitude)], 0.995))
    if scale <= np.finfo(np.float64).eps:
        return np.zeros_like(magnitude)
    return np.clip(magnitude / scale, 0.0, 1.0)


def plot_schlieren(snapshot: Snapshot, output_path: Path, dpi: int) -> None:
    plane = snapshot.planes["xy"]
    values = numerical_schlieren(plane)
    figure, axis = plt.subplots(figsize=(7.8, 6.8), constrained_layout=True)
    image = axis.pcolormesh(
        plane.horizontal,
        plane.vertical,
        values,
        shading="auto",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
        rasterized=True,
    )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.86)
    colorbar.set_label(r"normalized $|\nabla\rho|$")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_aspect("equal")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_title(f"Density-gradient numerical schlieren on z=0, t={snapshot.time:g}")
    save_figure(figure, output_path, dpi)


def shell_mask(radial: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(radial["r_weighted_mean"])
        & (radial["r_weighted_mean"] >= 0.0)
        & (radial["r_weighted_mean"] <= 1.0)
        & (radial["shell_quadrature_volume"] > 0.0)
    )


def draw_axis_and_shell_profile(
    axis: plt.Axes,
    profiles: dict[str, dict[str, np.ndarray]],
    radial: np.ndarray,
    field: str,
    shell_mean: str,
    shell_std: str,
    ylabel: str,
    shock_radius: float,
) -> None:
    colors = ("#0072B2", "#D55E00", "#009E73")
    markers = ("o", "s", "^")
    for color, marker, (name, profile) in zip(colors, markers, profiles.items()):
        axis.plot(
            profile["radius"],
            profile[field],
            color=color,
            linewidth=0.9,
            marker=marker,
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.65,
            markevery=2,
            label=name,
            zorder=3,
        )
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    mean = radial[shell_mean][selected]
    standard_deviation = radial[shell_std][selected]
    axis.fill_between(
        radius,
        mean - standard_deviation,
        mean + standard_deviation,
        color="#9E9E9E",
        alpha=0.32,
        linewidth=0.0,
        label=r"shell mean $\pm1\sigma$",
        zorder=1,
    )
    axis.plot(
        radius,
        mean,
        color="#111111",
        linewidth=1.55,
        label="spherical-shell mean",
        zorder=4,
    )
    axis.axvline(
        shock_radius,
        color="#7A5195",
        linestyle="--",
        linewidth=1.05,
        label="shock-radius proxy",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Radius r")
    axis.set_ylabel(ylabel)


def plot_paper_style_profiles(
    snapshot: Snapshot,
    profiles: dict[str, dict[str, np.ndarray]],
    radial: np.ndarray,
    shock_radius: float,
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    draw_axis_and_shell_profile(
        axes[0], profiles, radial, "density", "density_mean", "density_std", r"Density $\rho$", shock_radius
    )
    draw_axis_and_shell_profile(
        axes[1], profiles, radial, "pressure", "pressure_mean", "pressure_std", r"Pressure $p$", shock_radius
    )
    axes[0].legend(frameon=False, fontsize=7.8, ncol=2)
    axes[0].set_title("Density")
    axes[1].set_title("Pressure")
    figure.suptitle(
        "Pan-Xu Section 4.3-style radial profiles\n"
        f"t={snapshot.time:g}; axis traces and shell statistics (no reference curve in run files)",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def plot_single_radial_profile(
    snapshot: Snapshot,
    profiles: dict[str, dict[str, np.ndarray]],
    radial: np.ndarray,
    shock_radius: float,
    field: str,
    shell_mean: str,
    shell_std: str,
    ylabel: str,
    output_path: Path,
    dpi: int,
) -> None:
    figure, axis = plt.subplots(figsize=(8.4, 5.1), constrained_layout=True)
    draw_axis_and_shell_profile(
        axis, profiles, radial, field, shell_mean, shell_std, ylabel, shock_radius
    )
    axis.legend(frameon=False, fontsize=8.2, ncol=2)
    axis.set_title(f"Spherical Riemann {ylabel.lower()} profile at t={snapshot.time:g}")
    save_figure(figure, output_path, dpi)


def plot_radial_diagnostics(
    radial: np.ndarray, shock_radius: float, output_path: Path, dpi: int
) -> None:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    figure, axes = plt.subplots(
        2, 2, figsize=(11.8, 8.2), constrained_layout=True
    )
    mean = radial["radial_velocity_mean"][selected]
    std = radial["radial_velocity_std"][selected]
    axes[0, 0].fill_between(
        radius, mean - std, mean + std, color="#9ecae1", alpha=0.45, linewidth=0.0
    )
    axes[0, 0].plot(radius, mean, color="#0072B2", linewidth=1.5)
    axes[0, 0].set_ylabel(r"Radial velocity $u_r$")

    axes[0, 1].semilogy(
        radius,
        np.maximum(radial["tangential_velocity_rms"][selected], 1.0e-14),
        color="#D55E00",
        linewidth=1.5,
        label=r"RMS $|u_t|$",
    )
    axes[0, 1].semilogy(
        radius,
        np.maximum(radial["radial_velocity_std"][selected], 1.0e-14),
        color="#009E73",
        linewidth=1.2,
        label=r"shell std$(u_r)$",
    )
    axes[0, 1].set_ylabel("Tangential error / shell scatter")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].semilogy(
        radius,
        np.maximum(radial["density_std"][selected], 1.0e-14),
        label=r"std$(\rho)$",
    )
    axes[1, 0].semilogy(
        radius,
        np.maximum(radial["pressure_std"][selected], 1.0e-14),
        label=r"std$(p)$",
    )
    axes[1, 0].set_ylabel("Finite-bin shell standard deviation")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        radius,
        radial["alpha_mean"][selected],
        color="#7A5195",
        linewidth=1.5,
    )
    axes[1, 1].set_ylabel(r"Mean shock indicator $\alpha$")
    for axis in axes.flat:
        axis.axvline(shock_radius, color="#555555", linestyle="--", linewidth=0.9)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Radius r")
    figure.suptitle(
        "Radial flow, tangential error, and finite-bin shell scatter\n"
        "Shell standard deviations also contain within-bin radial variation",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def plot_initial_final_shell_profiles(
    initial: np.ndarray,
    final: np.ndarray,
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    for axis, field, label in (
        (axes[0], "density_mean", r"Density $\rho$"),
        (axes[1], "pressure_mean", r"Pressure $p$"),
    ):
        for table, line_label, color, line_style in (
            (initial, "t=0", "#7A5195", ":"),
            (final, f"t={float(final['time'][0]):g}", "#0072B2", "-"),
        ):
            selected = shell_mask(table)
            axis.plot(
                table["r_weighted_mean"][selected],
                table[field][selected],
                color=color,
                linestyle=line_style,
                linewidth=1.55,
                label=line_label,
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.legend(frameon=False)
    figure.suptitle("Spherical-shell evolution from the initial Riemann data", fontsize=14)
    save_figure(figure, output_path, dpi)


def plot_flow_history(history: np.ndarray, output_path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(11.8, 8.2), constrained_layout=True
    )
    axes[0, 0].plot(time, history["minimum_density"], label=r"$\rho_{min}$")
    axes[0, 0].plot(time, history["maximum_density"], label=r"$\rho_{max}$")
    axes[0, 0].axhline(0.125, color="#666666", linestyle=":", linewidth=0.8)
    axes[0, 0].axhline(1.0, color="#666666", linestyle=":", linewidth=0.8)
    axes[0, 0].set_ylabel("Density extrema")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(time, history["minimum_pressure"], label=r"$p_{min}$")
    axes[0, 1].plot(time, history["maximum_pressure"], label=r"$p_{max}$")
    axes[0, 1].axhline(0.1, color="#666666", linestyle=":", linewidth=0.8)
    axes[0, 1].axhline(1.0, color="#666666", linestyle=":", linewidth=0.8)
    axes[0, 1].set_ylabel("Pressure extrema")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(time, history["maximum_mach"], label="maximum Mach")
    axes[1, 0].plot(time, history["maximum_velocity"], label="maximum speed")
    axes[1, 0].set_ylabel("Maximum flow scale")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        time, history["shock_radius_proxy"], color="#D55E00", linewidth=1.6
    )
    axes[1, 1].axhline(1.0, color="#666666", linestyle=":", linewidth=0.9)
    axes[1, 1].set_ylabel("Shock-radius proxy")
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Spherical Riemann flow history", fontsize=14)
    save_figure(figure, output_path, dpi)


def plot_run_diagnostics(history: np.ndarray, output_path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(11.8, 8.2), constrained_layout=True
    )
    axes[0, 0].semilogy(
        time,
        np.maximum(history["tangential_velocity_rms"], 1.0e-15),
        label=r"RMS $|u_t|$",
    )
    axes[0, 0].semilogy(
        time,
        np.maximum(history["tangential_velocity_max"], 1.0e-15),
        label=r"max $|u_t|$",
    )
    axes[0, 0].set_ylabel("Tangential velocity")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(
        time,
        100.0 * history["troubled_fraction"],
        label="troubled elements",
    )
    axes[0, 1].plot(time, 100.0 * history["alpha_mean"], label=r"mean $\alpha$")
    axes[0, 1].set_ylabel("Fraction / indicator (%)")
    axes[0, 1].legend(frameon=False)

    positive_dt = history["dt"] > 0.0
    axes[1, 0].semilogy(
        time[positive_dt], history["dt"][positive_dt], color="#0072B2"
    )
    axes[1, 0].set_ylabel(r"Accepted $\Delta t$")

    axes[1, 1].plot(
        history["step"], history["wall_time_seconds"], color="#7A5195"
    )
    axes[1, 1].set_ylabel("Wall time (s)")
    axes[1, 1].set_xlabel("Time step")
    for axis in axes.flat[:3]:
        axis.set_xlabel("Time")
    figure.suptitle("Spherical symmetry, shock sensor, and run diagnostics", fontsize=14)
    save_figure(figure, output_path, dpi)


def plot_conservation_history(
    history: np.ndarray, output_path: Path, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), constrained_layout=True)
    axes[0].semilogy(
        time, np.maximum(np.abs(history["mass_change"]), 1.0e-16), label="mass"
    )
    axes[0].semilogy(
        time, np.maximum(np.abs(history["energy_change"]), 1.0e-16), label="energy"
    )
    axes[0].set_ylabel("Absolute global-integral change")
    axes[0].set_xlabel("Time")
    axes[0].legend(frameon=False)

    axes[1].plot(time, history["momentum_x_change"], label=r"$\Delta P_x$")
    axes[1].plot(time, history["momentum_y_change"], "--", label=r"$\Delta P_y$")
    axes[1].plot(time, history["momentum_z_change"], ":", label=r"$\Delta P_z$")
    axes[1].set_ylabel("Octant momentum change")
    axes[1].set_xlabel("Time")
    axes[1].legend(frameon=False)
    figure.suptitle(
        "Conservation and octant-symmetry history\n"
        "Momentum changes reflect pressure force on the three symmetry planes",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def estimate_wave_locations(radial: np.ndarray) -> dict[str, float]:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    density = radial["density_mean"][selected]
    pressure = radial["pressure_mean"][selected]

    def strongest(values: np.ndarray, lower: float, upper: float) -> float:
        gradient = np.abs(np.gradient(values, radius))
        interval = (radius >= lower) & (radius <= upper)
        indices = np.flatnonzero(interval)
        return float(radius[indices[np.argmax(gradient[interval])]])

    return {
        "inward_rarefaction_pressure_gradient_proxy": strongest(pressure, 0.05, 0.45),
        "contact_density_gradient_proxy": strongest(density, 0.5, 0.82),
        "outward_shock_pressure_gradient_proxy": strongest(pressure, 0.82, 0.98),
    }


def axis_symmetry_metrics(
    profiles: dict[str, dict[str, np.ndarray]]
) -> dict[str, dict[str, float]]:
    names = list(profiles)
    reference_radius = profiles[names[0]]["radius"]
    result: dict[str, dict[str, float]] = {}
    for field in ("density", "pressure", "radial_velocity", "mach"):
        values = np.vstack(
            [
                np.interp(reference_radius, profiles[name]["radius"], profiles[name][field])
                for name in names
            ]
        )
        spread = np.max(values, axis=0) - np.min(values, axis=0)
        result[field] = {
            "maximum_three_axis_spread": float(np.max(spread)),
            "rms_three_axis_spread": float(np.sqrt(np.mean(spread * spread))),
        }
    return result


def write_profile_csv(
    path: Path,
    radial: np.ndarray,
    profiles: dict[str, dict[str, np.ndarray]],
) -> None:
    names = list(profiles)
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    headers = [
        "radius",
        "density_shell_mean",
        "density_shell_std",
        "pressure_shell_mean",
        "pressure_shell_std",
        "radial_velocity_shell_mean",
        "radial_velocity_shell_std",
        "tangential_velocity_shell_rms",
        "alpha_shell_mean",
    ]
    for prefix in ("x_axis", "y_axis", "z_axis"):
        headers.extend(
            [f"density_{prefix}", f"pressure_{prefix}", f"radial_velocity_{prefix}"]
        )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for index, value in enumerate(radius):
            row = [
                value,
                radial["density_mean"][selected][index],
                radial["density_std"][selected][index],
                radial["pressure_mean"][selected][index],
                radial["pressure_std"][selected][index],
                radial["radial_velocity_mean"][selected][index],
                radial["radial_velocity_std"][selected][index],
                radial["tangential_velocity_rms"][selected][index],
                radial["alpha_mean"][selected][index],
            ]
            for name in names:
                profile = profiles[name]
                row.extend(
                    [
                        np.interp(value, profile["radius"], profile["density"]),
                        np.interp(value, profile["radius"], profile["pressure"]),
                        np.interp(value, profile["radius"], profile["radial_velocity"]),
                    ]
                )
            writer.writerow([float(item) for item in row])


def build_summary(
    snapshot: Snapshot,
    history_path: Path,
    radial_path: Path,
    history: np.ndarray,
    radial: np.ndarray,
    profiles: dict[str, dict[str, np.ndarray]],
) -> dict[str, object]:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]

    def maximum_with_radius(field: str) -> dict[str, float]:
        values = radial[field][selected]
        index = int(np.nanargmax(np.abs(values)))
        return {"value": float(values[index]), "radius": float(radius[index])}

    final = {name: float(history[name][-1]) for name in history.dtype.names or ()}
    return {
        "case": "3D spherical Riemann problem MPI",
        "reference": {
            "article": (
                "Pan and Xu, An Arbitrary-Lagrangian-Eulerian High-Order "
                "Gas-Kinetic Scheme for Three-Dimensional Computations, "
                "Journal of Scientific Computing 88:8 (2021), Section 4.3"
            ),
            "comparison_note": (
                "The paper plots density and pressure versus radius along y=z=0 "
                "against a one-dimensional spherical Euler reference with geometric "
                "source terms. No such reference curve is present in this run, so no "
                "planar Sod curve is mislabeled as an exact spherical solution."
            ),
        },
        "method_note": "Fixed-grid DGSEM result; the cited paper uses an ALE gas-kinetic scheme.",
        "source_snapshot": str(snapshot.pvtu_path),
        "history_csv": str(history_path),
        "radial_csv": str(radial_path),
        "step": snapshot.step,
        "time": snapshot.time,
        "mpi_ranks": snapshot.mpi_ranks,
        "point_samples": snapshot.point_count,
        "visualization_cells": snapshot.cell_count,
        "bounds": snapshot.bounds,
        "configuration": {
            "mesh": [50, 50, 50],
            "polynomial_degree": 3,
            "gamma": 1.4,
            "initial_radius": 0.5,
            "inner_state": {"density": 1.0, "pressure": 1.0},
            "outer_state": {"density": 0.125, "pressure": 0.1},
        },
        "field_ranges_from_vtk_corner_samples": snapshot.field_ranges,
        "final_history_row": final,
        "wave_location_proxies": estimate_wave_locations(radial),
        "axis_symmetry": axis_symmetry_metrics(profiles),
        "finite_bin_shell_scatter": {
            "interpretation_note": (
                "Shell standard deviations combine angular anisotropy with radial "
                "variation inside each finite-width bin; they are not pure symmetry "
                "errors. Use the three-axis spreads and tangential velocity as the "
                "cleaner symmetry diagnostics."
            ),
            "maximum_density_std": maximum_with_radius("density_std"),
            "maximum_pressure_std": maximum_with_radius("pressure_std"),
            "maximum_radial_velocity_std": maximum_with_radius("radial_velocity_std"),
            "maximum_tangential_velocity_rms": maximum_with_radius(
                "tangential_velocity_rms"
            ),
        },
        "conservation_note": (
            "Mass and energy remain effectively conserved before the outward wave "
            "reaches the r=1 outer faces. Equal nonzero octant momentum components "
            "are expected from symmetry-plane pressure forces."
        ),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 3D MPI spherical-Riemann output in the style of Pan and Xu Section 4.3."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-tag", default="spherical_riemann_mpi_batch001")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    configure_plot_style()
    input_dir = args.input_dir.expanduser().resolve()
    pvtu_path = discover_snapshot(input_dir)
    job_dir = pvtu_path.parent
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else job_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = discover_single(job_dir, "spherical_riemann_3d_mpi_history.csv")
    final_radial_path = discover_single(
        job_dir, f"spherical_riemann_3d_radial_step_{step_from_path(pvtu_path):08d}.csv"
    )
    initial_radial_path = discover_single(
        job_dir, "spherical_riemann_3d_radial_step_00000000.csv"
    )

    print(f"Reading {pvtu_path}", flush=True)
    snapshot = aggregate_snapshot(pvtu_path)
    history = load_table(history_path)
    radial = load_table(final_radial_path)
    initial_radial = load_table(initial_radial_path)
    profiles = axis_profiles(snapshot)
    shock_radius = float(history["shock_radius_proxy"][-1])

    tag = args.output_tag
    outputs = {
        "paper_profiles": output_dir / f"{tag}_paper_style_density_pressure_profiles.png",
        "density_profile": output_dir / f"{tag}_density_radial_profile.png",
        "pressure_profile": output_dir / f"{tag}_pressure_radial_profile.png",
        "radial_diagnostics": output_dir / f"{tag}_radial_symmetry_diagnostics.png",
        "initial_final": output_dir / f"{tag}_initial_final_shell_profiles.png",
        "center_overview": output_dir / f"{tag}_center_plane_overview.png",
        "density_plane": output_dir / f"{tag}_density_center_plane.png",
        "pressure_plane": output_dir / f"{tag}_pressure_center_plane.png",
        "orthogonal_density": output_dir / f"{tag}_orthogonal_density_slices.png",
        "density_3d_planes": output_dir / f"{tag}_three_dimensional_density_planes.png",
        "schlieren": output_dir / f"{tag}_density_gradient_schlieren.png",
        "flow_history": output_dir / f"{tag}_flow_history.png",
        "run_diagnostics": output_dir / f"{tag}_run_diagnostics.png",
        "conservation": output_dir / f"{tag}_conservation_history.png",
        "profile_csv": output_dir / f"{tag}_radial_profile_comparison.csv",
        "summary": output_dir / f"{tag}_summary.json",
    }

    plot_paper_style_profiles(
        snapshot,
        profiles,
        radial,
        shock_radius,
        outputs["paper_profiles"],
        args.dpi,
    )
    plot_single_radial_profile(
        snapshot,
        profiles,
        radial,
        shock_radius,
        "density",
        "density_mean",
        "density_std",
        r"Density $\rho$",
        outputs["density_profile"],
        args.dpi,
    )
    plot_single_radial_profile(
        snapshot,
        profiles,
        radial,
        shock_radius,
        "pressure",
        "pressure_mean",
        "pressure_std",
        r"Pressure $p$",
        outputs["pressure_profile"],
        args.dpi,
    )
    plot_radial_diagnostics(
        radial, shock_radius, outputs["radial_diagnostics"], args.dpi
    )
    plot_initial_final_shell_profiles(
        initial_radial, radial, outputs["initial_final"], args.dpi
    )
    plot_center_plane_overview(snapshot, outputs["center_overview"], args.dpi)
    plot_center_plane_field(
        snapshot,
        "density",
        r"Density $\rho$",
        "viridis",
        outputs["density_plane"],
        args.dpi,
    )
    plot_center_plane_field(
        snapshot,
        "pressure",
        r"Pressure $p$",
        "magma",
        outputs["pressure_plane"],
        args.dpi,
    )
    plot_orthogonal_density(snapshot, outputs["orthogonal_density"], args.dpi)
    plot_three_dimensional_density_planes(
        snapshot, outputs["density_3d_planes"], args.dpi
    )
    plot_schlieren(snapshot, outputs["schlieren"], args.dpi)
    plot_flow_history(history, outputs["flow_history"], args.dpi)
    plot_run_diagnostics(history, outputs["run_diagnostics"], args.dpi)
    plot_conservation_history(history, outputs["conservation"], args.dpi)
    write_profile_csv(outputs["profile_csv"], radial, profiles)

    summary = build_summary(
        snapshot,
        history_path,
        final_radial_path,
        history,
        radial,
        profiles,
    )
    summary["generated_files"] = [str(path) for path in outputs.values()]
    outputs["summary"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} files to {output_dir}")


if __name__ == "__main__":
    main()
