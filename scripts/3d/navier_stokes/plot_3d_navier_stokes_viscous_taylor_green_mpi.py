#!/usr/bin/env python3

"""Post-process the 3D MPI viscous Taylor-Green vortex calculation.

The script reads the rank-local VTU pieces through their PVTU collections,
retains only the z=0 plane, and combines duplicate points on MPI and element
interfaces by arithmetic averaging.  It also plots the integral diagnostics
written by the solver, including the compressible kinetic-energy budget.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import map_coordinates


EULER_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "euler"
if str(EULER_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(EULER_SCRIPT_DIR))
import plot_3d_euler_spherical_riemann_mpi as vtk_common


POINT_FIELDS = ("density", "pressure", "vorticity_magnitude", "q_criterion")
OPTIONAL_POINT_FIELDS = ("vorticity_z",)
VOLUME_FIELDS = ("vorticity_magnitude", "q_criterion", "vorticity_z")
PLANE_COORDINATE = 0.0
PLANE_TOLERANCE = 5.0e-11
STEP_PATTERN = re.compile(r"step_?(\d+)\.pvtu$")
MESH_PATTERN = re.compile(r"_p(\d+)_k(\d+)x(\d+)x(\d+)_step")


@dataclass
class PlaneSnapshot:
    step: int
    time: float
    pvtu_path: Path
    mpi_ranks: int
    point_count: int
    cell_count: int
    x: np.ndarray
    y: np.ndarray
    fields: dict[str, np.ndarray]
    volumes: dict[str, np.ndarray]
    field_ranges: dict[str, list[float]]
    volume_axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    component_bound_violation: float


def step_from_path(path: Path) -> int:
    match = STEP_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Cannot extract a step number from {path.name}")
    return int(match.group(1))


def structured_shape(path: Path) -> tuple[int, int, int]:
    match = MESH_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Cannot infer structured VTK dimensions from {path.name}")
    degree, kx, ky, kz = (int(value) for value in match.groups())
    return kz * degree + 1, ky * degree + 1, kx * degree + 1


def structured_axes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physical native LGL coordinates, in z/y/x order (not uniform nodes)."""
    match = MESH_PATTERN.search(path.name)
    if match is None:
        raise ValueError(f"Cannot infer mesh dimensions from {path.name}")
    degree, kx, ky, kz = (int(value) for value in match.groups())
    local = np.concatenate(([-1.0], np.polynomial.legendre.Legendre.basis(degree).deriv().roots(), [1.0]))
    local = (local + 1.0) / 2.0
    def axis(elements: int) -> np.ndarray:
        cells = -math.pi + 2.0 * math.pi * (np.arange(elements)[:, None] + local[None, :]) / elements
        return np.concatenate((cells[:, :-1].ravel(), [math.pi]))
    return axis(kz), axis(ky), axis(kx)


def native_indices(values: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    right = np.clip(np.searchsorted(coordinates, values), 0, len(coordinates) - 1)
    left = np.maximum(right - 1, 0)
    index = np.where(np.abs(values - coordinates[left]) < np.abs(values - coordinates[right]), left, right)
    if np.max(np.abs(values - coordinates[index])) > PLANE_TOLERANCE:
        raise ValueError("VTU coordinates do not match the native LGL mesh; resampled VTK output is not supported")
    return index


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#252a30",
            "axes.labelcolor": "#252a30",
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.55,
            "font.size": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
        }
    )


def discover_inputs(input_dir: Path) -> tuple[Path | None, Path | None, list[Path]]:
    histories = sorted(input_dir.rglob("viscous_tgv_3d_mpi_history.csv"))
    if len(histories) > 1:
        raise FileNotFoundError(
            "Expected at most one viscous_tgv_3d_mpi_history.csv below "
            f"{input_dir}, found {len(histories)}"
        )
    history_path = histories[0] if histories else None
    summary_path = history_path.with_name("viscous_tgv_3d_mpi_summary.csv") if history_path else None
    if summary_path is not None and not summary_path.is_file():
        summary_path = None
    snapshots = sorted(
        input_dir.rglob("viscous_tgv_*_step*.pvtu"),
        key=step_from_path,
    )
    if not snapshots:
        raise FileNotFoundError(f"No viscous-TGV PVTU files below {input_dir}")
    if len({path.parent for path in snapshots}) != 1:
        raise ValueError("Pass one job / batch directory; snapshots from multiple jobs were found")
    return history_path, summary_path, snapshots


def load_history(path: Path) -> np.ndarray:
    table = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if not table.size:
        raise ValueError(f"No history rows in {path}")
    return table


def snapshot_time(pvtu_path: Path) -> float:
    root = ET.parse(pvtu_path).getroot()
    source = root.find(".//Piece")
    if source is None or source.get("Source") is None:
        raise ValueError(f"No MPI piece in {pvtu_path}")
    shard = pvtu_path.parent / str(source.get("Source"))
    _, _, time_value, _ = vtk_common.read_vtu_shard(shard, set())
    if time_value is None:
        raise ValueError(f"No TimeValue in {shard}")
    return time_value


def aggregate_plane(pvtu_path: Path) -> PlaneSnapshot:
    root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid MPI pieces in {pvtu_path}")
    available = {
        str(node.get("Name"))
        for node in root.findall(".//PPointData/PDataArray")
        if node.get("Name")
    }
    missing = sorted(set(POINT_FIELDS).difference(available))
    if missing:
        raise ValueError(f"Missing PVTU point fields: {', '.join(missing)}")
    point_fields = POINT_FIELDS + tuple(name for name in OPTIONAL_POINT_FIELDS if name in available)
    volume_fields = tuple(name for name in VOLUME_FIELDS if name in point_fields)

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    field_chunks: dict[str, list[np.ndarray]] = {name: [] for name in point_fields}
    field_min = {name: np.inf for name in point_fields}
    field_max = {name: -np.inf for name in point_fields}
    nz, ny, nx = structured_shape(pvtu_path)
    grid_size = nx * ny * nz
    volume_counts = np.zeros(grid_size, dtype=np.int32)
    volume_sums = {
        name: np.zeros(grid_size, dtype=np.float64) for name in volume_fields
    }
    z_axis, y_axis, x_axis = structured_axes(pvtu_path)
    component_bound_violation = 0.0
    time_value: float | None = None
    point_count = 0
    cell_count = 0

    for shard_index, source in enumerate(sources):
        shard = pvtu_path.parent / str(source)
        if not shard.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard}")
        points, fields, shard_time, shard_cells = vtk_common.read_vtu_shard(
            shard, set(point_fields)
        )
        if set(fields) != set(point_fields) or not np.isfinite(points).all() or any(not np.isfinite(v).all() for v in fields.values()):
            raise ValueError(f"Missing or nonfinite VTU data: {shard}")
        if "vorticity_z" in fields:
            violation = float(np.max(np.abs(fields["vorticity_z"]) - fields["vorticity_magnitude"]))
            component_bound_violation = max(component_bound_violation, violation)
            if violation > 1e-10 * max(1.0, float(fields["vorticity_magnitude"].max())):
                raise ValueError(f"Vorticity component exceeds its vector magnitude in {shard}")
        selected = np.isclose(
            points[:, 2], PLANE_COORDINATE, rtol=0.0, atol=PLANE_TOLERANCE
        )
        if np.any(selected):
            x_chunks.append(points[selected, 0].copy())
            y_chunks.append(points[selected, 1].copy())
            for name in point_fields:
                field_chunks[name].append(fields[name][selected].copy())
        ix = native_indices(points[:, 0], x_axis)
        iy = native_indices(points[:, 1], y_axis)
        iz = native_indices(points[:, 2], z_axis)
        volume_index = (iz * ny + iy) * nx + ix
        np.add.at(volume_counts, volume_index, 1)
        for name in volume_fields:
            np.add.at(volume_sums[name], volume_index, fields[name])
        for name in point_fields:
            field_min[name] = min(field_min[name], float(np.min(fields[name])))
            field_max[name] = max(field_max[name], float(np.max(fields[name])))
        point_count += points.shape[0]
        cell_count += shard_cells
        if shard_time is not None:
            if time_value is None:
                time_value = shard_time
            elif not np.isclose(time_value, shard_time, rtol=0.0, atol=1.0e-13):
                raise ValueError(f"Inconsistent TimeValue in {shard}")
        if (shard_index + 1) % 128 == 0 or shard_index + 1 == len(sources):
            print(
                f"  {pvtu_path.name}: loaded {shard_index + 1:4d}/{len(sources)} shards",
                flush=True,
            )

    if time_value is None or not x_chunks:
        raise ValueError(f"No valid z=0 samples in {pvtu_path}")
    x_samples = np.round(np.concatenate(x_chunks), 12)
    y_samples = np.round(np.concatenate(y_chunks), 12)
    x = np.unique(x_samples)
    y = np.unique(y_samples)
    x_index = np.searchsorted(x, x_samples)
    y_index = np.searchsorted(y, y_samples)
    flat_index = y_index * x.size + x_index
    plane_grid_size = x.size * y.size
    counts = np.bincount(flat_index, minlength=plane_grid_size)
    if np.any(counts == 0):
        raise ValueError(
            f"z=0 plane has {np.count_nonzero(counts == 0)} missing Cartesian samples"
        )

    gridded: dict[str, np.ndarray] = {}
    for name in point_fields:
        values = np.concatenate(field_chunks[name])
        total = np.bincount(flat_index, weights=values, minlength=plane_grid_size)
        gridded[name] = (total / counts).reshape(y.size, x.size)
    if np.any(volume_counts == 0):
        raise ValueError(
            f"Volume has {np.count_nonzero(volume_counts == 0)} missing Cartesian samples"
        )
    volumes = {
        name: (volume_sums[name] / volume_counts).reshape(nz, ny, nx)
        for name in volume_fields
    }

    return PlaneSnapshot(
        step=step_from_path(pvtu_path),
        time=float(time_value),
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        point_count=point_count,
        cell_count=cell_count,
        x=x,
        y=y,
        fields=gridded,
        volumes=volumes,
        field_ranges={
            name: [float(field_min[name]), float(field_max[name])]
            for name in point_fields
        },
        volume_axes=(z_axis, y_axis, x_axis),
        component_bound_violation=component_bound_violation,
    )


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    print(f"Wrote {path}", flush=True)


def robust_limits(arrays: list[np.ndarray], symmetric: bool) -> tuple[float, float]:
    values = np.concatenate([array[np.isfinite(array)].ravel() for array in arrays])
    if symmetric:
        limit = float(np.percentile(np.abs(values), 99.8))
        limit = max(limit, np.finfo(float).eps)
        return -limit, limit
    low, high = np.percentile(values, (0.2, 99.8))
    if not high > low:
        high = low + max(abs(low), 1.0) * 1.0e-12
    return float(low), float(high)


def snapshot_panels(count: int, *, width: float = 6.1, height: float = 5.1):
    if count < 1:
        raise ValueError("At least one snapshot is required")
    columns = min(count, 2)
    rows = math.ceil(count / columns)
    figure, grid = plt.subplots(rows, columns, figsize=(width * columns, height * rows + 0.5),
                                squeeze=False, constrained_layout=True)
    axes = grid.ravel()
    for axis in axes[count:]:
        axis.remove()
    return figure, axes[:count]


def plot_field_summary(
    snapshots: list[PlaneSnapshot],
    field: str,
    title: str,
    colorbar_label: str,
    path: Path,
    dpi: int,
    *,
    transform: str = "none",
    cmap: str = "viridis",
    symmetric: bool = False,
    full_range: bool = False,
) -> None:
    plotted: list[np.ndarray] = []
    for snapshot in snapshots:
        values = snapshot.fields[field]
        if transform == "minus_one":
            values = values - 1.0
        elif transform == "minus_mean":
            values = values - float(np.mean(values))
        plotted.append(values)
    if full_range and symmetric:
        limit = max(float(np.max(np.abs(values))) for values in plotted)
        limit = max(limit, np.finfo(float).eps)
        vmin, vmax = -limit, limit
    else:
        vmin, vmax = robust_limits(plotted, symmetric)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) if symmetric else None
    levels = np.linspace(vmin, vmax, 33)

    figure, axes = snapshot_panels(len(snapshots))
    contour = None
    for axis, snapshot, values in zip(axes.flat, snapshots, plotted):
        contour = axis.contourf(
            snapshot.x,
            snapshot.y,
            values,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="both",
        )
        axis.contour(
            snapshot.x,
            snapshot.y,
            values,
            levels=levels[::4],
            colors="#1b1b1b",
            linewidths=0.25,
            alpha=0.55,
        )
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(r"$x$")
        axis.set_ylabel(r"$y$")
        axis.set_title(rf"$t={snapshot.time:g}$, step {snapshot.step}")
        ticks = [-math.pi, -0.5 * math.pi, 0.0, 0.5 * math.pi, math.pi]
        labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
        axis.set_xticks(ticks, labels)
        axis.set_yticks(ticks, labels)
        axis.grid(False)
    if contour is None:
        raise ValueError("No snapshots to plot")
    colorbar = figure.colorbar(contour, ax=axes, shrink=0.88, pad=0.025)
    colorbar.set_label(colorbar_label)
    figure.suptitle(f"{title} on the z=0 plane", fontsize=15)
    save_figure(figure, path, dpi)


def volume_camera() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    direction = np.array([-1.0, 1.0, -0.82], dtype=float)
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    up /= np.linalg.norm(up)
    return direction, right, up


def projected_cube(
    right: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int]], tuple[float, float, float, float]]:
    corners = np.array(
        [
            [x, y, z]
            for z in (-1.0, 1.0)
            for y in (-1.0, 1.0)
            for x in (-1.0, 1.0)
        ],
        dtype=float,
    )
    projected = np.column_stack((corners @ right, corners @ up))
    edges: list[tuple[int, int]] = []
    for first in range(corners.shape[0]):
        for second in range(first + 1, corners.shape[0]):
            if np.count_nonzero(corners[first] != corners[second]) == 1:
                edges.append((first, second))
    u_min, v_min = np.min(projected, axis=0)
    u_max, v_max = np.max(projected, axis=0)
    margin = 0.055 * max(u_max - u_min, v_max - v_min)
    extent = (u_min - margin, u_max + margin, v_min - margin, v_max + margin)
    return projected, edges, extent


def raycast_volume(
    volume: np.ndarray,
    scale: float,
    *,
    signed: bool,
    pixels: int,
    samples: int,
    grid_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    direction, right, up = volume_camera()
    _, _, extent = projected_cube(right, up)
    u_min, u_max, v_min, v_max = extent
    u = np.linspace(u_min, u_max, pixels)
    v = np.linspace(v_min, v_max, pixels)
    uu, vv = np.meshgrid(u, v)
    origins = (
        uu[..., None] * right
        + vv[..., None] * up
        - 4.0 * direction
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        first = (-1.0 - origins) / direction
        second = (1.0 - origins) / direction
    enter = np.max(np.minimum(first, second), axis=2)
    leave = np.min(np.maximum(first, second), axis=2)
    valid = leave > enter
    transmittance = np.ones((pixels, pixels), dtype=np.float32)
    color = np.zeros((pixels, pixels, 3), dtype=np.float32)
    color_map = plt.get_cmap("RdBu_r" if signed else "turbo")
    nz, ny, nx = volume.shape

    for sample_index in range(samples):
        fraction = (sample_index + 0.5) / samples
        distance = enter + fraction * (leave - enter)
        active = valid & (transmittance > 0.012)
        if not np.any(active):
            break
        positions = origins[active] + distance[active, None] * direction
        if grid_axes is None:
            coordinates = np.vstack(((positions[:, 2] + 1.0) * 0.5 * (nz - 1),
                                      (positions[:, 1] + 1.0) * 0.5 * (ny - 1),
                                      (positions[:, 0] + 1.0) * 0.5 * (nx - 1)))
        else:
            # The reconstructed array uses native, nonuniform LGL locations.
            # Convert physical ray coordinates to fractional native indices.
            coordinates = np.vstack([np.interp(positions[:, axis] * math.pi, grid_axis, np.arange(len(grid_axis)))
                                     for axis, grid_axis in zip((2, 1, 0), grid_axes)])
        values = map_coordinates(
            volume, coordinates, order=1, mode="nearest", prefilter=False
        )
        if signed:
            strength = np.clip(np.abs(values) / scale, 0.0, 1.0)
            mapped = 0.5 + 0.5 * np.clip(values / scale, -1.0, 1.0)
            opacity = 0.050 * strength**1.35
        else:
            strength = np.clip(values / scale, 0.0, 1.0)
            mapped = strength
            opacity = 0.046 * strength**1.45
        sample_color = color_map(mapped)[:, :3]
        weight = transmittance[active] * opacity
        color[active] += weight[:, None] * sample_color
        transmittance[active] *= 1.0 - opacity

    image = color + transmittance[..., None]
    image[~valid] = 1.0
    return np.clip(image, 0.0, 1.0), extent


def draw_volume_panel(
    axis: plt.Axes,
    image: np.ndarray,
    extent: tuple[float, float, float, float],
    time: float,
) -> None:
    _, right, up = volume_camera()
    projected, edges, _ = projected_cube(right, up)
    axis.imshow(image, origin="lower", extent=extent, interpolation="bilinear")
    for first, second in edges:
        axis.plot(
            projected[[first, second], 0],
            projected[[first, second], 1],
            color="#202124",
            lw=0.75,
            alpha=0.68,
        )
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(rf"$t={time:g}$", fontsize=13)
    axis.set_axis_off()


def plot_volume_renderings(
    snapshots: list[PlaneSnapshot],
    field: str,
    title: str,
    colorbar_label: str,
    summary_path: Path,
    individual_paths: list[Path] | None,
    dpi: int,
    *,
    signed: bool,
    shared_scale: bool = False,
    pixels: int = 620,
    samples: int = 150,
) -> None:
    scales = [
        float(
            np.percentile(
                np.abs(snapshot.volumes[field]) if signed else snapshot.volumes[field],
                99.7,
            )
        )
        for snapshot in snapshots
    ]
    if any(not np.isfinite(scale) or scale <= 0.0 for scale in scales):
        raise ValueError(f"Invalid volume-rendering scales for {field}: {scales}")
    if shared_scale:
        scales = [max(scales)] * len(scales)
    color_map = plt.get_cmap("RdBu_r" if signed else "turbo")

    rendered: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
    for snapshot, scale in zip(snapshots, scales):
        print(
            f"Ray casting {field} at t={snapshot.time:g}, scale={scale:.6g}",
            flush=True,
        )
        rendered.append(
            raycast_volume(
                snapshot.volumes[field],
                scale,
                signed=signed,
                pixels=pixels,
                samples=samples,
                grid_axes=snapshot.volume_axes,
            )
        )

    figure, axes = snapshot_panels(len(snapshots), width=6.15, height=5.4)
    for axis, snapshot, (image, extent) in zip(axes.flat, snapshots, rendered):
        draw_volume_panel(axis, image, extent, snapshot.time)
    summary_norm: Normalize
    if signed:
        summary_norm = TwoSlopeNorm(vmin=-scales[0], vcenter=0.0, vmax=scales[0]) if shared_scale else TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    else:
        summary_norm = Normalize(vmin=0.0, vmax=scales[0] if shared_scale else 1.0)
    scalar_map = ScalarMappable(norm=summary_norm, cmap=color_map)
    scalar_map.set_array([])
    colorbar = figure.colorbar(scalar_map, ax=axes, shrink=0.78, pad=0.015)
    colorbar.set_label(colorbar_label if shared_scale else f"Locally normalized {colorbar_label}")
    figure.suptitle(
        f"{title}\n" + ("Shared symmetric 99.7th-percentile transfer scale across times" if shared_scale else "Each time uses its own 99.7th-percentile transfer scale"),
        fontsize=15,
    )
    save_figure(figure, summary_path, dpi)

    if individual_paths is None:
        return
    for snapshot, scale, (image, extent), path in zip(
        snapshots, scales, rendered, individual_paths
    ):
        figure, axis = plt.subplots(figsize=(7.4, 7.2), constrained_layout=True)
        draw_volume_panel(axis, image, extent, snapshot.time)
        if signed:
            individual_norm: Normalize = TwoSlopeNorm(
                vmin=-scale, vcenter=0.0, vmax=scale
            )
        else:
            individual_norm = Normalize(vmin=0.0, vmax=scale)
        scalar_map = ScalarMappable(norm=individual_norm, cmap=color_map)
        scalar_map.set_array([])
        colorbar = figure.colorbar(scalar_map, ax=axis, shrink=0.70, pad=0.015)
        colorbar.set_label(colorbar_label)
        figure.suptitle(title, fontsize=14)
        save_figure(figure, path, dpi)


def plot_periodic_face_contours(
    snapshots: list[PlaneSnapshot], path: Path, dpi: int
) -> None:
    figure, axes = snapshot_panels(len(snapshots), height=5.15)
    quantiles = np.array([0.48, 0.58, 0.68, 0.77, 0.84, 0.90, 0.945, 0.975, 0.992])
    for axis, snapshot in zip(axes.flat, snapshots):
        volume = snapshot.volumes["vorticity_magnitude"]
        minus_face = volume[:, 0, :]
        plus_face = volume[:, -1, :]
        combined = np.concatenate((minus_face.ravel(), plus_face.ravel()))
        levels = np.unique(np.quantile(combined, quantiles))
        levels = levels[np.isfinite(levels)]
        if levels.size < 2:
            raise ValueError(
                f"Insufficient periodic-face contour levels at t={snapshot.time:g}"
            )
        z, _, x = snapshot.volume_axes
        axis.contour(
            x,
            z,
            minus_face,
            levels=levels,
            colors="black",
            linewidths=1.05,
            antialiased=True,
        )
        axis.contour(
            x,
            z,
            plus_face,
            levels=levels,
            colors="#f04444",
            linewidths=0.58,
            antialiased=True,
        )
        face_difference = float(np.max(np.abs(plus_face - minus_face)))
        axis.set_title(
            rf"$t={snapshot.time:g}$, "
            rf"$\max|\Delta|={face_difference:.2e}$",
            fontsize=12,
        )
        axis.set_xlim(-math.pi, math.pi)
        axis.set_ylim(-math.pi, math.pi)
        axis.set_aspect("equal", adjustable="box")
        axis.set_axis_off()
    handles = [
        Line2D([0], [0], color="#f04444", lw=1.1, label=r"$y=\pi$"),
        Line2D([0], [0], color="black", lw=1.1, label=r"$y=-\pi$"),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        r"Superposed vorticity-magnitude contours on the periodic faces "
        r"$y=\pm\pi$",
        fontsize=15,
    )
    save_figure(figure, path, dpi)


def plot_energy_dissipation(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["nondimensional_time"]
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)
    axes[0].plot(time, history["kinetic_energy_ratio"], color="#1768ac", lw=1.9)
    axes[0].set_xlabel(r"Nondimensional time $t^*$")
    axes[0].set_ylabel(r"$K(t)/K(0)$")
    axes[0].set_title("Normalized kinetic energy")

    axes[1].plot(
        time,
        history["kinetic_energy_decay_nondimensional"],
        color="#c44536",
        lw=1.9,
        label=r"total $-dK/dt$",
    )
    axes[1].plot(
        time,
        history["viscous_dissipation_nondimensional"],
        color="#2a9d8f",
        lw=1.7,
        label="viscous dissipation",
    )
    axes[1].set_xlabel(r"Nondimensional time $t^*$")
    axes[1].set_ylabel("Nondimensional rate")
    axes[1].set_title("Kinetic-energy decay")
    axes[1].legend(frameon=False)
    figure.suptitle("Viscous Taylor-Green kinetic-energy evolution", fontsize=14)
    save_figure(figure, path, dpi)


def plot_energy_budget(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["nondimensional_time"]
    rate_scale = np.divide(
        history["viscous_dissipation_mean"],
        history["viscous_dissipation_nondimensional"],
        out=np.ones_like(time),
        where=np.abs(history["viscous_dissipation_nondimensional"]) > 0.0,
    )
    numerical = history["numerical_dissipation_estimate_mean"] / rate_scale
    pressure = -history["pressure_dilatation_mean"] / rate_scale
    total = history["kinetic_energy_decay_nondimensional"]

    figure, axis = plt.subplots(figsize=(8.3, 5.5), constrained_layout=True)
    axis.plot(time, total, color="#1f2937", lw=2.0, label="total kinetic decay")
    axis.plot(
        time,
        history["viscous_dissipation_nondimensional"],
        color="#2a9d8f",
        lw=1.7,
        label="viscous",
    )
    axis.plot(time, numerical, color="#e76f51", lw=1.5, label="numerical estimate")
    axis.plot(time, pressure, color="#6a4c93", lw=1.5, label="-pressure dilatation")
    axis.axhline(0.0, color="#333333", lw=0.8)
    axis.set_xlabel(r"Nondimensional time $t^*$")
    axis.set_ylabel("Nondimensional rate")
    axis.set_title("Compressible kinetic-energy budget")
    axis.legend(frameon=False, ncol=2)
    save_figure(figure, path, dpi)


def plot_vorticity_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["nondimensional_time"]
    figure, axis = plt.subplots(figsize=(8.3, 5.5), constrained_layout=True)
    second = axis.twinx()
    line1 = axis.plot(
        time,
        history["enstrophy_nondimensional"],
        color="#1768ac",
        lw=1.9,
        label="mean enstrophy",
    )
    line2 = second.plot(
        time,
        history["vorticity_max"],
        color="#c44536",
        lw=1.7,
        label=r"maximum $|\omega|$",
    )
    peak = int(np.nanargmax(history["enstrophy_nondimensional"]))
    axis.scatter(time[peak], history["enstrophy_nondimensional"][peak], c="#1768ac", s=28)
    axis.axvline(time[peak], color="#555555", lw=0.8, ls="--")
    axis.text(
        time[peak] + 0.15,
        history["enstrophy_nondimensional"][peak],
        rf"peak at $t^*={time[peak]:.2f}$",
        va="bottom",
        fontsize=9,
    )
    axis.set_xlabel(r"Nondimensional time $t^*$")
    axis.set_ylabel("Nondimensional mean enstrophy", color="#1768ac")
    second.set_ylabel(r"Maximum vorticity $|\omega|_{max}$", color="#c44536")
    axis.set_title("Vorticity growth and decay")
    axis.legend(line1 + line2, [line.get_label() for line in line1 + line2], frameon=False)
    save_figure(figure, path, dpi)


def plot_stability_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["nondimensional_time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
    axes[0, 0].plot(time, history["rho_min"], label="minimum", lw=1.5)
    axes[0, 0].plot(time, history["rho_max"], label="maximum", lw=1.5)
    axes[0, 0].set_ylabel(r"Density $\rho$")
    axes[0, 0].set_title("Density bounds")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(time, history["pressure_min"], label="minimum", lw=1.5)
    axes[0, 1].plot(time, history["pressure_max"], label="maximum", lw=1.5)
    axes[0, 1].set_ylabel(r"Pressure $p$")
    axes[0, 1].set_title("Pressure bounds")
    axes[0, 1].legend(frameon=False)
    axes[1, 0].plot(time, history["mach_max"], color="#1768ac", lw=1.7)
    axes[1, 0].set_ylabel(r"Maximum Mach number")
    axes[1, 0].set_title("Compressible speed scale")
    axes[1, 1].plot(time, history["divergence_rms"], color="#c44536", lw=1.7)
    axes[1, 1].set_ylabel(r"RMS$(\nabla\cdot u)$")
    axes[1, 1].set_title("Velocity divergence")
    for axis in axes.flat:
        axis.set_xlabel(r"Nondimensional time $t^*$")
    figure.suptitle("Viscous Taylor-Green stability diagnostics", fontsize=14)
    save_figure(figure, path, dpi)


def positive_floor(values: np.ndarray) -> np.ndarray:
    magnitudes = np.abs(values)
    positive = magnitudes[magnitudes > 0.0]
    floor = float(np.min(positive)) * 0.5 if positive.size else 1.0e-18
    return np.where(magnitudes > 0.0, magnitudes, floor)


def plot_conservation_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["nondimensional_time"]
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.1), constrained_layout=True)
    axes[0].semilogy(
        time,
        positive_floor(history["mass_relative_change"]),
        lw=1.6,
        label=r"$|\Delta M/M_0|$",
    )
    axes[0].semilogy(
        time,
        positive_floor(history["energy_relative_change"]),
        lw=1.6,
        label=r"$|\Delta E/E_0|$",
    )
    axes[0].set_xlabel(r"Nondimensional time $t^*$")
    axes[0].set_ylabel("Absolute relative change")
    axes[0].set_title("Mass and total energy")
    axes[0].legend(frameon=False)
    for field, label in (
        ("momentum_x_change", r"$\Delta P_x$"),
        ("momentum_y_change", r"$\Delta P_y$"),
        ("momentum_z_change", r"$\Delta P_z$"),
    ):
        axes[1].plot(time, history[field], lw=1.4, label=label)
    axes[1].set_xlabel(r"Nondimensional time $t^*$")
    axes[1].set_ylabel("Momentum change")
    axes[1].set_title("Momentum conservation")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1].legend(frameon=False)
    figure.suptitle("Viscous Taylor-Green conservation histories", fontsize=14)
    save_figure(figure, path, dpi)


def write_summary(
    path: Path,
    history_path: Path | None,
    summary_path: Path | None,
    history: np.ndarray | None,
    snapshots: list[PlaneSnapshot],
    outputs: dict[str, Path],
) -> None:
    payload = {
        "case": "viscous_taylor_green_3d_mpi",
        "history_file": str(history_path) if history_path else None,
        "solver_summary_file": str(summary_path) if summary_path else None,
        "history_rows": int(history.size) if history is not None else 0,
        "parameters": None, "final": None, "peaks": None,
        "snapshots": [
            {
                "step": snapshot.step,
                "time": snapshot.time,
                "pvtu": str(snapshot.pvtu_path),
                "mpi_ranks": snapshot.mpi_ranks,
                "points_in_all_shards": snapshot.point_count,
                "cells_in_all_shards": snapshot.cell_count,
                "plane_shape": list(snapshot.fields["density"].shape),
                "field_ranges": snapshot.field_ranges,
                "plane_field_ranges": {name: [float(values.min()), float(values.max())] for name, values in snapshot.fields.items()},
                "volume_shape": list(snapshot.volumes["vorticity_magnitude"].shape),
                "max_positive_component_bound_violation": snapshot.component_bound_violation,
                "periodic_y_face_magnitude_difference_linf": float(np.max(np.abs(snapshot.volumes["vorticity_magnitude"][:, 0, :] - snapshot.volumes["vorticity_magnitude"][:, -1, :]))),
            }
            for snapshot in snapshots
        ],
        "outputs": {name: str(output) for name, output in outputs.items()},
        "notes": ["Signed omega_z is read directly from vorticity_z, separately from vorticity magnitude.",
                  "Duplicate MPI / DG face coordinates are arithmetically averaged for TGV spatial visualization; raw extrema are collected before averaging.",
                  "Volume arrays retain native nonuniform LGL coordinates; ray positions are mapped to their fractional native-grid indices.",
                  "omega_z plane colors are centered on zero with a common full-range scale across snapshots.",
                  "omega_z volume renderings use a shared symmetric 99.7th-percentile transfer scale; magnitude and Q use per-time scales.",
                  "No missing history, intermediate states or global conservation histories are synthesized."],
    }
    if history is not None:
        final = history[-1]
        payload["parameters"] = {name: float(final[name]) for name in ("reynolds", "mach_parameter", "prandtl", "gamma", "mu", "kappa")}
        payload["final"] = {name: float(final[name]) for name in ("time", "steps", "kinetic_energy_ratio", "enstrophy_nondimensional", "vorticity_max", "mach_max", "mass_relative_change", "energy_relative_change")}
        payload["peaks"] = {}
        for name, field in (("kinetic_energy_decay", "kinetic_energy_decay_nondimensional"), ("enstrophy", "enstrophy_nondimensional")):
            index = int(np.nanargmax(history[field]))
            payload["peaks"][name] = {"time": float(history["time"][index]), "value": float(history[field][index])}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def write_field_statistics(path: Path, snapshots: list[PlaneSnapshot]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("time", "step", "field", "raw_min", "raw_max", "z0_plane_min", "z0_plane_max", "z0_unweighted_node_mean"))
        writer.writeheader()
        for snapshot in snapshots:
            for field, bounds in snapshot.field_ranges.items():
                values = snapshot.fields[field]
                writer.writerow({"time": snapshot.time, "step": snapshot.step, "field": field,
                                 "raw_min": bounds[0], "raw_max": bounds[1],
                                 "z0_plane_min": float(values.min()), "z0_plane_max": float(values.max()),
                                 "z0_unweighted_node_mean": float(values.mean())})


def write_readme(output_dir: Path, snapshots: list[PlaneSnapshot], outputs: dict[str, Path], args, history_path: Path | None, summary_name: str, statistics_name: str):
    times = ", ".join(f"{snapshot.time:g}" for snapshot in snapshots)
    descriptions = {
        "omega_z_plane": "新增带符号 ω_z 的 z=0 切片，共用以零为中心的完整色标",
        "vorticity_plane": "涡量模的 z=0 切片",
        "q_criterion_plane": "Q 准则 z=0 切片",
        "density_fluctuation_plane": "ρ−1 的 z=0 切片（显示参考值为 1）",
        "pressure_fluctuation_plane": "压力减去各时刻平面节点均值的切片",
        "periodic_face_contours": "y=±π 周期面对照，涡量模等值线叠加",
        "vorticity_volume_summary": "涡量模三维体绘制汇总",
        "q_volume_summary": "Q 准则三维体绘制汇总",
        "omega_z_volume_summary": "新增带符号 ω_z 三维体绘制，共用对称传递尺度",
    }
    rows = "\n".join(f"| [{key}]({path.name}) | {descriptions.get(key, key)} |" for key, path in outputs.items())
    ranges = "\n".join(f"| {snapshot.time:g} | {snapshot.field_ranges['vorticity_z'][0]:.7g} | {snapshot.field_ranges['vorticity_z'][1]:.7g} | {snapshot.field_ranges['vorticity_magnitude'][1]:.7g} |" for snapshot in snapshots if "vorticity_z" in snapshot.field_ranges)
    availability = "历史 CSV 已提供，附对应能量、涡量、稳定性和守恒历史图。" if history_path else "本批次仅提供这些 VTK 快照，没有历史和求解器 summary CSV；按用户确认先完成现有空间图。能量衰减、耗散峰值和守恒历史待补充原始 CSV 后绘制。本报告没有使用其他批次历史代替本次结果。"
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--input-dir", str(args.input_dir.resolve()),
                          "--output-dir", str(output_dir), "--dpi", str(args.dpi), "--volume-pixels", str(args.volume_pixels), "--volume-samples", str(args.volume_samples)])
    mesh_match = MESH_PATTERN.search(snapshots[0].pvtu_path.name)
    degree, kx, ky, kz = (int(value) for value in mesh_match.groups())
    text = f"""# 黏性 Taylor–Green 涡：{args.input_dir.name}

## 数据范围

实际 TimeValue：t={times}。N={degree}，网格 {kx}×{ky}×{kz}（从 PVTU 文件名读取），每个时刻均读取并检查全部 {snapshots[0].mpi_ranks} 个 MPI 分片；每个快照的原始节点数为 {snapshots[0].point_count}，合并空间显示后的体网格为 {snapshots[0].volumes['vorticity_magnitude'].shape}。

{availability}

## 图像索引

所有图像仅输出 PNG，{args.dpi} dpi。

| 图像 | 内容 |
|---|---|
{rows}

## 新增 ω_z

直接读取新增的 `vorticity_z` 字段，保留正负号；它与 `vorticity_magnitude` 分别成图。切片使用红/蓝发散色标，两个时刻共用对称完整色限，零值位于中心。ω_z 体绘制也共用对称传递尺度；体绘制的透明度和颜色用于空间结构显示，不是积分量。

| t | 原始节点 ω_z 最小值 | 原始节点 ω_z 最大值 | 原始节点涡量模最大值 |
|---:|---:|---:|---:|
{ranges}

已逐分片核对有限性、完整节点覆盖、时间一致性和 |ω_z|≤|ω|。原始场极值在任何节点平均之前统计。

## 空间显示约定

- 继续沿用旧 TGV 脚本的显示方式：重合 MPI / DG 面节点作算术平均，得到切片和体显示网格；没有修改原始 VTU。该显示不用于判断 DG 两侧跳跃，原始极值另外保留在数值表中。
- 本批次 VTU 为原生 LGL 节点，单元内部非均匀分布。本次修正了体绘制的坐标映射：使用真实 LGL 坐标和单元内线性插值，避免将这些节点按均匀间距处理。仅空间显示进行线性插值，不生成任何中间时刻。
- ω_z 切片使用完整共用色限；其他切片沿用 0.2%–99.8% 分位色限并以色标两端扩展标明范围外值。
- 涡量模和 Q 的体绘制沿用各时刻各自的 99.7% 分位传递尺度，适合看形态；跨时刻幅值比较应读取真实色标和数值表。ω_z 体绘制共用尺度。
- 压力切片减去每个时刻的平面未加权节点均值，属于显示去背景；它不是物理体积平均压力或历史守恒量。ρ−1 也仅表示显式显示参考值 1。
- 这两个后期快照不能代替完整时间历史，也不能单独给出耗散峰值或网格收敛结论。

结构化结果：[plot summary]({summary_name})；逐快照场范围：[snapshot field ranges]({statistics_name})。

## 重现

复用并更新 `scripts/3d/navier_stokes/plot_3d_navier_stokes_viscous_taylor_green_mpi.py`。依赖 Python、NumPy、Matplotlib、SciPy；二进制 VTU 读取器复用仓库已有实现。

```sh
{command}
```
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--volume-pixels", type=int, default=620)
    parser.add_argument("--volume-samples", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plot_style()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    history_path, solver_summary_path, pvtu_paths = discover_inputs(input_dir)
    print(f"History: {history_path}", flush=True)
    print("Snapshots:", flush=True)
    for path in pvtu_paths:
        print(f"  t={snapshot_time(path):g}: {path}", flush=True)

    history = load_history(history_path) if history_path is not None else None
    snapshots = [aggregate_plane(path) for path in pvtu_paths]
    snapshots.sort(key=lambda snapshot: snapshot.time)
    batch_label = "".join(character for character in input_dir.name if character.isalnum())
    tag = f"viscous_taylor_green_3d_mpi_{batch_label}"
    time_suffix = "_".join(f"t{snapshot.time:g}".replace(".", "p") for snapshot in snapshots)
    omega_z_snapshots = [snapshot for snapshot in snapshots if "vorticity_z" in snapshot.fields]
    outputs = {
        "vorticity_plane": output_dir / f"{tag}_vorticity_magnitude_z0_{time_suffix}.png",
        "q_criterion_plane": output_dir / f"{tag}_q_criterion_z0_{time_suffix}.png",
        "density_fluctuation_plane": output_dir / f"{tag}_density_fluctuation_z0_{time_suffix}.png",
        "pressure_fluctuation_plane": output_dir / f"{tag}_pressure_fluctuation_z0_{time_suffix}.png",
        "vorticity_volume_summary": output_dir
        / f"{tag}_vorticity_magnitude_volume_{time_suffix}.png",
        "q_volume_summary": output_dir / f"{tag}_q_criterion_volume_{time_suffix}.png",
        "periodic_face_contours": output_dir
        / f"{tag}_vorticity_magnitude_periodic_y_faces_{time_suffix}.png",
    }
    if history is not None:
        outputs.update({"energy_dissipation": output_dir / f"{tag}_kinetic_energy_and_decay.png",
                        "energy_budget": output_dir / f"{tag}_kinetic_energy_budget.png",
                        "vorticity_history": output_dir / f"{tag}_enstrophy_vorticity_history.png",
                        "stability_history": output_dir / f"{tag}_stability_history.png",
                        "conservation_history": output_dir / f"{tag}_conservation_history.png"})
    if omega_z_snapshots:
        omega_time_suffix = "_".join(f"t{snapshot.time:g}".replace(".", "p") for snapshot in omega_z_snapshots)
        outputs["omega_z_plane"] = output_dir / f"{tag}_omega_z_plane_z0_{omega_time_suffix}.png"
        outputs["omega_z_volume_summary"] = output_dir / f"{tag}_omega_z_volume_{omega_time_suffix}.png"
        for snapshot in omega_z_snapshots:
            time_tag = f"{snapshot.time:g}".replace(".", "p")
            outputs[f"omega_z_volume_t{time_tag}"] = output_dir / f"{tag}_omega_z_volume_t{time_tag}.png"
    for snapshot in snapshots:
        time_tag = f"{snapshot.time:g}".replace(".", "p")
        outputs[f"vorticity_volume_t{time_tag}"] = (
            output_dir / f"{tag}_vorticity_magnitude_volume_t{time_tag}.png"
        )

    if omega_z_snapshots:
        plot_field_summary(omega_z_snapshots, "vorticity_z", r"Signed vorticity component $\omega_z$",
                           r"$\omega_z$", outputs["omega_z_plane"], args.dpi,
                           cmap="RdBu_r", symmetric=True, full_range=True)

    plot_field_summary(
        snapshots,
        "vorticity_magnitude",
        r"Vorticity magnitude $|\omega|$",
        r"$|\omega|$",
        outputs["vorticity_plane"],
        args.dpi,
        cmap="magma",
    )
    plot_field_summary(
        snapshots,
        "q_criterion",
        r"Q criterion",
        r"$Q$",
        outputs["q_criterion_plane"],
        args.dpi,
        cmap="RdBu_r",
        symmetric=True,
    )
    plot_field_summary(
        snapshots,
        "density",
        r"Density deviation $\rho-1$",
        r"$\rho-1$",
        outputs["density_fluctuation_plane"],
        args.dpi,
        transform="minus_one",
        cmap="RdBu_r",
        symmetric=True,
    )
    plot_field_summary(
        snapshots,
        "pressure",
        r"Plane-mean pressure fluctuation $p-\langle p\rangle_{z=0}$",
        r"$p-\langle p\rangle_{z=0}$",
        outputs["pressure_fluctuation_plane"],
        args.dpi,
        transform="minus_mean",
        cmap="RdBu_r",
        symmetric=True,
    )
    plot_periodic_face_contours(
        snapshots, outputs["periodic_face_contours"], args.dpi
    )
    plot_volume_renderings(
        snapshots,
        "vorticity_magnitude",
        r"Volume rendering of vorticity magnitude $|\boldsymbol{\omega}|$",
        r"$|\boldsymbol{\omega}|$",
        outputs["vorticity_volume_summary"],
        [
            outputs[f"vorticity_volume_t{f'{snapshot.time:g}'.replace('.', 'p')}"]
            for snapshot in snapshots
        ],
        args.dpi,
        signed=False,
        pixels=args.volume_pixels,
        samples=args.volume_samples,
    )
    plot_volume_renderings(
        snapshots,
        "q_criterion",
        r"Volume rendering of the Q criterion",
        r"$Q$",
        outputs["q_volume_summary"],
        None,
        args.dpi,
        signed=True,
        pixels=args.volume_pixels,
        samples=args.volume_samples,
    )
    if omega_z_snapshots:
        plot_volume_renderings(omega_z_snapshots, "vorticity_z", r"Volume rendering of signed $\omega_z$", r"$\omega_z$",
                               outputs["omega_z_volume_summary"],
                               [outputs[f"omega_z_volume_t{f'{snapshot.time:g}'.replace('.', 'p')}"] for snapshot in omega_z_snapshots],
                               args.dpi, signed=True, shared_scale=True, pixels=args.volume_pixels, samples=args.volume_samples)
    if history is not None:
        plot_energy_dissipation(history, outputs["energy_dissipation"], args.dpi)
        plot_energy_budget(history, outputs["energy_budget"], args.dpi)
        plot_vorticity_history(history, outputs["vorticity_history"], args.dpi)
        plot_stability_history(history, outputs["stability_history"], args.dpi)
        plot_conservation_history(history, outputs["conservation_history"], args.dpi)
    write_summary(
        output_dir / f"{tag}_plot_summary.json",
        history_path,
        solver_summary_path,
        history,
        snapshots,
        outputs,
    )
    summary_file = output_dir / f"{tag}_plot_summary.json"
    payload = json.loads(summary_file.read_text())
    payload["reproduction"] = {"script": str(Path(__file__).resolve()), "input_dir": str(input_dir), "output_dir": str(output_dir),
                               "python": sys.executable, "dpi": args.dpi, "volume_pixels": args.volume_pixels, "volume_samples": args.volume_samples}
    summary_file.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    statistics_name = f"{tag}_snapshot_field_ranges.csv"
    write_field_statistics(output_dir / statistics_name, snapshots)
    write_readme(output_dir, snapshots, outputs, args, history_path, summary_file.name, statistics_name)


if __name__ == "__main__":
    main()
