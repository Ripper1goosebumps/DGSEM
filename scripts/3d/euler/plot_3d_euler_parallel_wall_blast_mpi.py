#!/usr/bin/env python3

"""Plot the 3D MPI parallel-wall blast problem.

The primary figure follows Du, Yuan and Wang, Commun. Comput. Phys. 26
(2019), Section 3.2.2 and Figure 3: a three-dimensional pressure view and a
y=0 x-z pressure-contour slice at t=0.7. The solver is fixed-grid DGSEM, not
the finite-volume WENO method used in the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

import plot_3d_euler_spherical_riemann_mpi as common


DOMAIN_X = (0.0, 1.5)
DOMAIN_Y = (0.0, 1.5)
DOMAIN_Z = (0.0, 1.0)
PAPER_PRESSURE_LEVELS = np.linspace(0.781, 1.475, 30)
REFERENCE_URL = "https://doi.org/10.4208/cicp.OA-2018-0254"
POINT_FIELDS = (
    "density",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "pressure",
    "mach",
    "shock_indicator_alpha",
    "cylindrical_radius",
    "entropy_measure",
    "cylindrical_radial_velocity",
    "azimuthal_velocity",
    "sphere_center_distance",
)
PLANE_DEFINITIONS = {
    "xz": (1, 0.0, 0, 2, "x", "z"),
    "yz": (0, 0.0, 1, 2, "y", "z"),
    "xy_lower": (2, 0.0, 0, 1, "x", "y"),
    "xy_upper": (2, 1.0, 0, 1, "x", "y"),
}


def discover_job(input_dir: Path) -> tuple[Path, Path, Path, Path]:
    snapshots = sorted(
        input_dir.rglob("parallel_wall_blast_3d_step_*.pvtu"),
        key=common.step_from_path,
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No parallel_wall_blast_3d_step_*.pvtu below {input_dir}"
        )
    parents = {path.parent for path in snapshots}
    if len(parents) != 1:
        locations = "\n".join(f"  - {path}" for path in sorted(parents))
        raise ValueError(
            "More than one parallel-wall blast job was found; pass one job "
            f"directory:\n{locations}"
        )
    snapshot = snapshots[-1]
    job_dir = snapshot.parent
    history = common.discover_single(
        job_dir, "parallel_wall_blast_3d_mpi_history.csv"
    )
    step = common.step_from_path(snapshot)
    initial = common.discover_single(
        job_dir, "parallel_wall_blast_3d_cylindrical_step_00000000.csv"
    )
    final = common.discover_single(
        job_dir, f"parallel_wall_blast_3d_cylindrical_step_{step:08d}.csv"
    )
    return snapshot, history, initial, final


def finalize_plane(
    name: str, coordinate: float, buffer: dict[str, object]
) -> common.PlaneGrid:
    horizontal_chunks = buffer["horizontal"]
    vertical_chunks = buffer["vertical"]
    field_chunks = buffer["fields"]
    if not horizontal_chunks:
        raise ValueError(f"No samples found on plane {name}")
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
        raise ValueError(f"Incomplete Cartesian grid on plane {name}")
    fields: dict[str, np.ndarray] = {}
    for field, chunks in field_chunks.items():
        samples = np.concatenate(chunks)
        total = np.bincount(flat_index, weights=samples, minlength=grid_size)
        fields[field] = (total / counts).reshape(vertical.size, horizontal.size)
    _, _, _, _, horizontal_label, vertical_label = PLANE_DEFINITIONS[name]
    return common.PlaneGrid(
        name=name,
        coordinate=coordinate,
        horizontal_label=horizontal_label,
        vertical_label=vertical_label,
        horizontal=horizontal,
        vertical=vertical,
        fields=fields,
    )


def aggregate_snapshot(pvtu_path: Path) -> common.Snapshot:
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

    buffers = {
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
        points, fields, shard_time, shard_cells = common.read_vtu_shard(
            shard_path, set(POINT_FIELDS)
        )
        for name, definition in PLANE_DEFINITIONS.items():
            normal_axis, coordinate, horizontal_axis, vertical_axis, _, _ = definition
            selected = np.isclose(
                points[:, normal_axis], coordinate, rtol=0.0, atol=5.0e-12
            )
            if not np.any(selected):
                continue
            buffers[name]["horizontal"].append(
                points[selected, horizontal_axis].copy()
            )
            buffers[name]["vertical"].append(
                points[selected, vertical_axis].copy()
            )
            for field in POINT_FIELDS:
                buffers[name]["fields"][field].append(fields[field][selected].copy())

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
            elif not np.isclose(time_value, shard_time, atol=1.0e-13, rtol=0.0):
                raise ValueError(f"Inconsistent TimeValue in {shard_path}")
        if (shard_index + 1) % 64 == 0 or shard_index + 1 == len(sources):
            print(
                f"  loaded {shard_index + 1:4d}/{len(sources)} MPI shards",
                flush=True,
            )

    if time_value is None:
        raise ValueError(f"No TimeValue in shards referenced by {pvtu_path}")
    return common.Snapshot(
        step=common.step_from_path(pvtu_path),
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
            name: finalize_plane(name, definition[1], buffers[name])
            for name, definition in PLANE_DEFINITIONS.items()
        },
    )


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def finite_norm(values: np.ndarray, quantile: float | None = None) -> Normalize:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return Normalize(0.0, 1.0)
    minimum = float(np.min(finite))
    maximum = float(np.quantile(finite, quantile)) if quantile else float(np.max(finite))
    if np.isclose(minimum, maximum):
        maximum = minimum + max(abs(minimum) * 1.0e-8, 1.0e-12)
    return Normalize(minimum, maximum)


def symmetric_norm(values: np.ndarray, quantile: float = 0.995) -> TwoSlopeNorm:
    limit = max(float(np.quantile(np.abs(values[np.isfinite(values)]), quantile)), 1e-14)
    return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def set_plane_axes(axis: plt.Axes, plane: common.PlaneGrid) -> None:
    axis.set_xlabel(plane.horizontal_label)
    axis.set_ylabel(plane.vertical_label)
    axis.set_xlim(float(plane.horizontal[0]), float(plane.horizontal[-1]))
    axis.set_ylim(float(plane.vertical[0]), float(plane.vertical[-1]))
    axis.set_aspect("equal")


def draw_plane(
    figure: plt.Figure,
    axis: plt.Axes,
    plane: common.PlaneGrid,
    field: str,
    label: str,
    color_map: str,
    norm=None,
    contours: int = 0,
) -> None:
    values = plane.fields[field]
    image = axis.pcolormesh(
        plane.horizontal,
        plane.vertical,
        values,
        shading="auto",
        cmap=color_map,
        norm=norm if norm is not None else finite_norm(values),
        rasterized=True,
    )
    if contours:
        axis.contour(
            plane.horizontal,
            plane.vertical,
            values,
            levels=contours,
            colors="#222222",
            linewidths=0.3,
            alpha=0.45,
        )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.84)
    colorbar.set_label(label)
    set_plane_axes(axis, plane)


def plot_paper_style(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    figure = plt.figure(figsize=(14.8, 6.5), constrained_layout=True)
    axis_3d = figure.add_subplot(1, 2, 1, projection="3d")
    color_map = matplotlib.colormaps["viridis"]
    norm = BoundaryNorm(PAPER_PRESSURE_LEVELS, color_map.N, clip=True)

    for name in ("xz", "yz", "xy_lower"):
        plane = snapshot.planes[name]
        horizontal, vertical = np.meshgrid(plane.horizontal, plane.vertical)
        if name == "xz":
            x, y, z = horizontal, np.zeros_like(horizontal), vertical
        elif name == "yz":
            x, y, z = np.zeros_like(horizontal), horizontal, vertical
        else:
            x, y, z = horizontal, vertical, np.zeros_like(horizontal)
        axis_3d.plot_surface(
            x,
            y,
            z,
            facecolors=color_map(norm(plane.fields["pressure"])),
            rstride=1,
            cstride=1,
            linewidth=0.0,
            antialiased=False,
            shade=False,
        )
    scalar_map = cm.ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(PAPER_PRESSURE_LEVELS)
    colorbar = figure.colorbar(scalar_map, ax=axis_3d, shrink=0.65, pad=0.08)
    colorbar.set_label(r"Pressure $p$")
    axis_3d.set_xlabel("x")
    axis_3d.set_ylabel("y")
    axis_3d.set_zlabel("z")
    axis_3d.set_xlim(*DOMAIN_X)
    axis_3d.set_ylim(*DOMAIN_Y)
    axis_3d.set_zlim(*DOMAIN_Z)
    axis_3d.set_box_aspect((1.5, 1.5, 1.0))
    axis_3d.view_init(elev=24.0, azim=-55.0)
    axis_3d.set_title("3D pressure contours (30 levels)")

    axis_2d = figure.add_subplot(1, 2, 2)
    plane = snapshot.planes["xz"]
    axis_2d.contour(
        plane.horizontal,
        plane.vertical,
        plane.fields["pressure"],
        levels=PAPER_PRESSURE_LEVELS,
        colors="#202020",
        linewidths=0.65,
    )
    set_plane_axes(axis_2d, plane)
    axis_2d.set_title(r"$y=0$ pressure contours (30 levels)")
    figure.suptitle(
        "Du et al. Figure 3-style parallel-wall spherical Riemann result\n"
        f"DGSEM at t={snapshot.time:g}; pressure levels 0.781 to 1.475",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_paper_xz_contours(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xz"]
    figure, axis = plt.subplots(figsize=(9.0, 6.2), constrained_layout=True)
    axis.contour(
        plane.horizontal,
        plane.vertical,
        plane.fields["pressure"],
        levels=PAPER_PRESSURE_LEVELS,
        colors="#151515",
        linewidths=0.75,
    )
    set_plane_axes(axis, plane)
    axis.set_title(
        "Parallel-wall blast pressure contours on y=0\n"
        f"t={snapshot.time:g}; 30 equally spaced levels from 0.781 to 1.475"
    )
    save_figure(figure, path, dpi)


def plot_pressure_full_range(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xz"]
    values = plane.fields["pressure"]
    figure, axis = plt.subplots(figsize=(9.0, 6.2), constrained_layout=True)
    levels = np.linspace(float(np.min(values)), float(np.max(values)), 50)
    image = axis.contourf(
        plane.horizontal, plane.vertical, values, levels=levels, cmap="turbo"
    )
    axis.contour(
        plane.horizontal,
        plane.vertical,
        values,
        levels=PAPER_PRESSURE_LEVELS,
        colors="#202020",
        linewidths=0.28,
        alpha=0.5,
    )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label(r"Pressure $p$")
    set_plane_axes(axis, plane)
    axis.set_title(
        "Full-range pressure on y=0\n"
        f"t={snapshot.time:g}; black lines use the paper's contour levels"
    )
    save_figure(figure, path, dpi)


def plot_xz_overview(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xz"]
    panels = (
        ("density", r"Density $\rho$", "viridis", None),
        ("pressure", r"Pressure $p$", "magma", None),
        ("mach", "Mach number", "turbo", None),
        (
            "cylindrical_radial_velocity",
            r"Cylindrical radial velocity $u_R$",
            "RdBu_r",
            "symmetric",
        ),
        ("velocity_z", r"Axial velocity $u_z$", "RdBu_r", "symmetric"),
        ("shock_indicator_alpha", r"Shock indicator $\alpha$", "inferno", None),
    )
    figure, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), constrained_layout=True)
    for axis, (field, label, color_map, mode) in zip(axes.flat, panels):
        norm = symmetric_norm(plane.fields[field]) if mode == "symmetric" else None
        draw_plane(figure, axis, plane, field, label, color_map, norm=norm)
        axis.set_title(label)
    figure.suptitle(
        f"Parallel-wall blast y=0 diagnostics, t={snapshot.time:g}", fontsize=15
    )
    save_figure(figure, path, dpi)


def plot_wall_pressure(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    lower = snapshot.planes["xy_lower"]
    upper = snapshot.planes["xy_upper"]
    values = np.concatenate(
        (lower.fields["pressure"].ravel(), upper.fields["pressure"].ravel())
    )
    norm = finite_norm(values)
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    image = None
    for axis, plane, title in (
        (axes[0], lower, "Lower reflecting wall, z=0"),
        (axes[1], upper, "Upper reflecting wall, z=1"),
    ):
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            plane.fields["pressure"],
            shading="auto",
            cmap="turbo",
            norm=norm,
            rasterized=True,
        )
        axis.contour(
            plane.horizontal,
            plane.vertical,
            plane.fields["pressure"],
            levels=PAPER_PRESSURE_LEVELS,
            colors="#202020",
            linewidths=0.25,
            alpha=0.5,
        )
        set_plane_axes(axis, plane)
        axis.set_title(title)
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.85)
        colorbar.set_label(r"Pressure $p$")
    figure.suptitle(f"Pressure on both physical walls at t={snapshot.time:g}", fontsize=14)
    save_figure(figure, path, dpi)


def plot_pressure_slices(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    names = ("xz", "yz", "xy_lower", "xy_upper")
    values = np.concatenate(
        [snapshot.planes[name].fields["pressure"].ravel() for name in names]
    )
    norm = finite_norm(values)
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 9.2), constrained_layout=True)
    image = None
    titles = ("y=0", "x=0", "z=0 lower wall", "z=1 upper wall")
    for axis, name, title in zip(axes.flat, names, titles):
        plane = snapshot.planes[name]
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            plane.fields["pressure"],
            shading="auto",
            cmap="magma",
            norm=norm,
            rasterized=True,
        )
        set_plane_axes(axis, plane)
        axis.set_title(title)
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.84)
        colorbar.set_label(r"Pressure $p$")
    figure.suptitle(f"Orthogonal pressure slices at t={snapshot.time:g}", fontsize=14)
    save_figure(figure, path, dpi)


def plot_density_xz(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xz"]
    figure, axis = plt.subplots(figsize=(9.0, 6.2), constrained_layout=True)
    draw_plane(
        figure, axis, plane, "density", r"Density $\rho$", "viridis", contours=24
    )
    axis.set_title(f"Density on y=0 at t={snapshot.time:g}")
    save_figure(figure, path, dpi)


def plot_schlieren_xz(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xz"]
    density = plane.fields["density"]
    gradient_z, gradient_x = np.gradient(
        density, plane.vertical, plane.horizontal, edge_order=2
    )
    magnitude = np.hypot(gradient_x, gradient_z)
    scale = max(float(np.quantile(magnitude, 0.995)), np.finfo(float).eps)
    values = np.clip(magnitude / scale, 0.0, 1.0)
    figure, axis = plt.subplots(figsize=(9.0, 6.2), constrained_layout=True)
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
    colorbar = figure.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label(r"normalized $|\nabla\rho|$")
    set_plane_axes(axis, plane)
    axis.set_title(f"Density-gradient numerical schlieren on y=0, t={snapshot.time:g}")
    save_figure(figure, path, dpi)


def cylindrical_grid(table: np.ndarray, field: str):
    nr = int(np.max(table["bin_r"])) + 1
    nz = int(np.max(table["bin_z"])) + 1
    values = np.full((nz, nr), np.nan)
    values[table["bin_z"].astype(int), table["bin_r"].astype(int)] = table[field]
    r_edges = np.empty(nr + 1)
    z_edges = np.empty(nz + 1)
    for index in range(nr):
        rows = table[table["bin_r"] == index]
        r_edges[index] = float(rows["R_lower"][0])
        r_edges[index + 1] = float(rows["R_upper"][0])
    for index in range(nz):
        rows = table[table["bin_z"] == index]
        z_edges[index] = float(rows["z_lower"][0])
        z_edges[index + 1] = float(rows["z_upper"][0])
    return r_edges, z_edges, values


def load_cylindrical_table(path: Path) -> np.ndarray:
    try:
        return common.load_table(path)
    except ValueError as error:
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise
        column_count = len(lines[0].split(","))
        valid_lines = [lines[0]]
        invalid_lines = []
        for line_number, line in enumerate(lines[1:], start=2):
            if len(line.split(",")) == column_count:
                valid_lines.append(line)
            else:
                invalid_lines.append(line_number)
        if not invalid_lines:
            raise error
        table = np.atleast_1d(
            np.genfromtxt(valid_lines, delimiter=",", names=True)
        )
        nr = int(np.max(table["bin_r"])) + 1
        nz = int(np.max(table["bin_z"])) + 1
        expected_rows = nr * nz
        print(
            f"Warning: {path.name} is incomplete; ignored malformed lines "
            f"{invalid_lines} and loaded {table.size}/{expected_rows} bins.",
            flush=True,
        )
        return table


def plot_paper_corner_3d_pressure(
    table: np.ndarray, path: Path, dpi: int
) -> None:
    r_edges, z_edges, pressure = cylindrical_grid(table, "pressure_mean")
    radius_full = 0.5 * (r_edges[:-1] + r_edges[1:])
    axial = 0.5 * (z_edges[:-1] + z_edges[1:])
    radial_interior = (radius_full > DOMAIN_X[0]) & (radius_full < DOMAIN_X[1])
    radius_vertical = np.concatenate(
        ([DOMAIN_X[0]], radius_full[radial_interior], [DOMAIN_X[1]])
    )
    pressure_at_outer_radius = np.array(
        [
            np.interp(DOMAIN_X[1], radius_full, axial_profile)
            for axial_profile in pressure
        ]
    )
    pressure_radial = np.column_stack(
        (
            pressure[:, 0],
            pressure[:, radial_interior],
            pressure_at_outer_radius,
        )
    )
    axial_vertical = np.concatenate(([DOMAIN_Z[0]], axial, [DOMAIN_Z[1]]))
    pressure_vertical = np.vstack(
        (pressure_radial[0], pressure_radial, pressure_radial[-1])
    )
    radius_grid, axial_grid = np.meshgrid(radius_vertical, axial_vertical)

    floor_coordinates = np.unique(
        np.concatenate(
            (np.linspace(DOMAIN_X[0], DOMAIN_X[1], 301), radius_vertical)
        )
    )
    floor_x, floor_y = np.meshgrid(floor_coordinates, floor_coordinates)
    floor_radius = np.hypot(floor_x, floor_y)
    floor_profile = pressure[0]
    floor_pressure = np.interp(
        floor_radius,
        radius_full,
        floor_profile,
        left=float(floor_profile[0]),
        right=float(floor_profile[-1]),
    )
    ceiling_profile = pressure[-1]
    ceiling_pressure = np.interp(
        floor_radius,
        radius_full,
        ceiling_profile,
        left=float(ceiling_profile[0]),
        right=float(ceiling_profile[-1]),
    )

    color_map = LinearSegmentedColormap.from_list(
        "paper_pressure",
        (
            (0.00, "#31539A"),
            (0.18, "#45A8C8"),
            (0.31, "#66BC91"),
            (0.65, "#9AC43C"),
            (1.00, "#F2D43A"),
        ),
        N=256,
    )
    norm = BoundaryNorm(PAPER_PRESSURE_LEVELS, color_map.N, clip=True)
    figure = plt.figure(figsize=(10.0, 8.0), constrained_layout=False)
    axis = figure.add_axes(
        (0.03, 0.08, 0.94, 0.83),
        projection="3d",
        proj_type="ortho",
        computed_zorder=False,
    )
    surface_options = {
        "rstride": 1,
        "cstride": 1,
        "linewidth": 0.0,
        "antialiased": False,
        "shade": False,
    }
    axis.plot_surface(
        radius_grid,
        np.zeros_like(radius_grid),
        axial_grid,
        facecolors=color_map(norm(pressure_vertical)),
        zorder=2,
        **surface_options,
    )
    axis.plot_surface(
        np.zeros_like(radius_grid),
        radius_grid,
        axial_grid,
        facecolors=color_map(norm(pressure_vertical)),
        zorder=2,
        **surface_options,
    )
    axis.plot_surface(
        floor_x,
        floor_y,
        np.zeros_like(floor_x),
        facecolors=color_map(norm(floor_pressure)),
        zorder=0,
        **surface_options,
    )
    axis.plot_surface(
        floor_x,
        floor_y,
        np.full_like(floor_x, DOMAIN_Z[1]),
        facecolors=color_map(norm(ceiling_pressure)),
        zorder=4,
        **surface_options,
    )

    temporary_figure, temporary_axis = plt.subplots()
    vertical_contours = temporary_axis.contour(
        radius_grid,
        axial_grid,
        pressure_vertical,
        levels=PAPER_PRESSURE_LEVELS,
    )
    vertical_segments = [
        segment.copy()
        for level_segments in vertical_contours.allsegs
        for segment in level_segments
        if segment.shape[0] >= 2
    ]
    temporary_axis.clear()
    floor_contours = temporary_axis.contour(
        floor_x,
        floor_y,
        floor_pressure,
        levels=PAPER_PRESSURE_LEVELS,
    )
    floor_segments = [
        segment.copy()
        for level_segments in floor_contours.allsegs
        for segment in level_segments
        if segment.shape[0] >= 2
    ]
    temporary_axis.clear()
    ceiling_contours = temporary_axis.contour(
        floor_x,
        floor_y,
        ceiling_pressure,
        levels=PAPER_PRESSURE_LEVELS,
    )
    ceiling_segments = [
        segment.copy()
        for level_segments in ceiling_contours.allsegs
        for segment in level_segments
        if segment.shape[0] >= 2
    ]
    plt.close(temporary_figure)
    for segment in vertical_segments:
        axis.plot(
            segment[:, 0],
            np.zeros(segment.shape[0]),
            segment[:, 1],
            color="#151515",
            linewidth=0.42,
            zorder=3,
        )
        axis.plot(
            np.zeros(segment.shape[0]),
            segment[:, 0],
            segment[:, 1],
            color="#151515",
            linewidth=0.42,
            zorder=3,
        )
    for segment in floor_segments:
        axis.plot(
            segment[:, 0],
            segment[:, 1],
            np.zeros(segment.shape[0]),
            color="#151515",
            linewidth=0.42,
            zorder=1,
        )
    for segment in ceiling_segments:
        axis.plot(
            segment[:, 0],
            segment[:, 1],
            np.full(segment.shape[0], DOMAIN_Z[1]),
            color="#151515",
            linewidth=0.42,
            zorder=5,
        )
    for x_values, y_values in (
        ((DOMAIN_X[0], DOMAIN_X[1]), (DOMAIN_Y[1], DOMAIN_Y[1])),
        ((DOMAIN_X[1], DOMAIN_X[1]), (DOMAIN_Y[0], DOMAIN_Y[1])),
    ):
        axis.plot(
            x_values,
            y_values,
            (DOMAIN_Z[1], DOMAIN_Z[1]),
            color="#202020",
            linewidth=0.8,
            zorder=6,
        )

    axis.set_xlim(*DOMAIN_X)
    axis.set_ylim(*DOMAIN_Y)
    axis.set_zlim(*DOMAIN_Z)
    axis.set_box_aspect((1.5, 1.5, 1.0))
    axis.view_init(elev=23.0, azim=-135.0)
    axis.set_xlabel("x", labelpad=7, fontfamily="serif", fontweight="bold")
    axis.set_ylabel("y", labelpad=7, fontfamily="serif", fontweight="bold")
    axis.set_zlabel("z", labelpad=7, fontfamily="serif", fontweight="bold")
    axis.set_xticks((0.0, 0.5, 1.0, 1.5))
    axis.set_yticks((0.0, 0.5, 1.0, 1.5))
    axis.set_zticks((0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    axis.zaxis.set_major_formatter(FormatStrFormatter("%g"))
    axis.grid(False)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#202020")
    for axis_line in (axis.xaxis.line, axis.yaxis.line, axis.zaxis.line):
        axis_line.set_color("#202020")
    axis.set_title(
        f"Fixed-grid DGSEM, t={float(table['time'][0]):g}",
        pad=18,
        fontsize=16,
        fontfamily="serif",
        fontweight="bold",
    )
    triad = figure.add_axes((0.80, 0.77, 0.16, 0.15))
    triad.set_xlim(0.0, 1.0)
    triad.set_ylim(0.0, 1.0)
    triad.axis("off")
    origin = (0.48, 0.22)
    for endpoint, label, label_position in (
        ((0.90, 0.48), "X", (0.94, 0.50)),
        ((0.08, 0.48), "Y", (0.02, 0.50)),
        ((0.48, 0.92), "Z", (0.48, 0.97)),
    ):
        triad.annotate(
            "",
            xy=endpoint,
            xytext=origin,
            arrowprops={"arrowstyle": "-", "color": "#111111", "linewidth": 1.8},
        )
        triad.text(
            *label_position,
            label,
            ha="center",
            va="center",
            fontsize=12,
            fontfamily="serif",
            fontweight="bold",
        )
    figure.text(
        0.5,
        0.09,
        "3D Pressure contours (30 levels)",
        ha="center",
        fontsize=16,
        fontfamily="serif",
        fontweight="bold",
    )
    save_figure(figure, path, dpi)


def plot_cylindrical_diagnostics(
    table: np.ndarray, path: Path, dpi: int
) -> None:
    panels = (
        ("density_mean", r"Mean density $\rho$", "viridis", False),
        ("pressure_mean", r"Mean pressure $p$", "magma", False),
        (
            "cylindrical_radial_velocity_mean",
            r"Mean radial velocity $u_R$",
            "RdBu_r",
            True,
        ),
        ("axial_velocity_mean", r"Mean axial velocity $u_z$", "RdBu_r", True),
        ("alpha_mean", r"Mean shock indicator $\alpha$", "inferno", False),
        ("azimuthal_velocity_rms", r"Azimuthal RMS $u_\phi$", "cividis", False),
    )
    figure, axes = plt.subplots(2, 3, figsize=(16.0, 8.5), constrained_layout=True)
    for axis, (field, label, color_map, symmetric) in zip(axes.flat, panels):
        r_edges, z_edges, values = cylindrical_grid(table, field)
        norm = symmetric_norm(values) if symmetric else finite_norm(values)
        image = axis.pcolormesh(
            r_edges, z_edges, values, cmap=color_map, norm=norm, shading="flat"
        )
        colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.84)
        colorbar.set_label(label)
        axis.set_xlabel(r"Cylindrical radius $R$")
        axis.set_ylabel("z")
        axis.set_xlim(0.0, float(r_edges[-1]))
        axis.set_ylim(0.0, 1.0)
        axis.set_aspect("equal")
        axis.set_title(label)
    figure.suptitle(
        f"Quadrature-weighted cylindrical-bin diagnostics, t={float(table['time'][0]):g}",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_initial_final_cylindrical(
    initial: np.ndarray, final: np.ndarray, path: Path, dpi: int
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 8.0), constrained_layout=True)
    for row, (table, title) in enumerate(((initial, "Initial"), (final, "Final"))):
        for column, (field, label, color_map) in enumerate(
            (("density_mean", r"Density $\rho$", "viridis"),
             ("pressure_mean", r"Pressure $p$", "magma"))
        ):
            r_edges, z_edges, values = cylindrical_grid(table, field)
            image = axes[row, column].pcolormesh(
                r_edges, z_edges, values, cmap=color_map, shading="flat"
            )
            colorbar = figure.colorbar(
                image, ax=axes[row, column], pad=0.025, shrink=0.84
            )
            colorbar.set_label(label)
            axes[row, column].set_xlabel(r"Cylindrical radius $R$")
            axes[row, column].set_ylabel("z")
            axes[row, column].set_ylim(0.0, 1.0)
            axes[row, column].set_aspect("equal")
            axes[row, column].set_title(f"{title} {label.lower()}")
    figure.suptitle("Initial and final cylindrical-bin fields", fontsize=14)
    save_figure(figure, path, dpi)


def plot_flow_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.1), constrained_layout=True)
    axes[0, 0].plot(time, history["overpressure_extent_from_center"])
    axes[0, 0].set_ylabel("Overpressure extent from initial center")
    axes[0, 1].plot(time, history["minimum_pressure"], label=r"$p_{min}$")
    axes[0, 1].plot(time, history["maximum_pressure"], label=r"$p_{max}$")
    axes[0, 1].set_ylabel("Pressure extrema")
    axes[0, 1].legend(frameon=False)
    axes[1, 0].plot(time, history["minimum_density"], label=r"$\rho_{min}$")
    axes[1, 0].plot(time, history["maximum_density"], label=r"$\rho_{max}$")
    axes[1, 0].set_ylabel("Density extrema")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].plot(time, history["maximum_mach"], label=r"$M_{max}$")
    axes[1, 1].plot(time, history["maximum_velocity"], label=r"$|u|_{max}$")
    axes[1, 1].set_ylabel("Maximum flow scale")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Parallel-wall blast flow history", fontsize=15)
    save_figure(figure, path, dpi)


def plot_wall_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.1), constrained_layout=True)
    for prefix, label, color in (
        ("lower_wall", "lower wall z=0", "#0072B2"),
        ("upper_wall", "upper wall z=1", "#D55E00"),
    ):
        axes[0, 0].plot(time, history[f"{prefix}_pressure_max"], color=color, label=label)
        axes[0, 1].plot(time, history[f"{prefix}_pressure_min"], color=color, label=label)
        axes[1, 0].plot(time, history[f"{prefix}_pressure_mean"], color=color, label=label)
    axes[0, 0].set_ylabel("Maximum wall pressure")
    axes[0, 1].set_ylabel("Minimum wall pressure")
    axes[1, 0].set_ylabel("Area-weighted mean wall pressure")
    for axis in axes.flat[:3]:
        axis.legend(frameon=False, fontsize=8)
    axes[1, 1].plot(time, history["axial_velocity_min"], label=r"$u_{z,min}$")
    axes[1, 1].plot(time, history["axial_velocity_max"], label=r"$u_{z,max}$")
    axes[1, 1].set_ylabel("Axial velocity extrema")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Reflecting-wall interaction history", fontsize=15)
    save_figure(figure, path, dpi)


def plot_run_diagnostics(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.1), constrained_layout=True)
    axes[0, 0].plot(time, history["alpha_mean"], label=r"mean $\alpha$")
    axes[0, 0].plot(time, history["alpha_max"], label=r"max $\alpha$")
    axes[0, 0].set_ylabel("Shock indicator")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(time, 100.0 * history["troubled_fraction"])
    axes[0, 1].set_ylabel("Troubled elements (%)")
    axes[1, 0].plot(time, history["limited_elements"], label="limited")
    axes[1, 0].plot(
        time, history["pressure_limited_elements"], "--", label="pressure limited"
    )
    axes[1, 0].plot(
        time, history["positivity_failed_elements"], ":", label="positivity failed"
    )
    axes[1, 0].set_ylabel("Elements per reported stage")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].semilogy(
        time,
        np.maximum(history["azimuthal_velocity_rms"], 1.0e-16),
        label=r"RMS $|u_\phi|$",
    )
    axes[1, 1].semilogy(
        time,
        np.maximum(history["azimuthal_velocity_max"], 1.0e-16),
        label=r"max $|u_\phi|$",
    )
    axes[1, 1].set_ylabel("Azimuthal velocity")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Shock-capturing and cylindrical-symmetry diagnostics", fontsize=15)
    save_figure(figure, path, dpi)


def plot_conservation(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    floor = np.finfo(float).eps
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 4.7), constrained_layout=True)
    axes[0].semilogy(
        time, np.maximum(np.abs(history["mass_change"]), floor), label="mass"
    )
    axes[0].semilogy(
        time, np.maximum(np.abs(history["energy_change"]), floor), label="energy"
    )
    axes[0].set_ylabel("Absolute global-integral change")
    axes[0].legend(frameon=False)
    for field, label, color, style in (
        ("momentum_x_change", r"$\Delta P_x$", "#0072B2", "-"),
        ("momentum_y_change", r"$\Delta P_y$", "#D55E00", "--"),
        ("momentum_z_change", r"$\Delta P_z$", "#009E73", ":"),
    ):
        axes[1].plot(time, history[field], color=color, linestyle=style, label=label)
    axes[1].set_ylabel("Momentum change")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set_xlabel("Time")
    figure.suptitle(
        "Quarter-domain integral history\n"
        "Wall forces change momentum; x/y outflow can change mass and energy",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def build_summary(
    snapshot: common.Snapshot,
    history_path: Path,
    profile_path: Path,
    history: np.ndarray,
) -> dict:
    final = {name: float(history[name][-1]) for name in history.dtype.names or ()}
    return {
        "case": "Du et al. Section 3.2.2 parallel-wall spherical Riemann problem",
        "reference": {
            "article": (
                "Du, Yuan and Wang, A High-Order Modified Finite Volume WENO "
                "Method on 3D Cartesian Grids, Communications in Computational "
                "Physics 26 (2019), Section 3.2.2 and Figure 3"
            ),
            "url": REFERENCE_URL,
            "plot_note": (
                "The paper-style plots use 30 equally spaced pressure contours "
                "from 0.781 to 1.475 on a 3D boundary-plane view and the y=0 x-z slice."
            ),
        },
        "method_note": "Fixed-grid DGSEM result; the paper uses FV WENO-Z7 with RK7.",
        "source_snapshot": str(snapshot.pvtu_path),
        "history_csv": str(history_path),
        "cylindrical_profile_csv": str(profile_path),
        "step": snapshot.step,
        "time": snapshot.time,
        "mpi_ranks": snapshot.mpi_ranks,
        "point_samples": snapshot.point_count,
        "visualization_cells": snapshot.cell_count,
        "bounds": snapshot.bounds,
        "configuration": {
            "mesh": [75, 75, 50],
            "polynomial_degree": 3,
            "gamma": 1.4,
            "domain": [[0.0, 1.5], [0.0, 1.5], [0.0, 1.0]],
            "sphere_center": [0.0, 0.0, 0.4],
            "sphere_radius": 0.2,
            "inner_state": {"density": 1.0, "pressure": 5.0},
            "outer_state": {"density": 1.0, "pressure": 1.0},
        },
        "paper_pressure_levels": {
            "minimum": float(PAPER_PRESSURE_LEVELS[0]),
            "maximum": float(PAPER_PRESSURE_LEVELS[-1]),
            "count": int(PAPER_PRESSURE_LEVELS.size),
        },
        "field_ranges": snapshot.field_ranges,
        "final_history_row": final,
        "interpretation_notes": [
            "The overpressure extent is a threshold proxy, not a unique reflected-shock radius.",
            "Cylindrical-bin standard deviations include variation across finite R-z bins.",
            "Mass and energy may leave through the x/y outflow boundaries; wall forces change momentum.",
        ],
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 3D MPI parallel-wall blast output following Du et al. Figure 3."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-tag", default="parallel_wall_blast_mpi_batch001")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    common.configure_plot_style()
    input_dir = args.input_dir.expanduser().resolve()
    pvtu_path, history_path, initial_profile_path, final_profile_path = discover_job(
        input_dir
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else pvtu_path.parent.parent / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {pvtu_path}", flush=True)
    snapshot = aggregate_snapshot(pvtu_path)
    history = common.load_table(history_path)
    initial_profile = load_cylindrical_table(initial_profile_path)
    final_profile = load_cylindrical_table(final_profile_path)
    tag = args.output_tag
    outputs = {
        "paper_style": output_dir / f"{tag}_du2019_figure3_style.png",
        "paper_corner_3d": output_dir / f"{tag}_du2019_3d_pressure_corner.png",
        "paper_xz": output_dir / f"{tag}_pressure_xz_30_contours.png",
        "pressure_full": output_dir / f"{tag}_pressure_xz_full_range.png",
        "xz_overview": output_dir / f"{tag}_xz_field_overview.png",
        "wall_pressure": output_dir / f"{tag}_wall_pressure.png",
        "pressure_slices": output_dir / f"{tag}_orthogonal_pressure_slices.png",
        "density_xz": output_dir / f"{tag}_density_xz.png",
        "schlieren_xz": output_dir / f"{tag}_density_gradient_schlieren_xz.png",
        "cylindrical": output_dir / f"{tag}_cylindrical_diagnostics.png",
        "initial_final": output_dir / f"{tag}_initial_final_cylindrical.png",
        "flow_history": output_dir / f"{tag}_flow_history.png",
        "wall_history": output_dir / f"{tag}_wall_history.png",
        "run_diagnostics": output_dir / f"{tag}_run_diagnostics.png",
        "conservation": output_dir / f"{tag}_conservation_history.png",
        "summary": output_dir / f"{tag}_summary.json",
    }

    plot_paper_style(snapshot, outputs["paper_style"], args.dpi)
    plot_paper_corner_3d_pressure(
        final_profile, outputs["paper_corner_3d"], args.dpi
    )
    plot_paper_xz_contours(snapshot, outputs["paper_xz"], args.dpi)
    plot_pressure_full_range(snapshot, outputs["pressure_full"], args.dpi)
    plot_xz_overview(snapshot, outputs["xz_overview"], args.dpi)
    plot_wall_pressure(snapshot, outputs["wall_pressure"], args.dpi)
    plot_pressure_slices(snapshot, outputs["pressure_slices"], args.dpi)
    plot_density_xz(snapshot, outputs["density_xz"], args.dpi)
    plot_schlieren_xz(snapshot, outputs["schlieren_xz"], args.dpi)
    plot_cylindrical_diagnostics(final_profile, outputs["cylindrical"], args.dpi)
    plot_initial_final_cylindrical(
        initial_profile, final_profile, outputs["initial_final"], args.dpi
    )
    plot_flow_history(history, outputs["flow_history"], args.dpi)
    plot_wall_history(history, outputs["wall_history"], args.dpi)
    plot_run_diagnostics(history, outputs["run_diagnostics"], args.dpi)
    plot_conservation(history, outputs["conservation"], args.dpi)

    summary = build_summary(snapshot, history_path, final_profile_path, history)
    summary["generated_files"] = [str(path) for path in outputs.values()]
    outputs["summary"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} files to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
