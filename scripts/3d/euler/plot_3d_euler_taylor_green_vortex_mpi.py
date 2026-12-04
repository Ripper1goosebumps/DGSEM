#!/usr/bin/env python3

"""Post-process the 3D MPI inviscid Taylor-Green vortex problem.

The primary plots follow Figures 3--6 of Shu et al., Journal of Scientific
Computing 24 (2005): plane cut-away views of the local enstrophy and kinetic
energy fields at t=3 and t=5.  The solver uses DGSEM rather than the Fourier
and WENO discretizations in the paper, so the figures are comparisons of
physical fields and plotting conventions, not method-identical reproductions.

Only points on the nine planes x/y/z = 0, pi/2, pi are retained while each
MPI VTU shard is read.  This keeps the memory footprint small even for the
64^3, degree-three production output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

import plot_3d_euler_spherical_riemann_mpi as common


PI = math.pi
MID = 0.5 * PI
DISPLAY_BOX_ASPECT = (1.28, 0.72, 1.0)
FIELDS = ("enstrophy_density", "kinetic_energy_density")
PLANE_DEFINITIONS = {
    "x0": (0, 0.0, 1, 2, "y", "z"),
    "xmid": (0, MID, 1, 2, "y", "z"),
    "xmax": (0, PI, 1, 2, "y", "z"),
    "y0": (1, 0.0, 0, 2, "x", "z"),
    "ymid": (1, MID, 0, 2, "x", "z"),
    "ymax": (1, PI, 0, 2, "x", "z"),
    "z0": (2, 0.0, 0, 1, "x", "y"),
    "zmid": (2, MID, 0, 1, "x", "y"),
    "zmax": (2, PI, 0, 1, "x", "y"),
}

# Six visible walls form the requested cut-away.  The three x-normal walls
# split the view into two columns, y=pi closes the rear, and z=0 and z=pi/2
# form the lower and middle horizontal layers.  The y=pi/2 section is omitted
# and the top z=pi remains open.  All surface cells are depth-sorted together
# to avoid whole-surface painter-order artifacts.
CUTAWAY_PATCHES = (
    ("ymax", 0.0, PI, 0.0, PI),
    ("x0", 0.0, PI, 0.0, PI),
    ("xmid", 0.0, PI, 0.0, PI),
    ("xmax", 0.0, PI, 0.0, PI),
    ("z0", 0.0, PI, 0.0, PI),
    ("zmid", 0.0, PI, 0.0, PI),
)
FIELD_LEVEL_COUNTS = {
    "enstrophy_density": 10,
    "kinetic_energy_density": 11,
}
REFERENCE_DOI = "https://doi.org/10.1007/s10915-004-5407-y"


@dataclass
class CutawaySnapshot:
    step: int
    time: float
    pvtu_path: Path
    mpi_ranks: int
    point_count: int
    cell_count: int
    bounds: list[list[float]]
    field_ranges: dict[str, list[float]]
    planes: dict[str, common.PlaneGrid]


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#222222",
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linewidth": 0.55,
            "font.size": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )


def shu_colormap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "shu2005",
        (
            (0.00, "#2058a8"),
            (0.16, "#3fa8c9"),
            (0.34, "#65be72"),
            (0.53, "#d3d83b"),
            (0.68, "#f2a02d"),
            (0.80, "#e64b35"),
            (0.91, "#d34a9b"),
            (1.00, "#8f1d67"),
        ),
        N=256,
    )


def field_levels(
    snapshot: CutawaySnapshot,
    field: str,
    plane_names: tuple[str, ...],
) -> np.ndarray:
    maximum = max(
        float(np.nanmax(snapshot.planes[name].fields[field]))
        for name in dict.fromkeys(plane_names)
    )
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError(f"Invalid displayed maximum for {field}: {maximum}")
    return np.linspace(0.0, maximum, FIELD_LEVEL_COUNTS[field])


def discover_inputs(input_dir: Path) -> tuple[Path, list[Path]]:
    histories = sorted(input_dir.rglob("taylor_green_3d_mpi_history.csv"))
    if len(histories) != 1:
        raise FileNotFoundError(
            "Expected exactly one taylor_green_3d_mpi_history.csv below "
            f"{input_dir}, found {len(histories)}"
        )
    job_dir = histories[0].parent
    snapshots = sorted(
        job_dir.glob("taylor_green_3d_step_*.pvtu"), key=common.step_from_path
    )
    if not snapshots:
        raise FileNotFoundError(f"No Taylor-Green PVTU snapshots in {job_dir}")
    return histories[0], snapshots


def snapshot_time(pvtu_path: Path) -> float:
    root = ET.parse(pvtu_path).getroot()
    source = root.find(".//Piece")
    if source is None or source.get("Source") is None:
        raise ValueError(f"No MPI piece in {pvtu_path}")
    shard = pvtu_path.parent / str(source.get("Source"))
    _, _, time_value, _ = common.read_vtu_shard(shard, set())
    if time_value is None:
        raise ValueError(f"No TimeValue in {shard}")
    return time_value


def select_snapshots(paths: list[Path]) -> list[Path]:
    timed = [(snapshot_time(path), path) for path in paths]
    selected: list[Path] = []
    for target in (3.0, 5.0):
        time_value, path = min(timed, key=lambda item: abs(item[0] - target))
        if not np.isclose(time_value, target, atol=1.0e-10, rtol=0.0):
            raise ValueError(
                f"No t={target:g} snapshot; closest is t={time_value:g} ({path.name})"
            )
        selected.append(path)
    return selected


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
        missing = int(np.count_nonzero(counts == 0))
        raise ValueError(f"Plane {name} has {missing} missing Cartesian samples")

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


def aggregate_snapshot(pvtu_path: Path) -> CutawaySnapshot:
    root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid MPI pieces in {pvtu_path}")

    available = {
        str(node.get("Name"))
        for node in root.findall(".//PPointData/PDataArray")
        if node.get("Name")
    }
    missing = sorted(set(FIELDS).difference(available))
    if missing:
        raise ValueError(f"Missing PVTU point fields: {', '.join(missing)}")

    buffers = {
        name: {
            "horizontal": [],
            "vertical": [],
            "fields": {field: [] for field in FIELDS},
        }
        for name in PLANE_DEFINITIONS
    }
    bounds_min = np.full(3, np.inf)
    bounds_max = np.full(3, -np.inf)
    field_min = {field: np.inf for field in FIELDS}
    field_max = {field: -np.inf for field in FIELDS}
    point_count = 0
    cell_count = 0
    time_value: float | None = None
    tolerance = 5.0e-11

    for shard_index, source in enumerate(sources):
        shard_path = pvtu_path.parent / str(source)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard_path}")
        points, fields, shard_time, shard_cells = common.read_vtu_shard(
            shard_path, set(FIELDS)
        )

        for name, definition in PLANE_DEFINITIONS.items():
            normal_axis, coordinate, horizontal_axis, vertical_axis, _, _ = definition
            selected = np.isclose(
                points[:, normal_axis], coordinate, rtol=0.0, atol=tolerance
            )
            selected &= points[:, horizontal_axis] <= PI + tolerance
            selected &= points[:, vertical_axis] <= PI + tolerance
            selected &= points[:, horizontal_axis] >= -tolerance
            selected &= points[:, vertical_axis] >= -tolerance
            if not np.any(selected):
                continue
            buffers[name]["horizontal"].append(
                points[selected, horizontal_axis].copy()
            )
            buffers[name]["vertical"].append(points[selected, vertical_axis].copy())
            for field in FIELDS:
                buffers[name]["fields"][field].append(fields[field][selected].copy())

        bounds_min = np.minimum(bounds_min, np.min(points, axis=0))
        bounds_max = np.maximum(bounds_max, np.max(points, axis=0))
        for field in FIELDS:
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
                f"  {pvtu_path.name}: loaded {shard_index + 1:4d}/{len(sources)} shards",
                flush=True,
            )

    if time_value is None:
        raise ValueError(f"No TimeValue in {pvtu_path}")
    planes = {
        name: finalize_plane(name, definition[1], buffers[name])
        for name, definition in PLANE_DEFINITIONS.items()
    }
    return CutawaySnapshot(
        step=common.step_from_path(pvtu_path),
        time=time_value,
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        point_count=point_count,
        cell_count=cell_count,
        bounds=[[float(bounds_min[i]), float(bounds_max[i])] for i in range(3)],
        field_ranges={
            field: [float(field_min[field]), float(field_max[field])]
            for field in FIELDS
        },
        planes=planes,
    )


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def plane_patch(
    plane: common.PlaneGrid,
    field: str,
    h_min: float,
    h_max: float,
    v_min: float,
    v_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_mask = (plane.horizontal >= h_min - 1.0e-12) & (
        plane.horizontal <= h_max + 1.0e-12
    )
    v_mask = (plane.vertical >= v_min - 1.0e-12) & (
        plane.vertical <= v_max + 1.0e-12
    )
    horizontal = plane.horizontal[h_mask]
    vertical = plane.vertical[v_mask]
    values = plane.fields[field][np.ix_(v_mask, h_mask)]
    return horizontal, vertical, values


def plane_xyz(
    name: str, horizontal: np.ndarray, vertical: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_grid, v_grid = np.meshgrid(horizontal, vertical)
    normal_axis, coordinate, horizontal_axis, vertical_axis, _, _ = (
        PLANE_DEFINITIONS[name]
    )
    coordinates = [np.empty_like(h_grid) for _ in range(3)]
    coordinates[normal_axis].fill(coordinate)
    coordinates[horizontal_axis] = h_grid
    coordinates[vertical_axis] = v_grid
    return coordinates[0], coordinates[1], coordinates[2]


def resample_rectilinear(
    horizontal: np.ndarray,
    vertical: np.ndarray,
    values: np.ndarray,
    factor: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly densify one plotting plane without filtering its data."""
    horizontal_dense = np.linspace(
        float(horizontal[0]), float(horizontal[-1]), factor * (horizontal.size - 1) + 1
    )
    vertical_dense = np.linspace(
        float(vertical[0]), float(vertical[-1]), factor * (vertical.size - 1) + 1
    )
    along_horizontal = np.vstack(
        [np.interp(horizontal_dense, horizontal, row) for row in values]
    )
    dense_values = np.column_stack(
        [
            np.interp(vertical_dense, vertical, along_horizontal[:, column])
            for column in range(horizontal_dense.size)
        ]
    )
    return horizontal_dense, vertical_dense, dense_values


def surface_facecolors(
    name: str,
    horizontal: np.ndarray,
    vertical: np.ndarray,
    values: np.ndarray,
    levels: np.ndarray,
    color_map: LinearSegmentedColormap,
    norm: BoundaryNorm,
) -> np.ndarray:
    """Rasterize contour bands and lines into one opaque wall texture."""
    corners = (
        values[:-1, :-1],
        values[1:, :-1],
        values[:-1, 1:],
        values[1:, 1:],
    )
    cell_values = 0.25 * sum(corners)
    colors = color_map(norm(cell_values))
    cell_minimum = np.minimum.reduce(corners)
    cell_maximum = np.maximum.reduce(corners)
    line_mask = np.zeros(cell_values.shape, dtype=bool)
    for level in levels[1:-1]:
        line_mask |= (cell_minimum <= level) & (cell_maximum >= level)

    # Wall borders and cavity-divider edges belong to the surface texture, so
    # nearer opaque walls correctly hide lines on the middle and rear walls.
    line_mask[[0, -1], :] = True
    line_mask[:, [0, -1]] = True
    if name.startswith("x"):
        middle = int(np.argmin(np.abs(vertical - MID)))
        line_mask[max(middle - 1, 0) : min(middle + 1, line_mask.shape[0]), :] = True
    elif name.startswith("z"):
        middle = int(np.argmin(np.abs(horizontal - MID)))
        line_mask[:, max(middle - 1, 0) : min(middle + 1, line_mask.shape[1])] = True
    elif name.startswith("y"):
        horizontal_middle = int(np.argmin(np.abs(horizontal - MID)))
        vertical_middle = int(np.argmin(np.abs(vertical - MID)))
        line_mask[
            max(vertical_middle - 1, 0) : min(vertical_middle + 1, line_mask.shape[0]),
            :,
        ] = True
        line_mask[
            :,
            max(horizontal_middle - 1, 0) : min(horizontal_middle + 1, line_mask.shape[1]),
        ] = True
    colors[line_mask, :3] = matplotlib.colors.to_rgb("#242424")
    colors[..., 3] = 1.0
    return colors


def surface_quads(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Return one quadrilateral per textured surface cell."""
    coordinates = np.stack((x, y, z), axis=-1)
    quads = np.stack(
        (
            coordinates[:-1, :-1],
            coordinates[:-1, 1:],
            coordinates[1:, 1:],
            coordinates[1:, :-1],
        ),
        axis=2,
    )
    return quads.reshape(-1, 4, 3)


def draw_front_opening_edges(axis: plt.Axes) -> None:
    edge_values = (0.0, MID, PI)
    for x_value in edge_values:
        axis.plot(
            (x_value, x_value),
            (0.0, 0.0),
            (0.0, PI),
            color="#141414",
            linewidth=0.9,
            zorder=12,
        )
    for z_value in edge_values:
        axis.plot(
            (0.0, PI),
            (0.0, 0.0),
            (z_value, z_value),
            color="#141414",
            linewidth=0.9,
            zorder=12,
        )


def draw_paper_axes(axis: plt.Axes) -> None:
    tick_length = 0.055 * PI
    label_options = {"fontsize": 8.5, "color": "#1a1a1a", "clip_on": False}

    # x and z share the left-front origin.  Draw the zero label only once.
    axis.plot((0.0, PI), (0.0, 0.0), (0.0, 0.0), color="#111111", lw=1.15)
    for value in (0.0, 1.0, 2.0, 3.0):
        axis.plot(
            (value, value),
            (0.0, tick_length),
            (0.0, 0.0),
            color="#111111",
            lw=0.75,
        )
        axis.text(
            value,
            -0.09 * PI,
            -0.025 * PI,
            f"{int(value)}",
            ha="center",
            va="top",
            **label_options,
        )
    axis.text(
        0.5 * PI,
        -0.21 * PI,
        -0.045 * PI,
        "x",
        ha="center",
        va="top",
        fontsize=10,
        clip_on=False,
    )

    # y=0 is located at the terminal point of the x axis.
    axis.plot((PI, PI), (0.0, PI), (0.0, 0.0), color="#111111", lw=1.15)
    for value in (0.0, 1.0, 2.0, 3.0):
        axis.plot(
            (PI - tick_length, PI),
            (value, value),
            (0.0, 0.0),
            color="#111111",
            lw=0.75,
        )
        axis.text(
            PI + 0.055 * PI,
            value,
            -0.02 * PI,
            f"{int(value)}",
            ha="left",
            va="top",
            **label_options,
        )
    axis.text(
        PI + 0.16 * PI,
        0.5 * PI,
        -0.04 * PI,
        "y",
        ha="left",
        va="center",
        fontsize=10,
        clip_on=False,
    )

    # The z axis is fixed to the left-front vertical edge.
    axis.plot((0.0, 0.0), (0.0, 0.0), (0.0, PI), color="#111111", lw=1.15)
    for value in (1.0, 2.0, 3.0):
        axis.plot(
            (0.0, tick_length),
            (0.0, 0.0),
            (value, value),
            color="#111111",
            lw=0.75,
        )
        axis.text(
            -0.065 * PI,
            0.0,
            value,
            f"{int(value)}",
            ha="right",
            va="center",
            **label_options,
        )
    axis.text2D(
        0.035,
        0.49,
        "z",
        transform=axis.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=10,
    )


def format_cutaway_axis(axis: plt.Axes) -> None:
    axis.set_xlim(0.0, PI)
    axis.set_ylim(0.0, PI)
    axis.set_zlim(0.0, PI)
    # Change only the projected proportions; physical limits and tick values
    # remain [0, pi] in every direction.
    axis.set_box_aspect(DISPLAY_BOX_ASPECT)
    axis.view_init(elev=22.0, azim=-62.0)
    axis.set_axis_off()
    draw_front_opening_edges(axis)
    draw_paper_axes(axis)


def draw_cutaway_panel(
    figure: plt.Figure,
    axis: plt.Axes,
    snapshot: CutawaySnapshot,
    field: str,
    levels: np.ndarray,
    color_map: LinearSegmentedColormap,
) -> None:
    norm = BoundaryNorm(levels, color_map.N, clip=True)
    all_quads: list[np.ndarray] = []
    all_facecolors: list[np.ndarray] = []
    for name, h_min, h_max, v_min, v_max in CUTAWAY_PATCHES:
        plane = snapshot.planes[name]
        horizontal, vertical, values = plane_patch(
            plane, field, h_min, h_max, v_min, v_max
        )
        horizontal, vertical, values = resample_rectilinear(
            horizontal, vertical, values
        )
        x, y, z = plane_xyz(name, horizontal, vertical)
        facecolors = surface_facecolors(
            name, horizontal, vertical, values, levels, color_map, norm
        )
        all_quads.append(surface_quads(x, y, z))
        all_facecolors.append(facecolors.reshape(-1, 4))

    surfaces = Poly3DCollection(
        np.concatenate(all_quads, axis=0),
        facecolors=np.concatenate(all_facecolors, axis=0),
        edgecolors="none",
        linewidths=0.0,
        antialiaseds=False,
        zsort="average",
    )
    axis.add_collection3d(surfaces)

    format_cutaway_axis(axis)
    scalar_map = cm.ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(levels)
    colorbar = figure.colorbar(scalar_map, ax=axis, shrink=0.64, pad=0.025)
    colorbar.set_ticks(levels)
    colorbar.ax.tick_params(labelsize=8)
    axis.set_title(f"t = {snapshot.time:g}", pad=8)


def plot_cutaway_comparison(
    snapshots: list[CutawaySnapshot],
    field: str,
    label: str,
    figure_numbers: str,
    path: Path,
    dpi: int,
) -> None:
    color_map = shu_colormap()
    figure = plt.figure(figsize=(15.5, 7.0))
    plane_names = tuple(name for name, *_ in CUTAWAY_PATCHES)
    for index, snapshot in enumerate(snapshots, start=1):
        axis = figure.add_subplot(1, 2, index, projection="3d", proj_type="ortho")
        levels = field_levels(snapshot, field, plane_names)
        draw_cutaway_panel(figure, axis, snapshot, field, levels, color_map)
    figure.suptitle(
        f"Taylor-Green vortex {label}: Shu et al. Figures {figure_numbers} style\n"
        r"DGSEM plane cut-away on $[0,\pi]^3$",
        fontsize=14,
        y=0.96,
    )
    figure.subplots_adjust(left=0.01, right=0.98, bottom=0.03, top=0.84, wspace=0.04)
    save_figure(figure, path, dpi)


def draw_midplane(
    figure: plt.Figure,
    axis: plt.Axes,
    snapshot: CutawaySnapshot,
    field: str,
    levels: np.ndarray,
    color_map: LinearSegmentedColormap,
) -> None:
    plane = snapshot.planes["zmid"]
    norm = BoundaryNorm(levels, color_map.N, clip=True)
    image = axis.contourf(
        plane.horizontal,
        plane.vertical,
        plane.fields[field],
        levels=levels,
        cmap=color_map,
        norm=norm,
        extend="neither",
    )
    axis.contour(
        plane.horizontal,
        plane.vertical,
        plane.fields[field],
        levels=levels,
        colors="#333333",
        linewidths=0.35,
        alpha=0.55,
    )
    axis.set_aspect("equal")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_xlim(0.0, PI)
    axis.set_ylim(0.0, PI)
    axis.set_xticks((0.0, MID, PI), ("0", r"$\pi/2$", r"$\pi$"))
    axis.set_yticks((0.0, MID, PI), ("0", r"$\pi/2$", r"$\pi$"))
    axis.set_title(f"t = {snapshot.time:g}")
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.87)
    colorbar.set_ticks(levels)


def plot_midplane_comparison(
    snapshots: list[CutawaySnapshot],
    field: str,
    label: str,
    path: Path,
    dpi: int,
) -> None:
    color_map = shu_colormap()
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.7), constrained_layout=True)
    for axis, snapshot in zip(axes, snapshots):
        levels = field_levels(snapshot, field, ("zmid",))
        draw_midplane(figure, axis, snapshot, field, levels, color_map)
    figure.suptitle(f"{label} on the z=pi/2 plane", fontsize=14)
    save_figure(figure, path, dpi)


def load_history(path: Path) -> np.ndarray:
    table = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if not table.size:
        raise ValueError(f"No history rows in {path}")
    return table


def positive_floor(values: np.ndarray) -> np.ndarray:
    magnitudes = np.abs(values)
    positive = magnitudes[magnitudes > 0.0]
    floor = float(np.min(positive)) * 0.5 if positive.size else 1.0e-16
    return np.where(magnitudes > 0.0, magnitudes, floor)


def plot_energy_history(history: np.ndarray, path: Path, dpi: int) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)
    time = history["time"]
    axes[0].plot(time, history["kinetic_energy_ratio"], color="#1768ac", lw=1.8)
    axes[0].axhline(1.0, color="#333333", lw=0.8, ls="--")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel(r"$K(t)/K(0)$")
    axes[0].set_title("Normalized kinetic energy")
    axes[1].plot(time, history["enstrophy_ratio"], color="#c44536", lw=1.8)
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel(r"$\mathcal{Z}(t)/\mathcal{Z}(0)$")
    axes[1].set_title("Normalized enstrophy")
    figure.suptitle("Taylor-Green vortex integral histories", fontsize=14)
    save_figure(figure, path, dpi)


def plot_stability_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.0), constrained_layout=True)
    axes[0, 0].plot(time, history["vorticity_max"], color="#7f3c8d", lw=1.6)
    axes[0, 0].set_ylabel(r"$\max |\omega|$")
    axes[0, 0].set_title("Maximum vorticity")
    axes[0, 1].semilogy(
        time, positive_floor(history["divergence_rms"]), color="#11a579", lw=1.6
    )
    axes[0, 1].set_ylabel(r"RMS$(\nabla\cdot u)$")
    axes[0, 1].set_title("Velocity divergence")
    axes[1, 0].plot(time, history["minimum_density"], label="minimum", lw=1.5)
    axes[1, 0].plot(time, history["maximum_density"], label="maximum", lw=1.5)
    axes[1, 0].set_ylabel(r"Density $\rho$")
    axes[1, 0].set_title("Density bounds")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].plot(time, history["minimum_pressure"], label="minimum", lw=1.5)
    axes[1, 1].plot(time, history["maximum_pressure"], label="maximum", lw=1.5)
    axes[1, 1].set_ylabel(r"Pressure $p$")
    axes[1, 1].set_title("Pressure bounds")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Taylor-Green vortex stability diagnostics", fontsize=14)
    save_figure(figure, path, dpi)


def plot_conservation_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)
    axes[0].semilogy(
        time,
        positive_floor(history["mass_change"]),
        label=r"$|\Delta M|$",
        lw=1.5,
    )
    axes[0].semilogy(
        time,
        positive_floor(history["energy_change"]),
        label=r"$|\Delta E|$",
        lw=1.5,
    )
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Absolute change")
    axes[0].set_title("Mass and total-energy conservation")
    axes[0].legend(frameon=False)
    for field, label in (
        ("momentum_x_change", r"$\Delta P_x$"),
        ("momentum_y_change", r"$\Delta P_y$"),
        ("momentum_z_change", r"$\Delta P_z$"),
    ):
        axes[1].plot(time, history[field], label=label, lw=1.4)
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Momentum change")
    axes[1].set_title("Momentum conservation")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[1].legend(frameon=False)
    figure.suptitle("Taylor-Green vortex conservation histories", fontsize=14)
    save_figure(figure, path, dpi)


def write_summary(
    path: Path,
    history_path: Path,
    history: np.ndarray,
    snapshots: list[CutawaySnapshot],
    outputs: dict[str, Path],
) -> None:
    final = history[-1]
    payload = {
        "case": "taylor_green_vortex_3d_mpi",
        "reference": {
            "paper": "Shu et al., Journal of Scientific Computing 24 (2005)",
            "doi": REFERENCE_DOI,
            "figures_followed": [3, 4, 5, 6],
            "comparison_note": (
                "The paper uses Fourier/WENO data; these plots show DGSEM data "
                "with the same t=3/t=5 field and color-scale conventions."
            ),
        },
        "history_file": str(history_path),
        "history_rows": int(history.size),
        "final_history": {
            name: float(final[name])
            for name in (
                "step",
                "time",
                "kinetic_energy",
                "kinetic_energy_ratio",
                "enstrophy",
                "enstrophy_ratio",
                "vorticity_max",
                "divergence_rms",
                "minimum_density",
                "maximum_density",
                "minimum_pressure",
                "maximum_pressure",
                "maximum_mach",
                "mass_change",
                "energy_change",
            )
        },
        "snapshots": [
            {
                "step": snapshot.step,
                "time": snapshot.time,
                "pvtu": str(snapshot.pvtu_path),
                "mpi_ranks": snapshot.mpi_ranks,
                "points_in_all_shards": snapshot.point_count,
                "cells_in_all_shards": snapshot.cell_count,
                "bounds": snapshot.bounds,
                "field_ranges": snapshot.field_ranges,
                "plane_shapes": {
                    name: list(plane.fields["enstrophy_density"].shape)
                    for name, plane in snapshot.planes.items()
                },
            }
            for snapshot in snapshots
        ],
        "outputs": {name: str(output) for name, output in outputs.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plot_style()
    input_dir = args.input_dir.resolve()
    history_path, all_snapshots = discover_inputs(input_dir)
    selected_paths = select_snapshots(all_snapshots)
    print(f"History: {history_path}", flush=True)
    print("Selected snapshots:", flush=True)
    for path in selected_paths:
        print(f"  {path}", flush=True)

    snapshots = [aggregate_snapshot(path) for path in selected_paths]
    history = load_history(history_path)
    output_dir = args.output_dir.resolve()
    batch_label = "".join(character for character in input_dir.name if character.isalnum())
    tag = f"taylor_green_vortex_3d_mpi_{batch_label}"
    outputs = {
        "enstrophy_cutaway": output_dir / f"{tag}_shu_fig3_4_enstrophy_cutaway_t3_t5.png",
        "kinetic_energy_cutaway": output_dir / f"{tag}_shu_fig5_6_kinetic_energy_cutaway_t3_t5.png",
        "enstrophy_midplane": output_dir / f"{tag}_enstrophy_zmid_t3_t5.png",
        "kinetic_energy_midplane": output_dir / f"{tag}_kinetic_energy_zmid_t3_t5.png",
        "energy_history": output_dir / f"{tag}_energy_enstrophy_history.png",
        "stability_history": output_dir / f"{tag}_stability_history.png",
        "conservation_history": output_dir / f"{tag}_conservation_history.png",
    }

    plot_cutaway_comparison(
        snapshots,
        "enstrophy_density",
        r"enstrophy density $\Omega=|\nabla\times u|^2/2$",
        "3-4",
        outputs["enstrophy_cutaway"],
        args.dpi,
    )
    plot_cutaway_comparison(
        snapshots,
        "kinetic_energy_density",
        r"kinetic-energy density $K=\rho|u|^2/2$",
        "5-6",
        outputs["kinetic_energy_cutaway"],
        args.dpi,
    )
    plot_midplane_comparison(
        snapshots,
        "enstrophy_density",
        r"Enstrophy density $\Omega=|\nabla\times u|^2/2$",
        outputs["enstrophy_midplane"],
        args.dpi,
    )
    plot_midplane_comparison(
        snapshots,
        "kinetic_energy_density",
        r"Kinetic-energy density $K=\rho|u|^2/2$",
        outputs["kinetic_energy_midplane"],
        args.dpi,
    )
    plot_energy_history(history, outputs["energy_history"], args.dpi)
    plot_stability_history(history, outputs["stability_history"], args.dpi)
    plot_conservation_history(history, outputs["conservation_history"], args.dpi)
    summary_path = output_dir / f"{tag}_plot_summary.json"
    write_summary(summary_path, history_path, history, snapshots, outputs)

    print("Generated:", flush=True)
    for path in (*outputs.values(), summary_path):
        print(f"  {path}", flush=True)


if __name__ == "__main__":
    main()
