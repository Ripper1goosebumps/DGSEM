#!/usr/bin/env python3

"""Post-process the 3D pressure-equilibrium material-contact MPI case.

The final rank-local VTU pieces are reconstructed on their Cartesian output
grid.  The script checks the advected helium sphere center, spherical shape,
interface thickness, centerline mass-fraction profiles, pressure-equilibrium
invariants, and the error/conservation histories written to CSV.
"""

from __future__ import annotations

import argparse
import csv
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
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import map_coordinates

import plot_3d_euler_spherical_riemann_mpi as vtk_common


FIELDS = (
    "density",
    "pressure_theta",
    "temperature",
    "Y_He",
    "theta",
    "closure_mismatch",
    "pressure_EOS",
    "alpha",
)
EXPECTED_CENTER = np.array([0.35, 0.45, 0.55], dtype=float)
EXPECTED_RADIUS = 0.2
THETA_AIR = 1.0 / (1.4 - 1.0)
THETA_HELIUM = 1.0 / (5.0 / 3.0 - 1.0)
HELIUM_GAS_CONSTANT_RATIO = 2077.0 / 287.0


@dataclass
class ContactVolume:
    time: float
    pvtu_path: Path
    mpi_ranks: int
    point_count: int
    cell_count: int
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    fields: dict[str, np.ndarray]
    field_ranges: dict[str, list[float]]


@dataclass
class GeometryAnalysis:
    field_name: str
    interface_label: str
    weighted_center: np.ndarray
    threshold_center: np.ndarray
    center_shift: float
    threshold_center_shift: float
    threshold_volume: float
    equivalent_radius: float
    interface_radii: np.ndarray
    interface_thicknesses_10_90: np.ndarray
    mean_radius: float
    radius_std: float
    radius_min: float
    radius_max: float
    relative_radius_std: float
    mean_radius_error: float
    mean_thickness_10_90: float
    thickness_std_10_90: float
    thickness_min_10_90: float
    thickness_max_10_90: float
    angular_profile_scatter: float
    radial_coordinate: np.ndarray
    radial_mean: np.ndarray
    radial_std: np.ndarray
    axis_profiles: dict[str, tuple[np.ndarray, np.ndarray]]
    axis_r50: dict[str, float]
    axis_thickness_10_90: dict[str, float]
    vtk_l1_error: float
    diffuse_mixing_measure: float
    threshold_shape_error: float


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


def discover_inputs(input_dir: Path) -> tuple[Path, Path]:
    histories = sorted(input_dir.rglob("pressure_equilibrium_contact_3d_mpi_history.csv"))
    if len(histories) != 1:
        raise FileNotFoundError(
            "Expected exactly one pressure_equilibrium_contact_3d_mpi_history.csv "
            f"below {input_dir}, found {len(histories)}"
        )
    pvtu = histories[0].with_name("pressure_equilibrium_contact_final.pvtu")
    if not pvtu.is_file():
        raise FileNotFoundError(pvtu)
    return histories[0], pvtu


def load_history(path: Path) -> np.ndarray:
    history = np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    )
    if not history.size:
        raise ValueError(f"No rows in {path}")
    return history


def aggregate_volume(pvtu_path: Path, history: np.ndarray) -> ContactVolume:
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

    final = history[-1]
    degree = int(final["degree"])
    nx = int(final["num_elements_x"]) * degree + 1
    ny = int(final["num_elements_y"]) * degree + 1
    nz = int(final["num_elements_z"]) * degree + 1
    grid_size = nx * ny * nz
    counts = np.zeros(grid_size, dtype=np.int32)
    sums = {name: np.zeros(grid_size, dtype=np.float64) for name in FIELDS}
    field_min = {name: np.inf for name in FIELDS}
    field_max = {name: -np.inf for name in FIELDS}
    time_value: float | None = None
    point_count = 0
    cell_count = 0

    for shard_index, source in enumerate(sources):
        shard = pvtu_path.parent / str(source)
        if not shard.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard}")
        points, fields, shard_time, shard_cells = vtk_common.read_vtu_shard(
            shard, set(FIELDS)
        )
        ix = np.clip(np.rint(points[:, 0] * (nx - 1)).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.rint(points[:, 1] * (ny - 1)).astype(np.int64), 0, ny - 1)
        iz = np.clip(np.rint(points[:, 2] * (nz - 1)).astype(np.int64), 0, nz - 1)
        flat_index = (iz * ny + iy) * nx + ix
        np.add.at(counts, flat_index, 1)
        for name in FIELDS:
            np.add.at(sums[name], flat_index, fields[name])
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
                f"  loaded {shard_index + 1:4d}/{len(sources)} MPI shards",
                flush=True,
            )

    if time_value is None:
        raise ValueError(f"No TimeValue in {pvtu_path}")
    if np.any(counts == 0):
        raise ValueError(
            f"Reconstructed volume has {np.count_nonzero(counts == 0)} missing nodes"
        )
    fields = {
        name: (sums[name] / counts).reshape(nz, ny, nx) for name in FIELDS
    }
    phi_unclipped = (THETA_AIR - fields["theta"]) / (
        THETA_AIR - THETA_HELIUM
    )
    fields["phi"] = np.clip(phi_unclipped, 0.0, 1.0)
    field_ranges = {
        name: [float(field_min[name]), float(field_max[name])] for name in FIELDS
    }
    field_ranges["phi_unclipped"] = [
        float(np.min(phi_unclipped)),
        float(np.max(phi_unclipped)),
    ]
    field_ranges["phi"] = [
        float(np.min(fields["phi"])),
        float(np.max(fields["phi"])),
    ]
    return ContactVolume(
        time=float(time_value),
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        point_count=point_count,
        cell_count=cell_count,
        x=np.linspace(0.0, 1.0, nx),
        y=np.linspace(0.0, 1.0, ny),
        z=np.linspace(0.0, 1.0, nz),
        fields=fields,
        field_ranges=field_ranges,
    )


def periodic_delta(coordinate: np.ndarray, center: float) -> np.ndarray:
    return (coordinate - center + 0.5) % 1.0 - 0.5


def volume_centroid(weights: np.ndarray, data: ContactVolume) -> np.ndarray:
    total = float(np.sum(weights))
    if not total > 0.0:
        raise ValueError("Cannot calculate a centroid from zero weights")
    x_weights = np.sum(weights, axis=(0, 1))
    y_weights = np.sum(weights, axis=(0, 2))
    z_weights = np.sum(weights, axis=(1, 2))
    return np.array(
        [
            np.dot(data.x, x_weights) / total,
            np.dot(data.y, y_weights) / total,
            np.dot(data.z, z_weights) / total,
        ]
    )


def fibonacci_directions(count: int) -> np.ndarray:
    index = np.arange(count, dtype=float) + 0.5
    z = 1.0 - 2.0 * index / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    angle = math.pi * (1.0 + math.sqrt(5.0)) * index
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def sample_volume(
    volume: np.ndarray, positions_xyz: np.ndarray
) -> np.ndarray:
    nz, ny, nx = volume.shape
    positions = positions_xyz % 1.0
    coordinates = np.vstack(
        (
            positions[:, 2] * (nz - 1),
            positions[:, 1] * (ny - 1),
            positions[:, 0] * (nx - 1),
        )
    )
    return map_coordinates(
        volume, coordinates, order=1, mode="wrap", prefilter=False
    )


def crossing_radius(
    radial_coordinate: np.ndarray, profile: np.ndarray, level: float
) -> float:
    below = np.flatnonzero(profile <= level)
    if not below.size:
        return float("nan")
    upper = int(below[0])
    if upper == 0:
        return float(radial_coordinate[0])
    lower = upper - 1
    y0 = float(profile[lower])
    y1 = float(profile[upper])
    if np.isclose(y0, y1):
        return float(radial_coordinate[upper])
    fraction = (level - y0) / (y1 - y0)
    return float(
        radial_coordinate[lower]
        + fraction * (radial_coordinate[upper] - radial_coordinate[lower])
    )


def analyze_geometry(
    data: ContactVolume, field_name: str, interface_label: str
) -> GeometryAnalysis:
    indicator = np.clip(data.fields[field_name], 0.0, 1.0)
    threshold = indicator >= 0.5
    weighted_center = volume_centroid(indicator, data)
    threshold_center = volume_centroid(threshold.astype(float), data)
    center = threshold_center
    center_shift = float(np.linalg.norm(weighted_center - EXPECTED_CENTER))
    threshold_center_shift = float(np.linalg.norm(center - EXPECTED_CENTER))

    zz, yy, xx = np.meshgrid(data.z, data.y, data.x, indexing="ij")
    exact_radius = np.sqrt(
        periodic_delta(xx, EXPECTED_CENTER[0]) ** 2
        + periodic_delta(yy, EXPECTED_CENTER[1]) ** 2
        + periodic_delta(zz, EXPECTED_CENTER[2]) ** 2
    )
    exact = exact_radius < EXPECTED_RADIUS
    threshold_volume = float(np.mean(threshold))
    equivalent_radius = float((3.0 * threshold_volume / (4.0 * math.pi)) ** (1.0 / 3.0))
    vtk_l1_error = float(np.mean(np.abs(indicator - exact)))
    diffuse_mixing = float(np.mean(np.minimum(indicator, 1.0 - indicator)))
    threshold_shape_error = float(np.mean(threshold != exact))

    radial_coordinate = np.linspace(0.0, 0.34, 341)
    directions = fibonacci_directions(2048)
    positions = (
        center[None, None, :]
        + directions[:, None, :] * radial_coordinate[None, :, None]
    )
    profiles = sample_volume(indicator, positions.reshape(-1, 3)).reshape(
        directions.shape[0], radial_coordinate.size
    )
    directional_radii: list[float] = []
    directional_thicknesses: list[float] = []
    for profile in profiles:
        r90 = crossing_radius(radial_coordinate, profile, 0.9)
        r50 = crossing_radius(radial_coordinate, profile, 0.5)
        r10 = crossing_radius(radial_coordinate, profile, 0.1)
        if np.isfinite(r50):
            directional_radii.append(r50)
        if np.isfinite(r90) and np.isfinite(r10):
            directional_thicknesses.append(r10 - r90)
    interface_radii = np.asarray(directional_radii, dtype=float)
    interface_thicknesses = np.asarray(directional_thicknesses, dtype=float)
    if interface_radii.size < 0.95 * directions.shape[0]:
        raise ValueError(f"Too few valid {interface_label} interface crossings")
    if interface_thicknesses.size < 0.95 * directions.shape[0]:
        raise ValueError(f"Too few valid {interface_label} thickness samples")
    radial_mean = np.mean(profiles, axis=0)
    radial_std = np.std(profiles, axis=0)
    interface_band = (radial_mean > 0.05) & (radial_mean < 0.95)
    angular_scatter = float(
        np.sqrt(np.mean(radial_std[interface_band] ** 2))
        if np.any(interface_band)
        else 0.0
    )

    axis_directions = {
        "+x": np.array([1.0, 0.0, 0.0]),
        "-x": np.array([-1.0, 0.0, 0.0]),
        "+y": np.array([0.0, 1.0, 0.0]),
        "-y": np.array([0.0, -1.0, 0.0]),
        "+z": np.array([0.0, 0.0, 1.0]),
        "-z": np.array([0.0, 0.0, -1.0]),
    }
    axis_profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    axis_r50: dict[str, float] = {}
    axis_thickness: dict[str, float] = {}
    for name, direction in axis_directions.items():
        positions = center[None, :] + radial_coordinate[:, None] * direction
        profile = sample_volume(indicator, positions)
        axis_profiles[name] = (radial_coordinate.copy(), profile)
        r90 = crossing_radius(radial_coordinate, profile, 0.9)
        r50 = crossing_radius(radial_coordinate, profile, 0.5)
        r10 = crossing_radius(radial_coordinate, profile, 0.1)
        axis_r50[name] = r50
        axis_thickness[name] = r10 - r90

    mean_radius = float(np.mean(interface_radii))
    radius_std = float(np.std(interface_radii))
    return GeometryAnalysis(
        field_name=field_name,
        interface_label=interface_label,
        weighted_center=weighted_center,
        threshold_center=center,
        center_shift=center_shift,
        threshold_center_shift=threshold_center_shift,
        threshold_volume=threshold_volume,
        equivalent_radius=equivalent_radius,
        interface_radii=interface_radii,
        interface_thicknesses_10_90=interface_thicknesses,
        mean_radius=mean_radius,
        radius_std=radius_std,
        radius_min=float(np.min(interface_radii)),
        radius_max=float(np.max(interface_radii)),
        relative_radius_std=radius_std / mean_radius,
        mean_radius_error=mean_radius - EXPECTED_RADIUS,
        mean_thickness_10_90=float(np.mean(interface_thicknesses)),
        thickness_std_10_90=float(np.std(interface_thicknesses)),
        thickness_min_10_90=float(np.min(interface_thicknesses)),
        thickness_max_10_90=float(np.max(interface_thicknesses)),
        angular_profile_scatter=angular_scatter,
        radial_coordinate=radial_coordinate,
        radial_mean=radial_mean,
        radial_std=radial_std,
        axis_profiles=axis_profiles,
        axis_r50=axis_r50,
        axis_thickness_10_90=axis_thickness,
        vtk_l1_error=vtk_l1_error,
        diffuse_mixing_measure=diffuse_mixing,
        threshold_shape_error=threshold_shape_error,
    )


def sample_plane(
    volume: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    fixed_axis: int,
    fixed_value: float,
) -> np.ndarray:
    first_grid, second_grid = np.meshgrid(first, second)
    positions = np.zeros((first_grid.size, 3), dtype=float)
    free_axes = [axis for axis in range(3) if axis != fixed_axis]
    positions[:, free_axes[0]] = first_grid.ravel()
    positions[:, free_axes[1]] = second_grid.ravel()
    positions[:, fixed_axis] = fixed_value
    return sample_volume(volume, positions).reshape(second.size, first.size)


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    print(f"Wrote {path}", flush=True)


def plot_center_slices(
    data: ContactVolume,
    phi_analysis: GeometryAnalysis,
    y_analysis: GeometryAnalysis,
    path: Path,
    dpi: int,
) -> None:
    center = phi_analysis.threshold_center
    definitions = (
        ("xy", 2, center[2], data.x, data.y, 0, 1),
        ("xz", 1, center[1], data.x, data.z, 0, 2),
        ("yz", 0, center[0], data.y, data.z, 1, 2),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15.2, 5.1), constrained_layout=True)
    image = None
    for axis, (name, fixed_axis, fixed_value, first, second, axis_a, axis_b) in zip(
        axes, definitions
    ):
        phi_plane = sample_plane(data.fields["phi"], first, second, fixed_axis, fixed_value)
        y_plane = sample_plane(data.fields["Y_He"], first, second, fixed_axis, fixed_value)
        image = axis.contourf(
            first,
            second,
            phi_plane,
            levels=np.linspace(0.0, 1.0, 31),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        axis.contour(
            first,
            second,
            phi_plane,
            levels=[0.5],
            colors="#e63946",
            linewidths=1.8,
        )
        axis.contour(
            first,
            second,
            y_plane,
            levels=[0.5],
            colors="#00b4d8",
            linewidths=1.6,
        )
        angle = np.linspace(0.0, 2.0 * math.pi, 500)
        axis.plot(
            EXPECTED_CENTER[axis_a] + EXPECTED_RADIUS * np.cos(angle),
            EXPECTED_CENTER[axis_b] + EXPECTED_RADIUS * np.sin(angle),
            color="white",
            lw=2.4,
            ls="--",
        )
        axis.plot(
            EXPECTED_CENTER[axis_a] + EXPECTED_RADIUS * np.cos(angle),
            EXPECTED_CENTER[axis_b] + EXPECTED_RADIUS * np.sin(angle),
            color="#111111",
            lw=0.9,
            ls="--",
            label="exact interface",
        )
        axis.scatter(
            EXPECTED_CENTER[axis_a],
            EXPECTED_CENTER[axis_b],
            marker="+",
            s=55,
            c="black",
            linewidths=1.4,
            label="exact center",
        )
        axis.scatter(
            center[axis_a],
            center[axis_b],
            marker="x",
            s=42,
            c="#e63946",
            linewidths=1.4,
        )
        axis.scatter(
            y_analysis.threshold_center[axis_a],
            y_analysis.threshold_center[axis_b],
            marker="x",
            s=42,
            c="#00b4d8",
            linewidths=1.4,
        )
        axis.set_xlim(EXPECTED_CENTER[axis_a] - 0.29, EXPECTED_CENTER[axis_a] + 0.29)
        axis.set_ylim(EXPECTED_CENTER[axis_b] - 0.29, EXPECTED_CENTER[axis_b] + 0.29)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(rf"${'xyz'[axis_a]}$")
        axis.set_ylabel(rf"${'xyz'[axis_b]}$")
        axis.set_title(rf"{name.upper()} slice, ${'xyz'[fixed_axis]}={fixed_value:.5f}$")
        axis.grid(False)
    if image is None:
        raise ValueError("No center slices were plotted")
    colorbar = figure.colorbar(image, ax=axes, shrink=0.86, pad=0.02)
    colorbar.set_label(r"Helium volume fraction $\phi$")
    handles = [
        Line2D([0], [0], color="#222222", lw=1.2, ls="--", label="exact interface"),
        Line2D([0], [0], color="#e63946", lw=1.8, label=r"main interface $\phi=0.5$"),
        Line2D([0], [0], color="#00b4d8", lw=1.6, label=r"high-purity core $Y_{He}=0.5$"),
        Line2D([0], [0], color="black", marker="+", lw=0, markersize=8, label="exact center"),
    ]
    axes[0].legend(
        handles=handles,
        loc="lower left",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
    )
    figure.suptitle("Main material interface and high-purity helium core", fontsize=15)
    save_figure(figure, path, dpi)


def plot_centerline_profiles(
    data: ContactVolume,
    phi_analysis: GeometryAnalysis,
    path: Path,
    dpi: int,
) -> None:
    center = phi_analysis.threshold_center
    coordinate = np.linspace(0.0, 1.0, 1601)
    labels = ("x", "y", "z")
    figure, axes = plt.subplots(1, 3, figsize=(14.8, 4.8), constrained_layout=True)
    for axis_index, (axis, label) in enumerate(zip(axes, labels)):
        positions = np.tile(center, (coordinate.size, 1))
        positions[:, axis_index] = coordinate
        phi_numerical = sample_volume(data.fields["phi"], positions)
        y_numerical = sample_volume(data.fields["Y_He"], positions)
        exact = (
            np.abs(periodic_delta(coordinate, EXPECTED_CENTER[axis_index]))
            < EXPECTED_RADIUS
        ).astype(float)
        axis.plot(
            coordinate,
            phi_numerical,
            color="#e63946",
            lw=1.9,
            label=r"$\phi$",
        )
        axis.plot(
            coordinate,
            y_numerical,
            color="#0077b6",
            lw=1.7,
            label=r"$Y_{He}$",
        )
        axis.plot(coordinate, exact, color="#222222", lw=1.2, ls="--", label="exact")
        axis.axvline(
            EXPECTED_CENTER[axis_index], color="#777777", lw=0.8, ls=":"
        )
        axis.set_xlim(EXPECTED_CENTER[axis_index] - 0.3, EXPECTED_CENTER[axis_index] + 0.3)
        axis.set_ylim(-0.04, 1.04)
        axis.set_xlabel(rf"${label}$")
        axis.set_ylabel("Interface indicator")
        axis.set_title(f"{label}-centerline")
        axis.legend(frameon=False)
    figure.suptitle(
        r"Centerline profiles: main interface $\phi$ and high-purity core $Y_{He}$",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_radial_symmetry(
    phi_analysis: GeometryAnalysis,
    y_analysis: GeometryAnalysis,
    path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), constrained_layout=True)
    for row, (analysis, color) in enumerate(
        ((phi_analysis, "#e63946"), (y_analysis, "#0077b6"))
    ):
        radius = analysis.radial_coordinate
        axes[row, 0].fill_between(
            radius,
            np.clip(analysis.radial_mean - analysis.radial_std, 0.0, 1.0),
            np.clip(analysis.radial_mean + analysis.radial_std, 0.0, 1.0),
            color=color,
            alpha=0.20,
            label=r"angular $\pm1\sigma$",
        )
        axes[row, 0].plot(
            radius,
            analysis.radial_mean,
            color=color,
            lw=2.0,
            label="angular mean",
        )
        axes[row, 0].plot(
            radius,
            (radius < EXPECTED_RADIUS).astype(float),
            color="#222222",
            lw=1.2,
            ls="--",
            label="exact",
        )
        axes[row, 0].axvline(EXPECTED_RADIUS, color="#222222", lw=0.8, ls=":")
        axes[row, 0].set_xlabel(r"Radius $r$")
        axes[row, 0].set_ylabel(analysis.field_name)
        axes[row, 0].set_title(f"{analysis.interface_label}: radial profile")
        axes[row, 0].legend(frameon=False)

        axes[row, 1].hist(
            analysis.interface_radii,
            bins=42,
            color=color,
            alpha=0.76,
            edgecolor="white",
            linewidth=0.35,
        )
        axes[row, 1].axvline(
            EXPECTED_RADIUS,
            color="#222222",
            lw=1.2,
            ls="--",
            label="exact radius",
        )
        axes[row, 1].axvline(
            analysis.mean_radius,
            color=color,
            lw=1.7,
            label="mean radius",
        )
        axes[row, 1].set_xlabel(f"Directional {analysis.interface_label} radius")
        axes[row, 1].set_ylabel("Direction count")
        axes[row, 1].set_title("Directional radius distribution")
        axes[row, 1].legend(frameon=False)
        axes[row, 1].text(
            0.98,
            0.95,
            "\n".join(
                (
                    f"mean radius = {analysis.mean_radius:.5f}",
                    f"relative radius std = {analysis.relative_radius_std:.2%}",
                    f"mean 10-90 thickness = {analysis.mean_thickness_10_90:.5f}",
                )
            ),
            transform=axes[row, 1].transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )
    figure.suptitle(
        "Main-interface and high-purity-core spherical diagnostics", fontsize=14
    )
    save_figure(figure, path, dpi)


def plot_centerplane_fields(
    data: ContactVolume, phi_analysis: GeometryAnalysis, path: Path, dpi: int
) -> None:
    center = phi_analysis.threshold_center
    x = data.x
    y = data.y
    z_value = center[2]
    planes = {
        "phi": sample_plane(data.fields["phi"], x, y, 2, z_value),
        "Y_He": sample_plane(data.fields["Y_He"], x, y, 2, z_value),
        "density": sample_plane(data.fields["density"], x, y, 2, z_value),
        "pressure_error": np.abs(
            sample_plane(data.fields["pressure_theta"], x, y, 2, z_value) - 1.0
        ),
        "alpha": sample_plane(data.fields["alpha"], x, y, 2, z_value),
    }
    planes["indicator_gap"] = planes["phi"] - planes["Y_He"]
    figure, axes = plt.subplots(2, 3, figsize=(15.4, 9.6), constrained_layout=True)
    specifications = (
        ("phi", r"Helium volume fraction $\phi$", "viridis", None),
        ("Y_He", r"Helium mass fraction $Y_{He}$", "viridis", None),
        ("density", r"Mixture density $\rho$", "cividis", None),
        (
            "pressure_error",
            r"Pressure-equilibrium error $|p_\theta-1|$",
            "magma",
            LogNorm(vmin=1.0e-16, vmax=max(1.0e-15, float(np.max(planes["pressure_error"])))),
        ),
        ("alpha", r"HG blending factor $\alpha$", "plasma", None),
        ("indicator_gap", r"Indicator gap $\phi-Y_{He}$", "magma", None),
    )
    angle = np.linspace(0.0, 2.0 * math.pi, 500)
    for axis, (field, title, color_map, norm) in zip(axes.flat, specifications):
        values = np.maximum(planes[field], 1.0e-16) if norm is not None else planes[field]
        image = axis.pcolormesh(x, y, values, shading="auto", cmap=color_map, norm=norm)
        axis.contour(
            x,
            y,
            planes["phi"],
            levels=[0.5],
            colors="#e63946",
            linewidths=1.1,
        )
        axis.contour(
            x,
            y,
            planes["Y_He"],
            levels=[0.5],
            colors="#00b4d8",
            linewidths=1.0,
        )
        axis.plot(
            EXPECTED_CENTER[0] + EXPECTED_RADIUS * np.cos(angle),
            EXPECTED_CENTER[1] + EXPECTED_RADIUS * np.sin(angle),
            color="white",
            lw=1.7,
            ls="--",
        )
        axis.plot(
            EXPECTED_CENTER[0] + EXPECTED_RADIUS * np.cos(angle),
            EXPECTED_CENTER[1] + EXPECTED_RADIUS * np.sin(angle),
            color="#222222",
            lw=0.7,
            ls="--",
        )
        axis.set_xlim(EXPECTED_CENTER[0] - 0.29, EXPECTED_CENTER[0] + 0.29)
        axis.set_ylim(EXPECTED_CENTER[1] - 0.29, EXPECTED_CENTER[1] + 0.29)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(r"$x$")
        axis.set_ylabel(r"$y$")
        axis.set_title(title)
        axis.grid(False)
        figure.colorbar(image, ax=axis, shrink=0.86, pad=0.02)
    figure.suptitle(rf"Center-plane fields at $z={z_value:.5f}$", fontsize=14)
    save_figure(figure, path, dpi)


def positive_floor(values: np.ndarray) -> np.ndarray:
    magnitudes = np.abs(np.asarray(values, dtype=float))
    positive = magnitudes[magnitudes > 0.0]
    floor = float(np.min(positive)) * 0.5 if positive.size else 1.0e-18
    return np.where(magnitudes > 0.0, magnitudes, floor)


def plot_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = np.asarray(history["time"], dtype=float)
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
    axes[0, 0].plot(time, history["Y_He_l1_error"], lw=1.8, label=r"$L_1$")
    axes[0, 0].plot(time, history["Y_He_rms_l2_error"], lw=1.8, label="RMS L2")
    axes[0, 0].set_ylabel("Mass-fraction error")
    axes[0, 0].set_title("Helium mass-fraction error")
    axes[0, 0].legend(frameon=False)

    for field, label in (
        ("pressure_error_linf", r"$p_\theta$"),
        ("temperature_error_linf", r"$T$"),
        ("velocity_error_linf", r"$u$"),
        ("closure_mismatch_linf", "closure"),
    ):
        axes[0, 1].semilogy(time, positive_floor(history[field]), lw=1.4, label=label)
    axes[0, 1].set_ylabel(r"$L_\infty$ error")
    axes[0, 1].set_title("Pressure-equilibrium invariants")
    axes[0, 1].legend(frameon=False, ncol=2)

    axes[1, 0].plot(time, history["alpha_mean"], lw=1.6, label="mean alpha")
    axes[1, 0].plot(time, history["alpha_max"], lw=1.6, label="max alpha")
    axes[1, 0].set_ylabel(r"HG blending factor $\alpha$")
    axes[1, 0].set_title("Hybrid-DG/FV activity")
    second = axes[1, 0].twinx()
    second.plot(time, history["active_elements"], color="#777777", lw=1.0, alpha=0.75)
    second.set_ylabel("Active elements", color="#666666")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].semilogy(
        time,
        positive_floor(history["mass_air_change"]),
        lw=1.5,
        label="air mass",
    )
    axes[1, 1].semilogy(
        time,
        positive_floor(history["mass_helium_change"]),
        lw=1.5,
        label="helium mass",
    )
    axes[1, 1].semilogy(
        time,
        positive_floor(history["energy_change"]),
        lw=1.5,
        label="total energy",
    )
    axes[1, 1].set_ylabel("Absolute conservation change")
    axes[1, 1].set_title("Conservation")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Pressure-equilibrium contact histories", fontsize=14)
    save_figure(figure, path, dpi)


def geometry_payload(analysis: GeometryAnalysis) -> dict[str, object]:
    axis_radius_values = np.asarray(list(analysis.axis_r50.values()), dtype=float)
    axis_thickness_values = np.asarray(
        list(analysis.axis_thickness_10_90.values()), dtype=float
    )
    return {
        "field": analysis.field_name,
        "definition": analysis.interface_label,
        "position_error": {
            "indicator_weighted_center": analysis.weighted_center.tolist(),
            "indicator_weighted_center_shift": analysis.center_shift,
            "threshold_region_center": analysis.threshold_center.tolist(),
            "threshold_region_center_shift": analysis.threshold_center_shift,
            "mean_directional_radius": analysis.mean_radius,
            "mean_radius_error": analysis.mean_radius_error,
            "mean_radius_relative_error": analysis.mean_radius_error / EXPECTED_RADIUS,
            "threshold_volume": analysis.threshold_volume,
            "equivalent_radius": analysis.equivalent_radius,
        },
        "directional_difference": {
            "radius_standard_deviation": analysis.radius_std,
            "relative_radius_standard_deviation": analysis.relative_radius_std,
            "radius_min": analysis.radius_min,
            "radius_max": analysis.radius_max,
            "radius_range": analysis.radius_max - analysis.radius_min,
            "axis_r50": analysis.axis_r50,
            "axis_r50_range": float(np.max(axis_radius_values) - np.min(axis_radius_values)),
            "angular_profile_scatter": analysis.angular_profile_scatter,
        },
        "transition_thickness_10_90": {
            "directional_mean": analysis.mean_thickness_10_90,
            "directional_standard_deviation": analysis.thickness_std_10_90,
            "directional_min": analysis.thickness_min_10_90,
            "directional_max": analysis.thickness_max_10_90,
            "directional_range": analysis.thickness_max_10_90
            - analysis.thickness_min_10_90,
            "axis_values": analysis.axis_thickness_10_90,
            "axis_mean": float(np.mean(axis_thickness_values)),
            "axis_range": float(
                np.max(axis_thickness_values) - np.min(axis_thickness_values)
            ),
        },
        "field_error_against_exact_step": {
            "uniform_VTK_grid_L1_estimate": analysis.vtk_l1_error,
            "diffuse_mixing_measure": analysis.diffuse_mixing_measure,
            "threshold_shape_mismatch": analysis.threshold_shape_error,
        },
    }


def write_interface_metrics_csv(
    path: Path, analyses: dict[str, GeometryAnalysis]
) -> None:
    fieldnames = [
        "indicator",
        "definition",
        "weighted_center_x",
        "weighted_center_y",
        "weighted_center_z",
        "weighted_center_shift",
        "threshold_center_x",
        "threshold_center_y",
        "threshold_center_z",
        "threshold_center_shift",
        "mean_radius",
        "mean_radius_error",
        "radius_std",
        "relative_radius_std",
        "radius_min",
        "radius_max",
        "radius_range",
        "mean_thickness_10_90",
        "thickness_std_10_90",
        "thickness_min_10_90",
        "thickness_max_10_90",
        "vtk_grid_l1_estimate",
        "diffuse_mixing_measure",
        "threshold_shape_mismatch",
    ]
    for axis_name in ("plus_x", "minus_x", "plus_y", "minus_y", "plus_z", "minus_z"):
        fieldnames.extend((f"r50_{axis_name}", f"thickness_10_90_{axis_name}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for indicator, analysis in analyses.items():
            row: dict[str, object] = {
                "indicator": indicator,
                "definition": analysis.interface_label,
                "weighted_center_x": analysis.weighted_center[0],
                "weighted_center_y": analysis.weighted_center[1],
                "weighted_center_z": analysis.weighted_center[2],
                "weighted_center_shift": analysis.center_shift,
                "threshold_center_x": analysis.threshold_center[0],
                "threshold_center_y": analysis.threshold_center[1],
                "threshold_center_z": analysis.threshold_center[2],
                "threshold_center_shift": analysis.threshold_center_shift,
                "mean_radius": analysis.mean_radius,
                "mean_radius_error": analysis.mean_radius_error,
                "radius_std": analysis.radius_std,
                "relative_radius_std": analysis.relative_radius_std,
                "radius_min": analysis.radius_min,
                "radius_max": analysis.radius_max,
                "radius_range": analysis.radius_max - analysis.radius_min,
                "mean_thickness_10_90": analysis.mean_thickness_10_90,
                "thickness_std_10_90": analysis.thickness_std_10_90,
                "thickness_min_10_90": analysis.thickness_min_10_90,
                "thickness_max_10_90": analysis.thickness_max_10_90,
                "vtk_grid_l1_estimate": analysis.vtk_l1_error,
                "diffuse_mixing_measure": analysis.diffuse_mixing_measure,
                "threshold_shape_mismatch": analysis.threshold_shape_error,
            }
            for source_name, csv_name in (
                ("+x", "plus_x"),
                ("-x", "minus_x"),
                ("+y", "plus_y"),
                ("-y", "minus_y"),
                ("+z", "plus_z"),
                ("-z", "minus_z"),
            ):
                row[f"r50_{csv_name}"] = analysis.axis_r50[source_name]
                row[f"thickness_10_90_{csv_name}"] = (
                    analysis.axis_thickness_10_90[source_name]
                )
            writer.writerow(row)
    print(f"Wrote {path}", flush=True)


def write_summary(
    path: Path,
    input_dir: Path,
    history_path: Path,
    data: ContactVolume,
    history: np.ndarray,
    phi_analysis: GeometryAnalysis,
    y_analysis: GeometryAnalysis,
    outputs: dict[str, Path],
) -> None:
    final = history[-1]
    payload = {
        "case": "pressure_equilibrium_contact_mpi",
        "input_directory": str(input_dir),
        "history_file": str(history_path),
        "pvtu_file": str(data.pvtu_path),
        "time": data.time,
        "mpi_ranks": data.mpi_ranks,
        "structured_shape_zyx": list(data.fields["Y_He"].shape),
        "expected_sphere": {
            "center": EXPECTED_CENTER.tolist(),
            "radius": EXPECTED_RADIUS,
        },
        "interface_definitions": {
            "main_interface": "phi=0.5",
            "phi_reconstruction": (
                "phi=(theta_air-theta)/(theta_air-theta_helium), "
                f"theta_air={THETA_AIR:.17g}, theta_helium={THETA_HELIUM:.17g}"
            ),
            "high_purity_core": "Y_He=0.5",
            "Y_He_0p5_equivalent_phi_in_pressure_equilibrium_mixture": (
                HELIUM_GAS_CONSTANT_RATIO / (1.0 + HELIUM_GAS_CONSTANT_RATIO)
            ),
        },
        "geometry": {
            "main_interface_phi_0p5": geometry_payload(phi_analysis),
            "high_purity_core_Y_He_0p5": geometry_payload(y_analysis),
        },
        "error_decomposition": {
            "csv_Y_He_L1": float(final["Y_He_l1_error"]),
            "csv_Y_He_RMS_L2": float(final["Y_He_rms_l2_error"]),
            "phi_uniform_VTK_grid_L1_estimate": phi_analysis.vtk_l1_error,
            "Y_He_uniform_VTK_grid_L1_estimate": y_analysis.vtk_l1_error,
        },
        "pressure_equilibrium": {
            name: float(final[name])
            for name in (
                "pressure_error_linf",
                "temperature_error_linf",
                "velocity_error_linf",
                "closure_mismatch_linf",
            )
        },
        "conservation": {
            name: float(final[name])
            for name in (
                "mass_air_change",
                "mass_helium_change",
                "energy_change",
            )
        },
        "limiting": {
            name: float(final[name])
            for name in (
                "alpha_mean",
                "alpha_max",
                "active_elements",
                "positivity_stage_applications",
                "positivity_limited_elements",
                "positivity_failed_means_or_poststates",
                "rejected_attempts",
                "hllc_fallback_evaluations",
            )
        },
        "field_ranges": data.field_ranges,
        "outputs": {name: str(output) for name, output in outputs.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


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
    output_dir = args.output_dir.resolve()
    history_path, pvtu_path = discover_inputs(input_dir)
    history = load_history(history_path)
    print(f"History: {history_path}", flush=True)
    print(f"PVTU:    {pvtu_path}", flush=True)
    data = aggregate_volume(pvtu_path, history)
    phi_analysis = analyze_geometry(data, "phi", "phi=0.5")
    y_analysis = analyze_geometry(data, "Y_He", "Y_He=0.5")
    analyses = {
        "main_interface_phi_0p5": phi_analysis,
        "high_purity_core_Y_He_0p5": y_analysis,
    }
    batch_label = "".join(character for character in input_dir.name if character.isalnum())
    tag = f"pressure_equilibrium_contact_3d_mpi_{batch_label}"
    outputs = {
        "interface_slices": output_dir / f"{tag}_phi_YHe_interface_slices.png",
        "centerline_profiles": output_dir / f"{tag}_phi_YHe_centerline_profiles.png",
        "interface_statistics": output_dir / f"{tag}_phi_YHe_interface_statistics.png",
        "centerplane_fields": output_dir / f"{tag}_centerplane_fields.png",
        "history": output_dir / f"{tag}_history.png",
        "interface_metrics_csv": output_dir / f"{tag}_phi_YHe_interface_metrics.csv",
    }
    plot_center_slices(
        data, phi_analysis, y_analysis, outputs["interface_slices"], args.dpi
    )
    plot_centerline_profiles(
        data, phi_analysis, outputs["centerline_profiles"], args.dpi
    )
    plot_radial_symmetry(
        phi_analysis, y_analysis, outputs["interface_statistics"], args.dpi
    )
    plot_centerplane_fields(data, phi_analysis, outputs["centerplane_fields"], args.dpi)
    plot_history(history, outputs["history"], args.dpi)
    write_interface_metrics_csv(outputs["interface_metrics_csv"], analyses)
    write_summary(
        output_dir / f"{tag}_analysis_summary.json",
        input_dir,
        history_path,
        data,
        history,
        phi_analysis,
        y_analysis,
        outputs,
    )


if __name__ == "__main__":
    main()
