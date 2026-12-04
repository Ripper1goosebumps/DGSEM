#!/usr/bin/env python3

"""Plot a 3D oblique Sod shock tube against the exact 1D Euler solution.

The solver writes one VTU shard per MPI rank and a PVTU index. This script
streams the shards, projects every nodal sample onto s = n dot x, averages
samples sharing the same projected coordinate, and compares density, normal
velocity, and pressure with the exact Riemann solution. Both ASCII and
uncompressed appended-raw VTU arrays are supported.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


STEP_PATTERN = re.compile(r"step_(\d+)\.pvtu$")
PROFILE_FIELDS = (
    "density",
    "normal_velocity",
    "pressure",
    "mach",
    "shock_indicator_alpha",
)
FIELD_INDEX = {name: index for index, name in enumerate(PROFILE_FIELDS)}
VTK_DTYPES = {
    "Float32": np.dtype("f4"),
    "Float64": np.dtype("f8"),
    "Int32": np.dtype("i4"),
    "Int64": np.dtype("i8"),
    "UInt8": np.dtype("u1"),
    "UInt32": np.dtype("u4"),
    "UInt64": np.dtype("u8"),
}


@dataclass(frozen=True)
class PrimitiveState:
    density: float
    velocity: float
    pressure: float


@dataclass(frozen=True)
class RiemannSolution:
    gamma: float
    left: PrimitiveState
    right: PrimitiveState
    pressure_star: float
    velocity_star: float
    density_star_left: float
    density_star_right: float
    left_wave_kind: str
    right_wave_kind: str
    left_outer_speed: float
    left_inner_speed: float
    contact_speed: float
    right_inner_speed: float
    right_outer_speed: float


@dataclass
class Profile:
    coordinate: np.ndarray
    count: np.ndarray
    mean: dict[str, np.ndarray]
    std: dict[str, np.ndarray]
    minimum: dict[str, np.ndarray]
    maximum: dict[str, np.ndarray]


@dataclass
class PlaneGrid:
    coordinate: float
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
    velocity_source: str
    profile: Profile
    plane: PlaneGrid


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#252a30",
            "axes.labelcolor": "#252a30",
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "grid.alpha": 0.22,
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
        raise ValueError(f"Cannot extract the step number from {path.name}")
    return int(match.group(1))


def discover_snapshot(input_dir: Path) -> Path:
    candidates = sorted(
        input_dir.rglob("tilted_sod_3d_step_*.pvtu"), key=step_from_path
    )
    if not candidates:
        raise FileNotFoundError(
            f"No tilted_sod_3d_step_*.pvtu files found below {input_dir}"
        )
    parents = {path.parent for path in candidates}
    if len(parents) != 1:
        locations = "\n".join(f"  - {path}" for path in sorted(parents))
        raise ValueError(
            "More than one Sod job directory was found. Pass one job directory "
            f"as --input-dir:\n{locations}"
        )
    return candidates[-1]


def discover_history(snapshot_path: Path) -> Path | None:
    candidates = sorted(snapshot_path.parent.glob("*tilted_sod*history.csv"))
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError(f"More than one Sod history CSV found in {snapshot_path.parent}")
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
        raise ValueError(f"Unsupported DataArray format '{data_format}' in {path}")
    offset = int(node.get("offset", "-1"))
    if offset < 0:
        raise ValueError(f"Missing appended-data offset in {path}")
    header_dtype = VTK_DTYPES.get(header_type)
    if header_dtype is None:
        raise ValueError(f"Unsupported VTK header type '{header_type}' in {path}")
    header_dtype = header_dtype.newbyteorder(endian)
    header_size = header_dtype.itemsize
    block_start = appended_base + offset
    if block_start + header_size > len(raw_data):
        raise ValueError(f"Appended-data header lies outside {path}")
    byte_count = int(
        np.frombuffer(raw_data, dtype=header_dtype, count=1, offset=block_start)[0]
    )
    payload_start = block_start + header_size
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
        header = raw_data[:appended_marker] + b"</VTKFile>"
        root = ET.fromstring(header.decode("ascii"))
        appended_base: int | None = underscore + 1
    else:
        root = ET.fromstring(raw_data)
        appended_base = None

    if root.get("compressor"):
        raise ValueError(
            f"Compressed VTU is not supported by this script: {path}. "
            "Write uncompressed appended-raw or ASCII output."
        )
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
    components = int(point_node.get("NumberOfComponents", "3"))
    if components != 3 or point_values.size % 3 != 0:
        raise ValueError(f"Expected three-component point coordinates in {path}")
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


def available_point_fields(pvtu_path: Path) -> set[str]:
    root = ET.parse(pvtu_path).getroot()
    return {
        str(node.get("Name"))
        for node in root.findall(".//PPointData/PDataArray")
        if node.get("Name")
    }


def finalize_profile(accumulator: dict[float, dict[str, np.ndarray | int]]) -> Profile:
    coordinate = np.array(sorted(accumulator), dtype=np.float64)
    count = np.array(
        [int(accumulator[value]["count"]) for value in coordinate], dtype=np.int64
    )
    sums = np.vstack([accumulator[value]["sum"] for value in coordinate])
    sums_sq = np.vstack([accumulator[value]["sum_sq"] for value in coordinate])
    minimum = np.vstack([accumulator[value]["minimum"] for value in coordinate])
    maximum = np.vstack([accumulator[value]["maximum"] for value in coordinate])
    mean_values = sums / count[:, None]
    variance = sums_sq / count[:, None] - mean_values * mean_values
    std_values = np.sqrt(np.maximum(variance, 0.0))
    return Profile(
        coordinate=coordinate,
        count=count,
        mean={name: mean_values[:, index] for name, index in FIELD_INDEX.items()},
        std={name: std_values[:, index] for name, index in FIELD_INDEX.items()},
        minimum={name: minimum[:, index] for name, index in FIELD_INDEX.items()},
        maximum={name: maximum[:, index] for name, index in FIELD_INDEX.items()},
    )


def finalize_plane(
    coordinate: float,
    horizontal_chunks: list[np.ndarray],
    vertical_chunks: list[np.ndarray],
    field_chunks: dict[str, list[np.ndarray]],
) -> PlaneGrid:
    if not horizontal_chunks:
        raise ValueError(f"No nodal samples found on z = {coordinate:g}")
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
        raise ValueError("The selected z plane does not form a complete Cartesian grid")
    grids: dict[str, np.ndarray] = {}
    for name, chunks in field_chunks.items():
        samples = np.concatenate(chunks)
        total = np.bincount(flat_index, weights=samples, minlength=grid_size)
        grids[name] = (total / counts).reshape(vertical.size, horizontal.size)
    return PlaneGrid(
        coordinate=coordinate,
        horizontal=horizontal,
        vertical=vertical,
        fields=grids,
    )


def aggregate_snapshot(
    pvtu_path: Path,
    normal: np.ndarray,
    gamma: float,
    slice_z: float,
) -> Snapshot:
    pvtu_root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in pvtu_root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid Piece sources in {pvtu_path}")

    available = available_point_fields(pvtu_path)
    required = {"density", "pressure"}
    if not required.issubset(available):
        missing = ", ".join(sorted(required - available))
        raise ValueError(f"Missing required PVTU fields: {missing}")
    velocity_names = {"velocity_x", "velocity_y", "velocity_z"}
    if velocity_names.issubset(available):
        velocity_source = "direct velocity components"
        requested = required | velocity_names
    elif "mach" in available:
        velocity_source = "derived from Mach and local sound speed"
        requested = required | {"mach"}
    else:
        raise ValueError(
            "The PVTU must contain either all velocity components or the Mach field"
        )
    requested |= {name for name in ("mach", "shock_indicator_alpha") if name in available}

    profile_accumulator: dict[float, dict[str, np.ndarray | int]] = {}
    horizontal_chunks: list[np.ndarray] = []
    vertical_chunks: list[np.ndarray] = []
    plane_chunks = {name: [] for name in PROFILE_FIELDS}
    bounds_min = np.full(3, np.inf)
    bounds_max = np.full(3, -np.inf)
    field_min = {name: np.inf for name in PROFILE_FIELDS}
    field_max = {name: -np.inf for name in PROFILE_FIELDS}
    point_count = 0
    cell_count = 0
    time_value: float | None = None

    for shard_index, source in enumerate(sources):
        shard_path = pvtu_path.parent / str(source)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MPI shard: {shard_path}")
        points, raw_fields, shard_time, shard_cells = read_vtu_shard(
            shard_path, requested
        )
        density = raw_fields["density"]
        pressure = raw_fields["pressure"]
        sound_speed = np.sqrt(gamma * pressure / density)
        if velocity_names.issubset(raw_fields):
            velocity = np.column_stack(
                [raw_fields["velocity_x"], raw_fields["velocity_y"], raw_fields["velocity_z"]]
            )
            normal_velocity = velocity @ normal
            mach = raw_fields.get(
                "mach", np.linalg.norm(velocity, axis=1) / sound_speed
            )
        else:
            mach = raw_fields["mach"]
            normal_velocity = mach * sound_speed
        alpha = raw_fields.get("shock_indicator_alpha", np.zeros_like(density))
        samples = np.column_stack(
            [density, normal_velocity, pressure, mach, alpha]
        )

        projected = np.round(points @ normal, 12)
        unique_s, inverse = np.unique(projected, return_inverse=True)
        local_count = np.bincount(inverse, minlength=unique_s.size)
        local_sum = np.column_stack(
            [
                np.bincount(inverse, weights=samples[:, index], minlength=unique_s.size)
                for index in range(samples.shape[1])
            ]
        )
        local_sum_sq = np.column_stack(
            [
                np.bincount(
                    inverse,
                    weights=samples[:, index] * samples[:, index],
                    minlength=unique_s.size,
                )
                for index in range(samples.shape[1])
            ]
        )
        local_min = np.full((unique_s.size, samples.shape[1]), np.inf)
        local_max = np.full((unique_s.size, samples.shape[1]), -np.inf)
        for field_index in range(samples.shape[1]):
            np.minimum.at(local_min[:, field_index], inverse, samples[:, field_index])
            np.maximum.at(local_max[:, field_index], inverse, samples[:, field_index])
        for local_index, coordinate in enumerate(unique_s):
            key = float(coordinate)
            entry = profile_accumulator.get(key)
            if entry is None:
                profile_accumulator[key] = {
                    "count": int(local_count[local_index]),
                    "sum": local_sum[local_index].copy(),
                    "sum_sq": local_sum_sq[local_index].copy(),
                    "minimum": local_min[local_index].copy(),
                    "maximum": local_max[local_index].copy(),
                }
            else:
                entry["count"] = int(entry["count"]) + int(local_count[local_index])
                entry["sum"] += local_sum[local_index]
                entry["sum_sq"] += local_sum_sq[local_index]
                entry["minimum"] = np.minimum(entry["minimum"], local_min[local_index])
                entry["maximum"] = np.maximum(entry["maximum"], local_max[local_index])

        on_plane = np.isclose(points[:, 2], slice_z, rtol=0.0, atol=5.0e-12)
        if np.any(on_plane):
            horizontal_chunks.append(points[on_plane, 0].copy())
            vertical_chunks.append(points[on_plane, 1].copy())
            for field_index, name in enumerate(PROFILE_FIELDS):
                plane_chunks[name].append(samples[on_plane, field_index].copy())

        bounds_min = np.minimum(bounds_min, np.min(points, axis=0))
        bounds_max = np.maximum(bounds_max, np.max(points, axis=0))
        for field_index, name in enumerate(PROFILE_FIELDS):
            field_min[name] = min(field_min[name], float(np.min(samples[:, field_index])))
            field_max[name] = max(field_max[name], float(np.max(samples[:, field_index])))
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
        raise ValueError(f"No TimeValue found in shards referenced by {pvtu_path}")
    return Snapshot(
        step=step_from_path(pvtu_path),
        time=float(time_value),
        pvtu_path=pvtu_path,
        mpi_ranks=len(sources),
        point_count=point_count,
        cell_count=cell_count,
        bounds=[[float(bounds_min[i]), float(bounds_max[i])] for i in range(3)],
        field_ranges={
            name: [float(field_min[name]), float(field_max[name])]
            for name in PROFILE_FIELDS
        },
        velocity_source=velocity_source,
        profile=finalize_profile(profile_accumulator),
        plane=finalize_plane(
            slice_z, horizontal_chunks, vertical_chunks, plane_chunks
        ),
    )


def pressure_function(
    pressure: float, state: PrimitiveState, gamma: float
) -> tuple[float, float]:
    if pressure > state.pressure:
        coefficient_a = 2.0 / ((gamma + 1.0) * state.density)
        coefficient_b = (gamma - 1.0) / (gamma + 1.0) * state.pressure
        root = math.sqrt(coefficient_a / (pressure + coefficient_b))
        value = (pressure - state.pressure) * root
        derivative = root * (
            1.0 - 0.5 * (pressure - state.pressure) / (pressure + coefficient_b)
        )
        return value, derivative
    sound_speed = math.sqrt(gamma * state.pressure / state.density)
    exponent = (gamma - 1.0) / (2.0 * gamma)
    ratio = pressure / state.pressure
    value = 2.0 * sound_speed / (gamma - 1.0) * (ratio**exponent - 1.0)
    derivative = (
        1.0
        / (state.density * sound_speed)
        * ratio ** (-(gamma + 1.0) / (2.0 * gamma))
    )
    return value, derivative


def solve_riemann_problem(
    left: PrimitiveState, right: PrimitiveState, gamma: float
) -> RiemannSolution:
    sound_left = math.sqrt(gamma * left.pressure / left.density)
    sound_right = math.sqrt(gamma * right.pressure / right.density)
    pressure = max(
        1.0e-12,
        0.5 * (left.pressure + right.pressure)
        - 0.125
        * (right.velocity - left.velocity)
        * (left.density + right.density)
        * (sound_left + sound_right),
    )
    for _ in range(80):
        left_value, left_derivative = pressure_function(pressure, left, gamma)
        right_value, right_derivative = pressure_function(pressure, right, gamma)
        residual = left_value + right_value + right.velocity - left.velocity
        updated = pressure - residual / (left_derivative + right_derivative)
        updated = max(updated, 1.0e-14)
        if abs(updated - pressure) <= 1.0e-13 * max(1.0, updated):
            pressure = updated
            break
        pressure = updated
    left_value, _ = pressure_function(pressure, left, gamma)
    right_value, _ = pressure_function(pressure, right, gamma)
    velocity = 0.5 * (
        left.velocity + right.velocity + right_value - left_value
    )

    ratio_constant = (gamma - 1.0) / (gamma + 1.0)
    if pressure > left.pressure:
        density_left = left.density * (
            pressure / left.pressure + ratio_constant
        ) / (ratio_constant * pressure / left.pressure + 1.0)
        left_outer = left.velocity - sound_left * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * pressure / left.pressure
            + (gamma - 1.0) / (2.0 * gamma)
        )
        left_inner = left_outer
        left_kind = "shock"
    else:
        density_left = left.density * (pressure / left.pressure) ** (1.0 / gamma)
        sound_star_left = sound_left * (pressure / left.pressure) ** (
            (gamma - 1.0) / (2.0 * gamma)
        )
        left_outer = left.velocity - sound_left
        left_inner = velocity - sound_star_left
        left_kind = "rarefaction"

    if pressure > right.pressure:
        density_right = right.density * (
            pressure / right.pressure + ratio_constant
        ) / (ratio_constant * pressure / right.pressure + 1.0)
        right_outer = right.velocity + sound_right * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * pressure / right.pressure
            + (gamma - 1.0) / (2.0 * gamma)
        )
        right_inner = right_outer
        right_kind = "shock"
    else:
        density_right = right.density * (pressure / right.pressure) ** (1.0 / gamma)
        sound_star_right = sound_right * (pressure / right.pressure) ** (
            (gamma - 1.0) / (2.0 * gamma)
        )
        right_inner = velocity + sound_star_right
        right_outer = right.velocity + sound_right
        right_kind = "rarefaction"

    return RiemannSolution(
        gamma=gamma,
        left=left,
        right=right,
        pressure_star=pressure,
        velocity_star=velocity,
        density_star_left=density_left,
        density_star_right=density_right,
        left_wave_kind=left_kind,
        right_wave_kind=right_kind,
        left_outer_speed=left_outer,
        left_inner_speed=left_inner,
        contact_speed=velocity,
        right_inner_speed=right_inner,
        right_outer_speed=right_outer,
    )


def exact_solution(
    coordinate: np.ndarray,
    time: float,
    interface: float,
    solution: RiemannSolution,
) -> dict[str, np.ndarray]:
    coordinate = np.asarray(coordinate, dtype=np.float64)
    density = np.empty_like(coordinate)
    velocity = np.empty_like(coordinate)
    pressure = np.empty_like(coordinate)
    if time <= 0.0:
        left_side = coordinate <= interface
        density[:] = solution.right.density
        velocity[:] = solution.right.velocity
        pressure[:] = solution.right.pressure
        density[left_side] = solution.left.density
        velocity[left_side] = solution.left.velocity
        pressure[left_side] = solution.left.pressure
    else:
        xi = (coordinate - interface) / time
        left_of_contact = xi <= solution.contact_speed

        density[left_of_contact] = solution.density_star_left
        velocity[left_of_contact] = solution.velocity_star
        pressure[left_of_contact] = solution.pressure_star
        if solution.left_wave_kind == "shock":
            left_state = xi <= solution.left_outer_speed
            density[left_state] = solution.left.density
            velocity[left_state] = solution.left.velocity
            pressure[left_state] = solution.left.pressure
        else:
            left_state = xi <= solution.left_outer_speed
            fan = (xi > solution.left_outer_speed) & (
                xi < solution.left_inner_speed
            )
            density[left_state] = solution.left.density
            velocity[left_state] = solution.left.velocity
            pressure[left_state] = solution.left.pressure
            sound_left = math.sqrt(
                solution.gamma * solution.left.pressure / solution.left.density
            )
            fan_velocity = 2.0 / (solution.gamma + 1.0) * (
                sound_left
                + 0.5 * (solution.gamma - 1.0) * solution.left.velocity
                + xi[fan]
            )
            fan_sound = 2.0 / (solution.gamma + 1.0) * (
                sound_left
                + 0.5
                * (solution.gamma - 1.0)
                * (solution.left.velocity - xi[fan])
            )
            density[fan] = solution.left.density * (
                fan_sound / sound_left
            ) ** (2.0 / (solution.gamma - 1.0))
            velocity[fan] = fan_velocity
            pressure[fan] = solution.left.pressure * (
                fan_sound / sound_left
            ) ** (2.0 * solution.gamma / (solution.gamma - 1.0))

        right_of_contact = ~left_of_contact
        density[right_of_contact] = solution.density_star_right
        velocity[right_of_contact] = solution.velocity_star
        pressure[right_of_contact] = solution.pressure_star
        if solution.right_wave_kind == "shock":
            right_state = xi >= solution.right_outer_speed
            density[right_state] = solution.right.density
            velocity[right_state] = solution.right.velocity
            pressure[right_state] = solution.right.pressure
        else:
            right_state = xi >= solution.right_outer_speed
            fan = (xi > solution.right_inner_speed) & (
                xi < solution.right_outer_speed
            )
            density[right_state] = solution.right.density
            velocity[right_state] = solution.right.velocity
            pressure[right_state] = solution.right.pressure
            sound_right = math.sqrt(
                solution.gamma * solution.right.pressure / solution.right.density
            )
            fan_velocity = 2.0 / (solution.gamma + 1.0) * (
                -sound_right
                + 0.5 * (solution.gamma - 1.0) * solution.right.velocity
                + xi[fan]
            )
            fan_sound = 2.0 / (solution.gamma + 1.0) * (
                sound_right
                + 0.5
                * (solution.gamma - 1.0)
                * (xi[fan] - solution.right.velocity)
            )
            density[fan] = solution.right.density * (
                fan_sound / sound_right
            ) ** (2.0 / (solution.gamma - 1.0))
            velocity[fan] = fan_velocity
            pressure[fan] = solution.right.pressure * (
                fan_sound / sound_right
            ) ** (2.0 * solution.gamma / (solution.gamma - 1.0))
    sound_speed = np.sqrt(solution.gamma * pressure / density)
    return {
        "density": density,
        "normal_velocity": velocity,
        "pressure": pressure,
        "mach": np.abs(velocity) / sound_speed,
    }


def wave_locations(
    solution: RiemannSolution, time: float, interface: float
) -> dict[str, float]:
    locations = {
        "left_outer": interface + solution.left_outer_speed * time,
        "contact": interface + solution.contact_speed * time,
        "right_outer": interface + solution.right_outer_speed * time,
    }
    if not np.isclose(solution.left_inner_speed, solution.left_outer_speed):
        locations["left_inner"] = interface + solution.left_inner_speed * time
    if not np.isclose(solution.right_inner_speed, solution.right_outer_speed):
        locations["right_inner"] = interface + solution.right_inner_speed * time
    return locations


def wave_styles(solution: RiemannSolution, locations: dict[str, float]):
    entries = []
    if solution.left_wave_kind == "rarefaction":
        entries.extend(
            [
                (locations["left_outer"], "rarefaction head", "#0072B2", ":"),
                (locations["left_inner"], "rarefaction tail", "#0072B2", "--"),
            ]
        )
    else:
        entries.append((locations["left_outer"], "left shock", "#D55E00", "--"))
    entries.append((locations["contact"], "contact", "#009E73", "-."))
    if solution.right_wave_kind == "shock":
        entries.append((locations["right_outer"], "right shock", "#D55E00", "--"))
    else:
        entries.extend(
            [
                (locations["right_inner"], "rarefaction tail", "#CC79A7", "--"),
                (locations["right_outer"], "rarefaction head", "#CC79A7", ":"),
            ]
        )
    return entries


def draw_wave_markers(axis: plt.Axes, entries, labels: bool) -> None:
    for location, label, color, line_style in entries:
        axis.axvline(
            location,
            color=color,
            linestyle=line_style,
            linewidth=1.0,
            alpha=0.9,
            label=label if labels else None,
            zorder=1,
        )


def focus_limits(locations: dict[str, float], profile: Profile) -> tuple[float, float]:
    left = min(locations.values()) - 0.14
    right = max(locations.values()) + 0.14
    return (
        max(float(profile.coordinate[0]), left),
        min(float(profile.coordinate[-1]), right),
    )


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def plot_profiles(
    snapshot: Snapshot,
    exact_dense: dict[str, np.ndarray],
    exact_coordinate: np.ndarray,
    normal: np.ndarray,
    solution: RiemannSolution,
    locations: dict[str, float],
    output_path: Path,
    dpi: int,
) -> None:
    panels = (
        ("density", r"Density $\rho$"),
        ("normal_velocity", r"Normal velocity $u_n$"),
        ("pressure", r"Pressure $p$"),
    )
    entries = wave_styles(solution, locations)
    x_limits = focus_limits(locations, snapshot.profile)
    figure, axes = plt.subplots(
        3, 1, figsize=(8.2, 10.6), sharex=True, constrained_layout=True
    )
    for panel_index, (axis, (name, label)) in enumerate(zip(axes, panels)):
        mean = snapshot.profile.mean[name]
        std = snapshot.profile.std[name]
        axis.fill_between(
            snapshot.profile.coordinate,
            mean - std,
            mean + std,
            color="#9ecae1",
            alpha=0.45,
            linewidth=0.0,
            label=r"projected mean $\pm 1\sigma$" if panel_index == 0 else None,
            zorder=2,
        )
        axis.plot(
            snapshot.profile.coordinate,
            mean,
            color="#0072B2",
            linewidth=1.15,
            marker="o",
            markersize=2.5,
            markerfacecolor="white",
            markeredgewidth=0.65,
            label="DGSEM projected mean" if panel_index == 0 else None,
            zorder=3,
        )
        axis.plot(
            exact_coordinate,
            exact_dense[name],
            color="#111111",
            linewidth=1.55,
            label="exact Riemann solution" if panel_index == 0 else None,
            zorder=4,
        )
        draw_wave_markers(axis, entries, labels=panel_index == 0)
        axis.set_ylabel(label)
        axis.set_xlim(*x_limits)
    axes[-1].set_xlabel(r"Projected coordinate $s=\boldsymbol{n}\cdot\boldsymbol{x}$")
    axes[0].legend(frameon=False, fontsize=8.2, ncol=2, loc="best")
    velocity_note = (
        r"$u_n$ read from velocity components"
        if snapshot.velocity_source.startswith("direct")
        else r"$u_n=M\sqrt{\gamma p/\rho}$ (Mach-derived)"
    )
    normal_text = ", ".join(f"{component:.6f}" for component in normal)
    figure.suptitle(
        "3D tilted Sod shock tube: projected profiles\n"
        f"t = {snapshot.time:g}, n = ({normal_text}), "
        f"{snapshot.mpi_ranks} MPI ranks; "
        + velocity_note,
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def plot_single_profile(
    snapshot: Snapshot,
    exact_dense: dict[str, np.ndarray],
    exact_coordinate: np.ndarray,
    solution: RiemannSolution,
    locations: dict[str, float],
    field: str,
    label: str,
    output_path: Path,
    dpi: int,
) -> None:
    mean = snapshot.profile.mean[field]
    std = snapshot.profile.std[field]
    figure, axis = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    axis.fill_between(
        snapshot.profile.coordinate,
        mean - std,
        mean + std,
        color="#9ecae1",
        alpha=0.46,
        linewidth=0.0,
        label=r"projected mean $\pm 1\sigma$",
    )
    axis.plot(
        snapshot.profile.coordinate,
        mean,
        color="#0072B2",
        linewidth=1.2,
        marker="o",
        markersize=2.8,
        markerfacecolor="white",
        markeredgewidth=0.65,
        label="DGSEM projected mean",
    )
    axis.plot(
        exact_coordinate,
        exact_dense[field],
        color="#111111",
        linewidth=1.65,
        label="exact Riemann solution",
    )
    draw_wave_markers(axis, wave_styles(solution, locations), labels=True)
    axis.set_xlim(*focus_limits(locations, snapshot.profile))
    axis.set_xlabel(r"Projected coordinate $s=\boldsymbol{n}\cdot\boldsymbol{x}$")
    axis.set_ylabel(label)
    axis.set_title(f"Tilted Sod {label.lower()} profile at t = {snapshot.time:g}")
    axis.legend(frameon=False, fontsize=8.3, ncol=2, loc="best")
    save_figure(figure, output_path, dpi)


def plot_sensor_profile(
    snapshot: Snapshot,
    solution: RiemannSolution,
    locations: dict[str, float],
    output_path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(
        2, 1, figsize=(8.4, 7.5), sharex=True, constrained_layout=True
    )
    profile = snapshot.profile
    axes[0].plot(
        profile.coordinate,
        profile.mean["shock_indicator_alpha"],
        color="#7A5195",
        linewidth=1.3,
        label="mean",
    )
    axes[0].plot(
        profile.coordinate,
        profile.maximum["shock_indicator_alpha"],
        color="#EF5675",
        linewidth=1.0,
        linestyle="--",
        label="maximum",
    )
    axes[0].set_ylabel(r"Shock indicator $\alpha$")
    axes[0].legend(frameon=False)
    axes[1].plot(
        profile.coordinate,
        profile.mean["mach"],
        color="#003F5C",
        linewidth=1.3,
        label="projected mean",
    )
    axes[1].fill_between(
        profile.coordinate,
        profile.minimum["mach"],
        profile.maximum["mach"],
        color="#7AACC2",
        alpha=0.38,
        linewidth=0.0,
        label="transverse/DG-trace range",
    )
    axes[1].set_ylabel("Mach number")
    axes[1].set_xlabel(r"Projected coordinate $s=\boldsymbol{n}\cdot\boldsymbol{x}$")
    axes[1].legend(frameon=False)
    for axis in axes:
        draw_wave_markers(axis, wave_styles(solution, locations), labels=False)
        axis.set_xlim(*focus_limits(locations, profile))
    figure.suptitle(
        f"Shock sensor and Mach projection at t = {snapshot.time:g}", fontsize=14
    )
    save_figure(figure, output_path, dpi)


def field_norm(values: np.ndarray) -> Normalize:
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    if np.isclose(minimum, maximum):
        padding = max(abs(minimum) * 1.0e-6, 1.0e-12)
        minimum -= padding
        maximum += padding
    return Normalize(vmin=minimum, vmax=maximum)


def plot_center_plane_overview(
    snapshot: Snapshot, normal: np.ndarray, output_path: Path, dpi: int
) -> None:
    panels = (
        ("density", r"Density $\rho$", "viridis"),
        ("pressure", r"Pressure $p$", "magma"),
        ("mach", "Mach number", "turbo"),
        ("shock_indicator_alpha", r"Shock indicator $\alpha$", "cividis"),
    )
    plane = snapshot.plane
    figure, axes = plt.subplots(
        2, 2, figsize=(11.6, 10.0), constrained_layout=True
    )
    for axis, (field, label, color_map) in zip(axes.flat, panels):
        values = plane.fields[field]
        image = axis.pcolormesh(
            plane.horizontal,
            plane.vertical,
            values,
            shading="auto",
            cmap=color_map,
            norm=field_norm(values),
            rasterized=True,
        )
        colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.86)
        colorbar.set_label(label)
        axis.set_title(label)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal")
    normal_text = ", ".join(f"{component:.6f}" for component in normal)
    figure.suptitle(
        f"Tilted Sod center-plane fields (z = {plane.coordinate:g})\n"
        f"t = {snapshot.time:g}, n = ({normal_text})",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def plot_center_plane_exact_error(
    snapshot: Snapshot,
    normal: np.ndarray,
    interface: float,
    solution: RiemannSolution,
    output_path: Path,
    dpi: int,
) -> None:
    plane = snapshot.plane
    horizontal_grid, vertical_grid = np.meshgrid(plane.horizontal, plane.vertical)
    projected = (
        normal[0] * horizontal_grid
        + normal[1] * vertical_grid
        + normal[2] * plane.coordinate
    )
    exact = exact_solution(projected.ravel(), snapshot.time, interface, solution)
    figure, axes = plt.subplots(
        2, 3, figsize=(15.2, 9.3), constrained_layout=True
    )
    for row, (field, label, color_map) in enumerate(
        (("density", r"Density $\rho$", "viridis"), ("pressure", r"Pressure $p$", "magma"))
    ):
        numerical = plane.fields[field]
        reference = exact[field].reshape(numerical.shape)
        error = numerical - reference
        arrays = (numerical, reference)
        shared_min = min(float(np.min(array)) for array in arrays)
        shared_max = max(float(np.max(array)) for array in arrays)
        shared_norm = Normalize(vmin=shared_min, vmax=shared_max)
        for column, (values, title) in enumerate(
            ((numerical, "DGSEM"), (reference, "exact Riemann"))
        ):
            image = axes[row, column].pcolormesh(
                plane.horizontal,
                plane.vertical,
                values,
                shading="auto",
                cmap=color_map,
                norm=shared_norm,
                rasterized=True,
            )
            figure.colorbar(image, ax=axes[row, column], pad=0.02, shrink=0.82)
            axes[row, column].set_title(f"{label}: {title}")
        error_limit = float(np.quantile(np.abs(error), 0.995))
        error_limit = max(error_limit, np.finfo(np.float64).eps)
        error_image = axes[row, 2].pcolormesh(
            plane.horizontal,
            plane.vertical,
            error,
            shading="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-error_limit, vcenter=0.0, vmax=error_limit),
            rasterized=True,
        )
        figure.colorbar(error_image, ax=axes[row, 2], pad=0.02, shrink=0.82)
        axes[row, 2].set_title(f"{label}: DGSEM - exact")
    for axis in axes.flat:
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_aspect("equal")
    figure.suptitle(
        f"Center-plane comparison at t = {snapshot.time:g}, z = {plane.coordinate:g}",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def load_history(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    history = np.genfromtxt(path, delimiter=",", names=True)
    return np.atleast_1d(history)


def plot_flow_history(
    history: np.ndarray, output_path: Path, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(11.6, 8.2), constrained_layout=True
    )
    axes[0, 0].plot(time, history["rho_min"], label=r"$\rho_{min}$")
    axes[0, 0].plot(time, history["rho_max"], label=r"$\rho_{max}$")
    axes[0, 0].axhline(0.125, color="#666666", linestyle=":", linewidth=0.9)
    axes[0, 0].axhline(1.0, color="#666666", linestyle=":", linewidth=0.9)
    axes[0, 0].set_ylabel("Density extrema")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(time, history["pressure_min"], label=r"$p_{min}$")
    axes[0, 1].plot(time, history["pressure_max"], label=r"$p_{max}$")
    axes[0, 1].axhline(0.1, color="#666666", linestyle=":", linewidth=0.9)
    axes[0, 1].axhline(1.0, color="#666666", linestyle=":", linewidth=0.9)
    axes[0, 1].set_ylabel("Pressure extrema")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(time, history["max_mach"], color="#0072B2")
    axes[1, 0].set_ylabel("Maximum Mach number")
    axes[1, 0].set_xlabel("Time")

    axes[1, 1].plot(
        time,
        100.0 * history["troubled_fraction"],
        color="#D55E00",
        label="troubled elements",
    )
    axes[1, 1].plot(
        time,
        100.0 * history["alpha_mean"],
        color="#009E73",
        label=r"mean $\alpha$",
    )
    axes[1, 1].plot(
        time,
        100.0 * history["alpha_max"],
        color="#CC79A7",
        linestyle="--",
        label=r"max $\alpha$",
    )
    axes[1, 1].set_ylabel("Fraction / indicator (%)")
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    for axis in axes.flat[:2]:
        axis.set_xlabel("Time")
    figure.suptitle("Tilted Sod flow and shock-sensor history", fontsize=14)
    save_figure(figure, output_path, dpi)


def plot_run_history(
    history: np.ndarray, normal: np.ndarray, output_path: Path, dpi: int
) -> None:
    time = history["time"]
    figure, axes = plt.subplots(
        2, 2, figsize=(11.6, 8.2), constrained_layout=True
    )
    positive_dt = history["dt"] > 0.0
    axes[0, 0].semilogy(
        time[positive_dt], history["dt"][positive_dt], color="#0072B2"
    )
    axes[0, 0].set_ylabel(r"Accepted $\Delta t$")
    axes[0, 0].set_xlabel("Time")

    axes[0, 1].plot(
        time, history["rejected_steps"], label="rejected steps", color="#D55E00"
    )
    axes[0, 1].plot(
        time,
        history["limited_elements"],
        label="limited elements",
        color="#009E73",
    )
    axes[0, 1].set_ylabel("Cumulative count")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].legend(frameon=False)

    momentum_normal = (
        normal[0] * history["momentum_x_change"]
        + normal[1] * history["momentum_y_change"]
        + normal[2] * history["momentum_z_change"]
    )
    axes[1, 0].plot(time, history["mass_change"], label="mass")
    axes[1, 0].plot(time, momentum_normal, label="normal momentum")
    axes[1, 0].plot(time, history["energy_change"], label="energy")
    axes[1, 0].set_ylabel("Global integral change")
    axes[1, 0].set_xlabel("Time")
    axes[1, 0].legend(frameon=False, fontsize=8.5)

    axes[1, 1].plot(
        history["step"], history["wall_time_seconds"], color="#7A5195"
    )
    axes[1, 1].set_ylabel("Wall time (s)")
    axes[1, 1].set_xlabel("Time step")
    figure.suptitle(
        "Tilted Sod time-step and run diagnostics\n"
        "Global integral changes include flux through transmissive boundaries",
        fontsize=14,
    )
    save_figure(figure, output_path, dpi)


def normalized_error_metrics(
    coordinate: np.ndarray,
    numerical: np.ndarray,
    exact: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    selected_s = coordinate[mask]
    error = numerical[mask] - exact[mask]
    if selected_s.size < 2:
        return {"l1": float("nan"), "l2": float("nan"), "linf": float("nan")}
    length = float(selected_s[-1] - selected_s[0])
    if length <= 0.0:
        return {"l1": float("nan"), "l2": float("nan"), "linf": float("nan")}
    return {
        "l1": float(np.trapezoid(np.abs(error), selected_s) / length),
        "l2": float(math.sqrt(np.trapezoid(error * error, selected_s) / length)),
        "linf": float(np.max(np.abs(error))),
    }


def estimate_jump_position(
    coordinate: np.ndarray,
    values: np.ndarray,
    expected: float,
    half_width: float,
) -> float:
    gradient = np.abs(np.gradient(values, coordinate))
    selected = np.abs(coordinate - expected) <= half_width
    if not np.any(selected):
        return float("nan")
    indices = np.flatnonzero(selected)
    return float(coordinate[indices[np.argmax(gradient[selected])]])


def write_profile_csv(
    path: Path,
    profile: Profile,
    exact_at_profile: dict[str, np.ndarray],
) -> None:
    headers = ["s", "sample_count"]
    for name in PROFILE_FIELDS:
        headers.extend(
            [
                f"{name}_mean",
                f"{name}_std",
                f"{name}_min",
                f"{name}_max",
            ]
        )
    headers.extend(["density_exact", "normal_velocity_exact", "pressure_exact"])
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for row_index, coordinate in enumerate(profile.coordinate):
            row: list[float | int] = [float(coordinate), int(profile.count[row_index])]
            for name in PROFILE_FIELDS:
                row.extend(
                    [
                        float(profile.mean[name][row_index]),
                        float(profile.std[name][row_index]),
                        float(profile.minimum[name][row_index]),
                        float(profile.maximum[name][row_index]),
                    ]
                )
            row.extend(
                [
                    float(exact_at_profile["density"][row_index]),
                    float(exact_at_profile["normal_velocity"][row_index]),
                    float(exact_at_profile["pressure"][row_index]),
                ]
            )
            writer.writerow(row)


def write_exact_csv(
    path: Path, coordinate: np.ndarray, exact: dict[str, np.ndarray]
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["s", "density", "normal_velocity", "pressure", "mach"])
        for row in zip(
            coordinate,
            exact["density"],
            exact["normal_velocity"],
            exact["pressure"],
            exact["mach"],
        ):
            writer.writerow([float(value) for value in row])


def build_summary(
    snapshot: Snapshot,
    history_path: Path | None,
    history: np.ndarray | None,
    normal: np.ndarray,
    interface: float,
    solution: RiemannSolution,
    locations: dict[str, float],
    exact_at_profile: dict[str, np.ndarray],
) -> dict[str, object]:
    coordinate = snapshot.profile.coordinate
    window_left, window_right = focus_limits(locations, snapshot.profile)
    wave_window = (coordinate >= window_left) & (coordinate <= window_right)
    spacing = float(np.median(np.diff(coordinate)))
    smooth = wave_window.copy()
    for location in locations.values():
        smooth &= np.abs(coordinate - location) > 2.5 * spacing

    errors: dict[str, object] = {}
    transverse_spread: dict[str, object] = {}
    for name in ("density", "normal_velocity", "pressure"):
        errors[name] = {
            "wave_window": normalized_error_metrics(
                coordinate,
                snapshot.profile.mean[name],
                exact_at_profile[name],
                wave_window,
            ),
            "smooth_region": normalized_error_metrics(
                coordinate,
                snapshot.profile.mean[name],
                exact_at_profile[name],
                smooth,
            ),
        }
        transverse_spread[name] = {
            "maximum_standard_deviation_in_wave_window": float(
                np.max(snapshot.profile.std[name][wave_window])
            ),
            "maximum_range_in_wave_window": float(
                np.max(
                    snapshot.profile.maximum[name][wave_window]
                    - snapshot.profile.minimum[name][wave_window]
                )
            ),
        }

    shock_position = estimate_jump_position(
        coordinate,
        snapshot.profile.mean["pressure"],
        locations["right_outer"],
        0.09,
    )
    contact_position = estimate_jump_position(
        coordinate,
        snapshot.profile.mean["density"],
        locations["contact"],
        0.07,
    )
    final_history: dict[str, float] | None = None
    if history is not None:
        final_history = {
            name: float(history[name][-1])
            for name in history.dtype.names or ()
        }

    return {
        "case": "3D tilted Sod shock tube MPI",
        "source_snapshot": str(snapshot.pvtu_path),
        "history_csv": str(history_path) if history_path else None,
        "step": snapshot.step,
        "time": snapshot.time,
        "mpi_ranks": snapshot.mpi_ranks,
        "point_samples": snapshot.point_count,
        "visualization_cells": snapshot.cell_count,
        "bounds": snapshot.bounds,
        "normal": [float(value) for value in normal],
        "projected_coordinate": "s = n dot x",
        "velocity_source": snapshot.velocity_source,
        "velocity_note": (
            "Normal velocity is directly projected from saved velocity components."
            if snapshot.velocity_source.startswith("direct")
            else "The VTK omitted velocity components; u_n is reconstructed as "
            "Mach*sqrt(gamma*p/rho), using the nonnegative one-dimensional Sod "
            "flow direction."
        ),
        "gamma": solution.gamma,
        "initial_states": {
            "left": solution.left.__dict__,
            "right": solution.right.__dict__,
            "interface": interface,
        },
        "exact_star_state": {
            "pressure": solution.pressure_star,
            "normal_velocity": solution.velocity_star,
            "density_left": solution.density_star_left,
            "density_right": solution.density_star_right,
        },
        "exact_wave_speeds": {
            "left_outer": solution.left_outer_speed,
            "left_inner": solution.left_inner_speed,
            "contact": solution.contact_speed,
            "right_inner": solution.right_inner_speed,
            "right_outer": solution.right_outer_speed,
        },
        "exact_wave_locations": locations,
        "estimated_numerical_jump_locations": {
            "contact": contact_position,
            "contact_error": contact_position - locations["contact"],
            "right_shock": shock_position,
            "right_shock_error": shock_position - locations["right_outer"],
        },
        "field_ranges": snapshot.field_ranges,
        "profile_error_metrics": errors,
        "transverse_spread": transverse_spread,
        "final_history_row": final_history,
        "integral_change_note": (
            "The run uses transmissive boundaries, so global integral changes are "
            "not closed-domain conservation errors once waves exchange flux with the boundary."
        ),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot distributed 3D tilted-Sod output against the exact 1D Euler "
            "Riemann solution."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--normal", type=float, nargs=3, default=(1.0, 1.0, 1.0), metavar=("NX", "NY", "NZ")
    )
    parser.add_argument("--gamma", type=float, default=1.4)
    parser.add_argument("--interface", type=float, default=0.0)
    parser.add_argument("--slice-z", type=float, default=0.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-tag", default="shock_validation_3d_mpi_sod")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    configure_plot_style()
    input_dir = args.input_dir.expanduser().resolve()
    pvtu_path = discover_snapshot(input_dir)
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else pvtu_path.parent / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    normal = np.asarray(args.normal, dtype=np.float64)
    magnitude = float(np.linalg.norm(normal))
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        raise ValueError("--normal must have a positive finite magnitude")
    normal /= magnitude
    if args.gamma <= 1.0:
        raise ValueError("--gamma must be greater than one")

    print(f"Reading {pvtu_path}", flush=True)
    snapshot = aggregate_snapshot(
        pvtu_path, normal, args.gamma, args.slice_z
    )
    left = PrimitiveState(1.0, 0.0, 1.0)
    right = PrimitiveState(0.125, 0.0, 0.1)
    solution = solve_riemann_problem(left, right, args.gamma)
    locations = wave_locations(solution, snapshot.time, args.interface)
    exact_coordinate = np.linspace(
        snapshot.profile.coordinate[0], snapshot.profile.coordinate[-1], 6000
    )
    exact_dense = exact_solution(
        exact_coordinate, snapshot.time, args.interface, solution
    )
    exact_at_profile = exact_solution(
        snapshot.profile.coordinate, snapshot.time, args.interface, solution
    )

    tag = f"{args.output_tag}_{pvtu_path.parent.name}"
    outputs = {
        "profiles": output_dir / f"{tag}_profiles_exact_comparison.png",
        "density": output_dir / f"{tag}_density_profile.png",
        "normal_velocity": output_dir / f"{tag}_normal_velocity_profile.png",
        "pressure": output_dir / f"{tag}_pressure_profile.png",
        "sensor": output_dir / f"{tag}_shock_sensor_profile.png",
        "plane_overview": output_dir / f"{tag}_center_plane_overview.png",
        "plane_error": output_dir / f"{tag}_center_plane_exact_error.png",
        "profile_csv": output_dir / f"{tag}_projected_profile.csv",
        "exact_csv": output_dir / f"{tag}_exact_riemann_solution.csv",
        "summary": output_dir / f"{tag}_summary.json",
    }
    plot_profiles(
        snapshot,
        exact_dense,
        exact_coordinate,
        normal,
        solution,
        locations,
        outputs["profiles"],
        args.dpi,
    )
    for field, label in (
        ("density", r"Density $\rho$"),
        ("normal_velocity", r"Normal velocity $u_n$"),
        ("pressure", r"Pressure $p$"),
    ):
        plot_single_profile(
            snapshot,
            exact_dense,
            exact_coordinate,
            solution,
            locations,
            field,
            label,
            outputs[field],
            args.dpi,
        )
    plot_sensor_profile(
        snapshot, solution, locations, outputs["sensor"], args.dpi
    )
    plot_center_plane_overview(
        snapshot, normal, outputs["plane_overview"], args.dpi
    )
    plot_center_plane_exact_error(
        snapshot,
        normal,
        args.interface,
        solution,
        outputs["plane_error"],
        args.dpi,
    )
    write_profile_csv(outputs["profile_csv"], snapshot.profile, exact_at_profile)
    write_exact_csv(outputs["exact_csv"], exact_coordinate, exact_dense)

    history_path = discover_history(pvtu_path)
    history = load_history(history_path)
    if history is not None:
        outputs["flow_history"] = output_dir / f"{tag}_flow_history.png"
        outputs["run_history"] = output_dir / f"{tag}_run_history.png"
        plot_flow_history(history, outputs["flow_history"], args.dpi)
        plot_run_history(history, normal, outputs["run_history"], args.dpi)

    summary = build_summary(
        snapshot,
        history_path,
        history,
        normal,
        args.interface,
        solution,
        locations,
        exact_at_profile,
    )
    summary["generated_files"] = [str(path) for path in outputs.values()]
    outputs["summary"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} files to {output_dir}")


if __name__ == "__main__":
    main()
