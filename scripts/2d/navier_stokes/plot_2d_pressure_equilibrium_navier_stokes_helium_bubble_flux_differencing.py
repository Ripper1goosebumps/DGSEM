#!/usr/bin/env python3
"""Plot pressure-equilibrium Navier-Stokes helium-bubble FD output.

The reader is specific to the stage-one six-variable model with split-form
flux differencing, BR1 viscous terms, constant viscosity and Prandtl number,
and no species diffusion. It validates every MPI shard before plotting and
derives viscous diagnostics from the P3 LGL nodal fields.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from numpy.polynomial.legendre import Legendre
import pandas as pd


FILE_PREFIX = (
    "pressure_equilibrium_navier_stokes_helium_bubble_flux_differencing"
)
MANIFEST_GLOB = (
    "pressure_equilibrium_navier_stokes_helium_bubble_t*us_manifest.csv"
)
REQUIRED_COLUMNS = {
    "time_s",
    "mesh_revision",
    "rank",
    "global_leaf",
    "level",
    "node",
    "x_m",
    "y_m",
    "rho_kg_m3",
    "u_m_s",
    "v_m_s",
    "p_theta_pa",
    "p_eos_pa",
    "p_mismatch_pa",
    "rho_air_kg_m3",
    "rho_he_kg_m3",
    "Y_he",
    "theta",
    "gamma_mix",
    "T_K",
    "amr_indicator",
    "hg_alpha",
}
SCAN_COLUMNS = (
    "rho_kg_m3",
    "u_m_s",
    "v_m_s",
    "p_theta_pa",
    "theta",
    "T_K",
)


@dataclass(frozen=True)
class Snapshot:
    manifest: Path
    time_us: int
    metadata: dict[str, object]
    shards: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Geometry:
    subcells: np.ndarray
    leaves: np.ndarray
    subcell_values: dict[str, np.ndarray]
    leaf_values: dict[str, np.ndarray]
    subcell_area: np.ndarray
    subcell_centres: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to <input-dir>/plots."
    )
    parser.add_argument(
        "--output-tag", help="Defaults to the batch number in input-dir."
    )
    parser.add_argument(
        "--times-us", help="Optional comma-separated snapshot times in us."
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def infer_batch_tag(input_dir: Path, requested: str | None) -> str:
    if requested:
        return requested.strip().strip("_")
    match = re.search(r"batch[_-]?(\d+)", input_dir.name, re.IGNORECASE)
    if match:
        return f"batch{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9]+", "_", input_dir.name).strip("_")


def requested_times(value: str | None) -> set[int] | None:
    if value is None:
        return None
    result = {int(item.strip()) for item in value.split(",") if item.strip()}
    if not result:
        raise ValueError("--times-us contains no integer times.")
    return result


def output_name(batch_tag: str, quantity: str, suffix: str = ".png") -> str:
    return f"{FILE_PREFIX}_{batch_tag}_{quantity}{suffix}"


def parse_manifest(path: Path) -> Snapshot:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    try:
        rank_header = next(
            index for index, row in enumerate(rows) if row and row[0] == "rank"
        )
    except StopIteration as exc:
        raise RuntimeError(f"Manifest has no rank table: {path}") from exc

    raw = {
        row[0]: row[1]
        for row in rows[:rank_header]
        if len(row) >= 2 and row[0]
    }
    required = {
        "time_s",
        "equation_model",
        "parabolic_operator",
        "transport_model",
        "dynamic_viscosity_pa_s",
        "prandtl_number",
        "species_diffusion",
        "diffusive_enthalpy_transport",
        "gradient_variables",
        "global_leaves",
        "global_mortars",
        "mesh_revision",
        "degree",
        "root_mesh",
        "shock_mach",
        "volume_integral",
        "volume_flux",
        "theta_volume_form",
        "theta_interface_speed",
        "surface_flux",
        "subcell_flux",
        "subcell_reconstruction",
        "hg_variable",
        "hg_alpha_max",
        "hg_alpha_min",
        "hllc_fallback_count",
    }
    missing = required.difference(raw)
    if missing:
        raise RuntimeError(
            f"{path.name} is missing metadata: {', '.join(sorted(missing))}"
        )

    expected_strings = {
        "equation_model": (
            "pressure-equilibrium-multicomponent-navier-stokes-stage-one"
        ),
        "parabolic_operator": "br1",
        "transport_model": "constant-mu-pr-no-species-diffusion",
        "species_diffusion": "off",
        "diffusive_enthalpy_transport": "off",
        "volume_integral": "flux-differencing",
        "volume_flux": "pressure-equilibrium-split",
        "theta_volume_form": "flux-differencing-split",
        "theta_interface_speed": "hllc-contact",
        "surface_flux": "pressure-equilibrium-hllc",
        "subcell_flux": "pressure-equilibrium-hllc",
    }
    for key, expected in expected_strings.items():
        if raw[key] != expected:
            raise RuntimeError(
                f"Unexpected {key}={raw[key]!r} in {path.name}; "
                f"expected {expected!r}."
            )
    gradient_variables = set(raw["gradient_variables"].split("-"))
    if gradient_variables != {"u", "v", "T", "Y_he"}:
        raise RuntimeError(
            f"Unexpected BR1 gradient variables in {path.name}: "
            f"{raw['gradient_variables']}"
        )

    header = rows[rank_header]
    shards = tuple(
        dict(zip(header, row)) for row in rows[rank_header + 1 :] if row
    )
    if not shards:
        raise RuntimeError(f"Manifest has no rank shards: {path}")
    time_s = float(raw["time_s"])
    metadata: dict[str, object] = {
        "time_s": time_s,
        "time_us": int(round(time_s * 1.0e6)),
        "equation_model": raw["equation_model"],
        "parabolic_operator": raw["parabolic_operator"],
        "transport_model": raw["transport_model"],
        "dynamic_viscosity_pa_s": float(raw["dynamic_viscosity_pa_s"]),
        "prandtl_number": float(raw["prandtl_number"]),
        "species_diffusion": raw["species_diffusion"],
        "diffusive_enthalpy_transport": raw["diffusive_enthalpy_transport"],
        "gradient_variables": raw["gradient_variables"],
        "global_leaves": int(raw["global_leaves"]),
        "global_mortars": int(raw["global_mortars"]),
        "mesh_revision": int(raw["mesh_revision"]),
        "degree": int(raw["degree"]),
        "root_mesh": raw["root_mesh"],
        "interface": raw.get("interface", "unknown"),
        "helium": raw.get("helium", "unknown"),
        "shock_mach": float(raw["shock_mach"]),
        "volume_integral": raw["volume_integral"],
        "volume_flux": raw["volume_flux"],
        "theta_volume_form": raw["theta_volume_form"],
        "theta_interface_speed": raw["theta_interface_speed"],
        "surface_flux": raw["surface_flux"],
        "subcell_flux": raw["subcell_flux"],
        "subcell_reconstruction": raw["subcell_reconstruction"],
        "hg_variable": raw["hg_variable"],
        "hg_alpha_max": float(raw["hg_alpha_max"]),
        "hg_alpha_min": float(raw["hg_alpha_min"]),
        "hllc_fallback_count": int(raw["hllc_fallback_count"]),
        "num_ranks": len(shards),
    }
    return Snapshot(
        path,
        int(metadata["time_us"]),
        metadata,
        shards,
    )


def discover_snapshots(input_dir: Path, times: set[int] | None) -> list[Snapshot]:
    snapshots = sorted(
        (parse_manifest(path) for path in input_dir.glob(MANIFEST_GLOB)),
        key=lambda item: item.time_us,
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No manifests matching {MANIFEST_GLOB} in {input_dir}"
        )
    if times is not None:
        snapshots = [item for item in snapshots if item.time_us in times]
        missing = times.difference(item.time_us for item in snapshots)
        if missing:
            raise ValueError(
                "Missing requested times: "
                + ", ".join(str(value) for value in sorted(missing))
                + " us"
            )
    if len({item.time_us for item in snapshots}) != len(snapshots):
        raise RuntimeError("Duplicate snapshot times were found.")
    reference = snapshots[0].metadata
    fixed_keys = (
        "equation_model",
        "parabolic_operator",
        "transport_model",
        "dynamic_viscosity_pa_s",
        "prandtl_number",
        "species_diffusion",
        "degree",
        "root_mesh",
        "shock_mach",
        "volume_integral",
        "volume_flux",
        "theta_volume_form",
        "surface_flux",
        "subcell_flux",
        "subcell_reconstruction",
        "num_ranks",
    )
    for snapshot in snapshots[1:]:
        for key in fixed_keys:
            if snapshot.metadata[key] != reference[key]:
                raise RuntimeError(
                    f"Metadata {key} changes at {snapshot.time_us} us."
                )
    return snapshots


def shard_path(snapshot: Snapshot, shard: dict[str, str]) -> Path:
    return snapshot.manifest.parent / shard["file"]


def load_snapshot(snapshot: Snapshot) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    loaded_leaves = 0
    for shard in sorted(snapshot.shards, key=lambda item: int(item["rank"])):
        path = shard_path(snapshot, shard)
        if not path.exists():
            raise FileNotFoundError(f"Missing MPI shard: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path.name} is missing columns: {', '.join(sorted(missing))}"
            )
        expected = int(shard["owned_leaves"])
        actual = int(frame.global_leaf.nunique())
        if actual != expected:
            raise RuntimeError(
                f"{path.name} has {actual} leaves; expected {expected}."
            )
        if not frame.empty:
            ranks = frame["rank"].unique()
            if len(ranks) != 1 or int(ranks[0]) != int(shard["rank"]):
                raise RuntimeError(f"Rank column does not match {path.name}.")
            frames.append(frame)
        loaded_leaves += actual
    expected_leaves = int(snapshot.metadata["global_leaves"])
    if loaded_leaves != expected_leaves:
        raise RuntimeError(
            f"Loaded {loaded_leaves} leaves at {snapshot.time_us} us; "
            f"expected {expected_leaves}."
        )
    data = pd.concat(frames, ignore_index=True)
    data.sort_values(["global_leaf", "node"], inplace=True, ignore_index=True)
    if data.duplicated(["global_leaf", "node"]).any():
        raise RuntimeError(f"Duplicate nodes at {snapshot.time_us} us.")
    nodes_per_leaf = (int(snapshot.metadata["degree"]) + 1) ** 2
    expected_rows = expected_leaves * nodes_per_leaf
    if len(data) != expected_rows:
        raise RuntimeError(
            f"Loaded {len(data)} nodes at {snapshot.time_us} us; "
            f"expected {expected_rows}."
        )
    expected_nodes = np.tile(np.arange(nodes_per_leaf), expected_leaves)
    if not np.array_equal(data.node.to_numpy(dtype=int), expected_nodes):
        raise RuntimeError(f"Incomplete node numbering at {snapshot.time_us} us.")
    return data


def scan_limits(snapshots: list[Snapshot]) -> dict[str, float]:
    limits = {
        "rho_min": math.inf,
        "rho_max": -math.inf,
        "pressure_min_kpa": math.inf,
        "pressure_max_kpa": -math.inf,
        "temperature_min": math.inf,
        "temperature_max": -math.inf,
        "theta_min": math.inf,
        "theta_max": -math.inf,
        "speed_max": 0.0,
    }
    for snapshot in snapshots:
        for shard in snapshot.shards:
            frame = pd.read_csv(shard_path(snapshot, shard), usecols=SCAN_COLUMNS)
            if frame.empty:
                continue
            limits["rho_min"] = min(
                limits["rho_min"], float(frame.rho_kg_m3.min())
            )
            limits["rho_max"] = max(
                limits["rho_max"], float(frame.rho_kg_m3.max())
            )
            pressure = frame.p_theta_pa / 1000.0
            limits["pressure_min_kpa"] = min(
                limits["pressure_min_kpa"], float(pressure.min())
            )
            limits["pressure_max_kpa"] = max(
                limits["pressure_max_kpa"], float(pressure.max())
            )
            limits["temperature_min"] = min(
                limits["temperature_min"], float(frame.T_K.min())
            )
            limits["temperature_max"] = max(
                limits["temperature_max"], float(frame.T_K.max())
            )
            limits["theta_min"] = min(
                limits["theta_min"], float(frame.theta.min())
            )
            limits["theta_max"] = max(
                limits["theta_max"], float(frame.theta.max())
            )
            speed = np.hypot(frame.u_m_s.to_numpy(), frame.v_m_s.to_numpy())
            limits["speed_max"] = max(
                limits["speed_max"], float(np.max(speed))
            )
    if not all(np.isfinite(value) for value in limits.values()):
        raise RuntimeError("Unable to determine finite global plotting limits.")
    return limits


def lgl_differentiation_matrix(degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("Polynomial degree must be at least one.")
    nodes = np.concatenate(
        ([-1.0], Legendre.basis(degree).deriv().roots(), [1.0])
    )
    weights = np.ones_like(nodes)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(
            nodes[index] - np.delete(nodes, index)
        )
    derivative = np.zeros((len(nodes), len(nodes)))
    for row in range(len(nodes)):
        for column in range(len(nodes)):
            if row != column:
                derivative[row, column] = (
                    weights[column]
                    / weights[row]
                    / (nodes[row] - nodes[column])
                )
        derivative[row, row] = -np.sum(derivative[row])
    return derivative


def build_geometry(
    data: pd.DataFrame,
    degree: int,
    dynamic_viscosity: float,
    prandtl_number: float,
) -> Geometry:
    nodes_1d = degree + 1
    leaf_count = int(data.global_leaf.nunique())

    def nodal(name: str) -> np.ndarray:
        return data[name].to_numpy(dtype=float).reshape(
            leaf_count, nodes_1d, nodes_1d
        )

    x = nodal("x_m")
    y = nodal("y_m")
    rho = nodal("rho_kg_m3")
    u = nodal("u_m_s")
    v = nodal("v_m_s")
    p_theta = nodal("p_theta_pa")
    p_eos = nodal("p_eos_pa")
    mismatch = nodal("p_mismatch_pa")
    helium = nodal("Y_he")
    theta = nodal("theta")
    gamma = nodal("gamma_mix")
    temperature = nodal("T_K")

    lower_left = np.stack((x[:, :-1, :-1], y[:, :-1, :-1]), axis=-1)
    lower_right = np.stack((x[:, :-1, 1:], y[:, :-1, 1:]), axis=-1)
    upper_right = np.stack((x[:, 1:, 1:], y[:, 1:, 1:]), axis=-1)
    upper_left = np.stack((x[:, 1:, :-1], y[:, 1:, :-1]), axis=-1)
    subcells = np.stack(
        (lower_left, lower_right, upper_right, upper_left), axis=-2
    ).reshape(-1, 4, 2)
    leaves = np.stack(
        (
            np.stack((x[:, 0, 0], y[:, 0, 0]), axis=-1),
            np.stack((x[:, 0, -1], y[:, 0, -1]), axis=-1),
            np.stack((x[:, -1, -1], y[:, -1, -1]), axis=-1),
            np.stack((x[:, -1, 0], y[:, -1, 0]), axis=-1),
        ),
        axis=1,
    )

    def subcell_average(values: np.ndarray) -> np.ndarray:
        return (
            0.25
            * (
                values[:, :-1, :-1]
                + values[:, :-1, 1:]
                + values[:, 1:, 1:]
                + values[:, 1:, :-1]
            )
        ).reshape(-1)

    derivative = lgl_differentiation_matrix(degree)

    def derivative_x(field: np.ndarray) -> np.ndarray:
        field_xi = np.einsum("ij,lkj->lki", derivative, field)
        x_xi = np.einsum("ij,lkj->lki", derivative, x)
        return np.divide(
            field_xi,
            x_xi,
            out=np.zeros_like(field),
            where=np.abs(x_xi) > 0.0,
        )

    def derivative_y(field: np.ndarray) -> np.ndarray:
        field_eta = np.einsum("ij,ljk->lik", derivative, field)
        y_eta = np.einsum("ij,ljk->lik", derivative, y)
        return np.divide(
            field_eta,
            y_eta,
            out=np.zeros_like(field),
            where=np.abs(y_eta) > 0.0,
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        drho_dx = derivative_x(rho)
        drho_dy = derivative_y(rho)
        du_dx = derivative_x(u)
        du_dy = derivative_y(u)
        dv_dx = derivative_x(v)
        dv_dy = derivative_y(v)
        dtemperature_dx = derivative_x(temperature)
        dtemperature_dy = derivative_y(temperature)

    density_gradient = np.hypot(drho_dx, drho_dy)
    relative_density_gradient = density_gradient / np.maximum(
        rho, np.finfo(float).tiny
    )
    vorticity = dv_dx - du_dy
    dilatation = du_dx + dv_dy
    shear_strain = 0.5 * (du_dy + dv_dx)
    strain_rate = np.sqrt(
        2.0 * (du_dx**2 + dv_dy**2 + 2.0 * shear_strain**2)
    )
    tau_xx = 2.0 * dynamic_viscosity * (du_dx - dilatation / 3.0)
    tau_yy = 2.0 * dynamic_viscosity * (dv_dy - dilatation / 3.0)
    tau_xy = dynamic_viscosity * (du_dy + dv_dx)
    viscous_dissipation = (
        tau_xx * du_dx
        + tau_yy * dv_dy
        + tau_xy * (du_dy + dv_dx)
    )
    gas_constant = p_theta / np.maximum(
        rho * temperature, np.finfo(float).tiny
    )
    cp = gamma * gas_constant / np.maximum(
        gamma - 1.0, np.finfo(float).tiny
    )
    conductivity = dynamic_viscosity * cp / prandtl_number
    temperature_gradient = np.hypot(dtemperature_dx, dtemperature_dy)
    heat_flux = conductivity * temperature_gradient
    relative_mismatch = 100.0 * mismatch / np.maximum(np.abs(p_theta), 1.0)

    subcell_values = {
        "density": subcell_average(rho),
        "pressure_theta_kpa": subcell_average(p_theta) / 1000.0,
        "pressure_eos_kpa": subcell_average(p_eos) / 1000.0,
        "pressure_mismatch_kpa": subcell_average(mismatch) / 1000.0,
        "relative_mismatch_percent": subcell_average(relative_mismatch),
        "helium_mass_fraction": subcell_average(helium),
        "theta": subcell_average(theta),
        "temperature": subcell_average(temperature),
        "speed": subcell_average(np.hypot(u, v)),
        "density_gradient": subcell_average(density_gradient),
        "relative_density_gradient": subcell_average(
            relative_density_gradient
        ),
        "vorticity": subcell_average(vorticity),
        "dilatation": subcell_average(dilatation),
        "strain_rate": subcell_average(strain_rate),
        "viscous_dissipation": subcell_average(viscous_dissipation),
        "temperature_gradient": subcell_average(temperature_gradient),
        "heat_flux": subcell_average(heat_flux),
        "conductivity": subcell_average(conductivity),
    }
    first = np.arange(0, len(data), nodes_1d**2)
    leaf_values = {
        "level": data.level.to_numpy(dtype=float)[first],
        "amr_indicator": data.amr_indicator.to_numpy(dtype=float)[first],
        "hg_alpha": data.hg_alpha.to_numpy(dtype=float)[first],
        "helium_variation": np.ptp(helium, axis=(1, 2)),
        "pressure_variation": np.ptp(p_theta, axis=(1, 2)),
    }
    polygon_x = subcells[:, :, 0]
    polygon_y = subcells[:, :, 1]
    area = 0.5 * np.abs(
        np.sum(
            polygon_x * np.roll(polygon_y, -1, axis=1)
            - polygon_y * np.roll(polygon_x, -1, axis=1),
            axis=1,
        )
    )
    return Geometry(
        subcells,
        leaves,
        subcell_values,
        leaf_values,
        area,
        np.mean(subcells, axis=1),
    )


def configure_style() -> None:
    plt.style.use("seaborn-v0_8-white")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "savefig.facecolor": "white",
        }
    )


def configure_domain(
    axis: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
) -> None:
    xmin, xmax, ymin, ymax = bounds
    axis.set_xlim(xmin, xmax)
    axis.set_ylim(ymin, ymax)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_title(title)


def add_collection(
    axis: plt.Axes,
    polygons: np.ndarray,
    values: np.ndarray,
    *,
    cmap: str | mcolors.Colormap,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: mcolors.Normalize | None = None,
    edges: bool = False,
) -> PolyCollection:
    artist = PolyCollection(
        polygons,
        array=values,
        cmap=cmap,
        norm=norm,
        edgecolors=(0.04, 0.04, 0.04, 0.58) if edges else "none",
        linewidths=0.11 if edges else 0.0,
        rasterized=True,
    )
    if norm is None and vmin is not None and vmax is not None:
        artist.set_clim(vmin, vmax)
    axis.add_collection(artist)
    return artist


def plot_field(
    output: Path,
    polygons: np.ndarray,
    values: np.ndarray,
    bounds: tuple[float, float, float, float],
    title: str,
    label: str,
    cmap: str | mcolors.Colormap,
    dpi: int,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: mcolors.Normalize | None = None,
    edges: bool = False,
    ticks: np.ndarray | None = None,
) -> None:
    figure, axis = plt.subplots(figsize=(11.2, 3.55), constrained_layout=True)
    artist = add_collection(
        axis,
        polygons,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        edges=edges,
    )
    configure_domain(axis, bounds, title)
    colorbar = figure.colorbar(
        artist, ax=axis, label=label, pad=0.018, shrink=0.91
    )
    if ticks is not None:
        colorbar.set_ticks(ticks)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def robust_upper(values: np.ndarray, percentile: float = 99.7) -> float:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 1.0
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def robust_symmetric(values: np.ndarray, percentile: float = 99.7) -> float:
    finite = np.abs(values[np.isfinite(values)])
    if not finite.size:
        return 1.0
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def normalized_schlieren(values: np.ndarray) -> np.ndarray:
    return np.clip(values / robust_upper(values, 99.5), 0.0, 1.0)


def level_style(levels: np.ndarray) -> tuple[mcolors.Colormap, mcolors.BoundaryNorm]:
    minimum = int(np.min(levels))
    maximum = int(np.max(levels))
    cmap = plt.get_cmap("viridis", maximum - minimum + 1)
    norm = mcolors.BoundaryNorm(
        np.arange(minimum - 0.5, maximum + 1.5), cmap.N
    )
    return cmap, norm


def plot_amr_diagnostics(
    output: Path,
    geometry: Geometry,
    bounds: tuple[float, float, float, float],
    time_us: int,
    dpi: int,
) -> None:
    levels = geometry.leaf_values["level"]
    level_cmap, level_norm = level_style(levels)
    panels = (
        (
            levels,
            level_cmap,
            level_norm,
            "AMR level and leaf mesh",
            "level",
            True,
        ),
        (
            geometry.leaf_values["amr_indicator"],
            "inferno",
            mcolors.Normalize(
                0.0,
                max(
                    0.1,
                    float(np.max(geometry.leaf_values["amr_indicator"])),
                ),
            ),
            "AMR indicator",
            "indicator",
            False,
        ),
        (
            geometry.leaf_values["hg_alpha"],
            "plasma",
            mcolors.Normalize(
                0.0, max(0.5, float(np.max(geometry.leaf_values["hg_alpha"])))
            ),
            "HG blending factor",
            r"$\alpha$",
            False,
        ),
    )
    figure, axes = plt.subplots(
        3, 1, figsize=(11.2, 8.8), constrained_layout=True
    )
    for axis, (values, cmap, norm, title, label, edges) in zip(axes, panels):
        artist = add_collection(
            axis,
            geometry.leaves,
            values,
            cmap=cmap,
            norm=norm,
            edges=edges,
        )
        configure_domain(axis, bounds, title)
        colorbar = figure.colorbar(
            artist, ax=axis, label=label, pad=0.018, shrink=0.90
        )
        if title.startswith("AMR level"):
            colorbar.set_ticks(
                np.arange(int(np.min(levels)), int(np.max(levels)) + 1)
            )
    figure.suptitle(
        "NS split-form flux differencing, "
        f"BR1 viscous helium bubble, t={time_us} us"
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_overview(
    output: Path,
    geometry: Geometry,
    bounds: tuple[float, float, float, float],
    time_us: int,
    limits: dict[str, float],
    dpi: int,
) -> None:
    values = geometry.subcell_values
    levels = geometry.leaf_values["level"]
    level_cmap, level_norm = level_style(levels)
    omega_limit = robust_symmetric(values["vorticity"])
    dissipation_limit = robust_upper(values["viscous_dissipation"])
    panels = (
        (geometry.subcells, values["density"], "magma", mcolors.Normalize(limits["rho_min"], limits["rho_max"]), "density", False),
        (geometry.subcells, values["pressure_theta_kpa"], "viridis", mcolors.Normalize(limits["pressure_min_kpa"], limits["pressure_max_kpa"]), "pressure", False),
        (geometry.subcells, values["helium_mass_fraction"], "plasma", mcolors.Normalize(0.0, 1.0), "helium mass fraction", False),
        (geometry.subcells, values["temperature"], "inferno", mcolors.Normalize(limits["temperature_min"], limits["temperature_max"]), "temperature", False),
        (geometry.subcells, normalized_schlieren(values["density_gradient"]), "Greys", mcolors.Normalize(0.0, 1.0), "numerical schlieren", False),
        (geometry.subcells, values["relative_density_gradient"], "Greys", mcolors.Normalize(0.0, robust_upper(values["relative_density_gradient"], 99.5)), "relative density gradient", False),
        (geometry.subcells, values["vorticity"], "coolwarm", mcolors.Normalize(-omega_limit, omega_limit), "vorticity", False),
        (geometry.subcells, values["strain_rate"], "inferno", mcolors.Normalize(0.0, robust_upper(values["strain_rate"])), "strain-rate magnitude", False),
        (geometry.subcells, values["viscous_dissipation"], "inferno", mcolors.Normalize(0.0, dissipation_limit), "viscous dissipation", False),
        (geometry.subcells, values["heat_flux"], "magma", mcolors.Normalize(0.0, robust_upper(values["heat_flux"])), "Fourier heat flux", False),
        (geometry.leaves, geometry.leaf_values["amr_indicator"], "inferno", mcolors.Normalize(0.0, max(0.1, float(np.max(geometry.leaf_values["amr_indicator"])))), "AMR indicator", False),
        (geometry.leaves, levels, level_cmap, level_norm, "AMR level and mesh", True),
    )
    figure, axes = plt.subplots(
        3, 4, figsize=(15.0, 7.0), constrained_layout=True
    )
    for axis, (polygons, field, cmap, norm, title, edges) in zip(
        axes.flat, panels
    ):
        artist = add_collection(
            axis, polygons, field, cmap=cmap, norm=norm, edges=edges
        )
        configure_domain(axis, bounds, title)
        colorbar = figure.colorbar(artist, ax=axis, shrink=0.80)
        if title.startswith("AMR level"):
            colorbar.set_ticks(
                np.arange(int(np.min(levels)), int(np.max(levels)) + 1)
            )
    figure.suptitle(
        f"Pressure-equilibrium Navier-Stokes FD overview, t={time_us} us"
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_montage(paths: list[Path], output: Path, title: str, dpi: int) -> None:
    columns = 2
    rows = math.ceil(len(paths) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(13.5, 3.0 * rows))
    flat = np.atleast_1d(axes).ravel()
    for axis, path in zip(flat, paths):
        axis.imshow(plt.imread(path))
        axis.axis("off")
    for axis in flat[len(paths) :]:
        axis.axis("off")
    figure.suptitle(title, fontsize=15)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def snapshot_summary(
    snapshot: Snapshot,
    data: pd.DataFrame,
    geometry: Geometry,
) -> dict[str, object]:
    values = geometry.subcell_values
    mismatch = data.p_mismatch_pa.to_numpy(dtype=float)
    pressure = data.p_theta_pa.to_numpy(dtype=float)
    relative_error = np.abs(mismatch) / np.maximum(np.abs(pressure), 1.0)
    helium_nodes = data.Y_he.to_numpy(dtype=float)
    interface_nodes = (helium_nodes > 1.0e-4) & (helium_nodes < 1.0 - 1.0e-4)
    levels = geometry.leaf_values["level"].astype(int)
    unique_levels, level_counts = np.unique(levels, return_counts=True)
    hg_alpha = geometry.leaf_values["hg_alpha"]
    hg_active = hg_alpha > 0.0
    helium = values["helium_mass_fraction"]
    mixed = (helium > 0.01) & (helium < 0.99)
    helium_support = helium > 0.01
    worst = int(np.argmax(np.abs(mismatch)))
    interface_mismatch = np.abs(mismatch[interface_nodes])
    theta = data.theta.to_numpy(dtype=float)
    ranges = {
        "density_kg_m3": [float(data.rho_kg_m3.min()), float(data.rho_kg_m3.max())],
        "pressure_theta_pa": [float(data.p_theta_pa.min()), float(data.p_theta_pa.max())],
        "pressure_eos_pa": [float(data.p_eos_pa.min()), float(data.p_eos_pa.max())],
        "temperature_K": [float(data.T_K.min()), float(data.T_K.max())],
        "speed_m_s": [float(np.hypot(data.u_m_s, data.v_m_s).min()), float(np.hypot(data.u_m_s, data.v_m_s).max())],
        "helium_mass_fraction": [float(data.Y_he.min()), float(data.Y_he.max())],
        "theta": [float(data.theta.min()), float(data.theta.max())],
        "gamma_mix": [float(data.gamma_mix.min()), float(data.gamma_mix.max())],
        "conductivity_W_m_K": [float(np.min(values["conductivity"])), float(np.max(values["conductivity"]))],
    }
    return {
        **snapshot.metadata,
        "solution_nodes": int(len(data)),
        "ranges": ranges,
        "pressure_equilibrium": {
            "max_abs_mismatch_pa": float(np.max(np.abs(mismatch))),
            "rms_mismatch_pa": float(np.sqrt(np.mean(mismatch**2))),
            "max_abs_relative_mismatch_percent": float(100.0 * np.max(relative_error)),
            "interface_node_count": int(np.count_nonzero(interface_nodes)),
            "interface_max_abs_mismatch_pa": (
                float(np.max(interface_mismatch))
                if interface_mismatch.size
                else None
            ),
            "worst_location_m": {
                "x": float(data.iloc[worst].x_m),
                "y": float(data.iloc[worst].y_m),
                "Y_he": float(data.iloc[worst].Y_he),
                "mismatch_pa": float(data.iloc[worst].p_mismatch_pa),
            },
        },
        "theta_bounds": {
            "minimum": float(np.min(theta)),
            "maximum": float(np.max(theta)),
            "undershoot_below_1p5": max(0.0, 1.5 - float(np.min(theta))),
            "overshoot_above_2p5": max(0.0, float(np.max(theta)) - 2.5),
        },
        "navier_stokes_diagnostics": {
            "peak_abs_vorticity_per_s": float(np.max(np.abs(values["vorticity"]))),
            "peak_abs_dilatation_per_s": float(np.max(np.abs(values["dilatation"]))),
            "peak_strain_rate_per_s": float(np.max(values["strain_rate"])),
            "peak_viscous_dissipation_W_m3": float(np.max(values["viscous_dissipation"])),
            "integrated_viscous_dissipation_W_m": float(np.sum(values["viscous_dissipation"] * geometry.subcell_area)),
            "peak_temperature_gradient_K_m": float(np.max(values["temperature_gradient"])),
            "peak_heat_flux_W_m2": float(np.max(values["heat_flux"])),
            "enstrophy_m2_s2": float(0.5 * np.sum(values["vorticity"] ** 2 * geometry.subcell_area)),
            "mixing_area_m2_Y_0p01_to_0p99": float(np.sum(geometry.subcell_area[mixed])),
            "helium_support_x_min_m": (
                float(np.min(geometry.subcell_centres[helium_support, 0]))
                if np.any(helium_support)
                else None
            ),
            "helium_support_x_max_m": (
                float(np.max(geometry.subcell_centres[helium_support, 0]))
                if np.any(helium_support)
                else None
            ),
        },
        "amr_hg": {
            "level_counts_by_leaf": {
                str(level): int(count)
                for level, count in zip(unique_levels, level_counts)
            },
            "finest_level_leaf_fraction": float(level_counts[-1] / len(levels)),
            "hg_active_leaf_count": int(np.count_nonzero(hg_active)),
            "hg_active_leaf_fraction": float(np.mean(hg_active)),
            "hg_mean_active_alpha": (
                float(np.mean(hg_alpha[hg_active])) if np.any(hg_active) else 0.0
            ),
        },
        "physical_checks": {
            "positive_density": bool((data.rho_kg_m3 > 0.0).all()),
            "positive_pressure_theta": bool((data.p_theta_pa > 0.0).all()),
            "positive_pressure_eos": bool((data.p_eos_pa > 0.0).all()),
            "positive_temperature": bool((data.T_K > 0.0).all()),
            "nonnegative_partial_densities": bool(
                ((data.rho_air_kg_m3 >= 0.0) & (data.rho_he_kg_m3 >= 0.0)).all()
            ),
            "helium_mass_fraction_in_unit_interval": bool(
                ((data.Y_he >= -1.0e-12) & (data.Y_he <= 1.0 + 1.0e-12)).all()
            ),
        },
    }


def plot_pressure_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    pressure = [item["pressure_equilibrium"] for item in summaries]
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), constrained_layout=True)
    axes[0].semilogy(time, [item["max_abs_mismatch_pa"] for item in pressure], "o-", label="max")
    axes[0].semilogy(time, [item["rms_mismatch_pa"] for item in pressure], "s--", label="RMS")
    axes[0].set_ylabel(r"$|p_{EOS}-p_\theta|$ (Pa)")
    axes[0].set_title("Pressure-closure error")
    axes[0].legend()
    axes[1].semilogy(time, [item["max_abs_relative_mismatch_percent"] for item in pressure], "o-")
    axes[1].set_ylabel("maximum relative error (%)")
    axes[1].set_title("Relative pressure error")
    axes[2].plot(time, [item["minimum"] for item in (entry["theta_bounds"] for entry in summaries)], "o-", label="minimum")
    axes[2].plot(time, [item["maximum"] for item in (entry["theta_bounds"] for entry in summaries)], "s-", label="maximum")
    axes[2].axhline(1.5, color="0.4", linestyle="--", label="pure He")
    axes[2].axhline(2.5, color="0.4", linestyle=":", label="pure air")
    axes[2].set_ylabel(r"$\theta=1/(\gamma-1)$")
    axes[2].set_title("Theta bounds")
    axes[2].legend(ncol=2)
    for axis in axes:
        axis.set_xlabel("time (us)")
        axis.grid(True, which="both", color="0.87", linewidth=0.7)
    figure.suptitle("Pressure-equilibrium and transported-theta diagnostics")
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_ns_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    ns = [item["navier_stokes_diagnostics"] for item in summaries]
    figure, axes = plt.subplots(2, 3, figsize=(14.0, 8.0), constrained_layout=True)
    series = (
        ("peak_abs_vorticity_per_s", r"max $|\omega_z|$ (1/s)", "Peak vorticity"),
        ("peak_strain_rate_per_s", "maximum strain rate (1/s)", "Strain-rate magnitude"),
        ("peak_heat_flux_W_m2", r"max $|q|$ (W/m$^2$)", "Fourier heat flux"),
        ("integrated_viscous_dissipation_W_m", "integrated dissipation (W/m)", "Viscous dissipation"),
        ("enstrophy_m2_s2", r"enstrophy (m$^2$/s$^2$)", "Enstrophy"),
        ("mixing_area_m2_Y_0p01_to_0p99", r"mixing area (m$^2$)", "Mixed-fluid area"),
    )
    for axis, (key, label, title) in zip(axes.flat, series):
        axis.plot(time, [item[key] for item in ns], "o-", linewidth=1.7)
        axis.set_xlabel("time (us)")
        axis.set_ylabel(label)
        axis.set_title(title)
        axis.grid(True, color="0.87", linewidth=0.7)
    figure.suptitle("Navier-Stokes viscous and flow-structure diagnostics")
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_mesh_history(
    snapshots: list[Snapshot], output: Path, dpi: int
) -> None:
    time = np.asarray([item.time_us for item in snapshots], dtype=float)
    leaves = [int(item.metadata["global_leaves"]) for item in snapshots]
    mortars = [int(item.metadata["global_mortars"]) for item in snapshots]
    revisions = [int(item.metadata["mesh_revision"]) for item in snapshots]
    fallbacks = [int(item.metadata["hllc_fallback_count"]) for item in snapshots]
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), constrained_layout=True)
    axes[0].plot(time, leaves, "o-", label="leaf cells")
    axes[0].plot(time, mortars, "s--", label="mortars")
    axes[0].set_ylabel("mesh entities")
    axes[0].set_title("AMR mesh size")
    axes[0].legend()
    axes[1].plot(time, revisions, "o-")
    axes[1].set_ylabel("mesh revision")
    axes[1].set_title("Accumulated AMR revisions")
    axes[2].step(time, fallbacks, where="mid")
    axes[2].set_ylabel("cumulative HLLC fallbacks")
    axes[2].set_title("HLLC fallback history")
    for axis in axes:
        axis.set_xlabel("time (us)")
        axis.grid(True, color="0.87", linewidth=0.7)
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_tag = infer_batch_tag(input_dir, args.output_tag)
    snapshots = discover_snapshots(input_dir, requested_times(args.times_us))
    configure_style()
    limits = scan_limits(snapshots)
    reference = snapshots[0].metadata
    dynamic_viscosity = float(reference["dynamic_viscosity_pa_s"])
    prandtl_number = float(reference["prandtl_number"])

    generated: dict[str, list[Path]] = {
        "density": [],
        "pressure_theta": [],
        "helium_mass_fraction": [],
        "temperature": [],
        "velocity_magnitude": [],
        "pressure_closure_error": [],
        "theta": [],
        "numerical_schlieren": [],
        "relative_density_gradient": [],
        "vorticity": [],
        "strain_rate": [],
        "viscous_dissipation": [],
        "heat_flux": [],
        "amr_diagnostics": [],
        "overview": [],
    }
    summaries: list[dict[str, object]] = []

    for snapshot in snapshots:
        data = load_snapshot(snapshot)
        geometry = build_geometry(
            data,
            int(snapshot.metadata["degree"]),
            dynamic_viscosity,
            prandtl_number,
        )
        values = geometry.subcell_values
        bounds = (
            float(data.x_m.min()),
            float(data.x_m.max()),
            float(data.y_m.min()),
            float(data.y_m.max()),
        )
        time_label = f"t={snapshot.time_us} us"
        time_tag = f"t{snapshot.time_us:06d}us"
        paths = {
            key: output_dir / output_name(batch_tag, f"{time_tag}_{key}")
            for key in generated
        }
        common_title = "NS split-form flux differencing"

        plot_field(paths["density"], geometry.subcells, values["density"], bounds, f"{common_title} density, {time_label}", r"$\rho$ (kg/m$^3$)", "magma", args.dpi, vmin=limits["rho_min"], vmax=limits["rho_max"])
        plot_field(paths["pressure_theta"], geometry.subcells, values["pressure_theta_kpa"], bounds, f"Transported-theta pressure, {time_label}", r"$p_\theta$ (kPa)", "viridis", args.dpi, vmin=limits["pressure_min_kpa"], vmax=limits["pressure_max_kpa"])
        plot_field(paths["helium_mass_fraction"], geometry.subcells, values["helium_mass_fraction"], bounds, f"Helium mass fraction, {time_label}", r"$Y_{He}$", "plasma", args.dpi, vmin=0.0, vmax=1.0)
        plot_field(paths["temperature"], geometry.subcells, values["temperature"], bounds, f"Temperature with Fourier conduction, {time_label}", "T (K)", "inferno", args.dpi, vmin=limits["temperature_min"], vmax=limits["temperature_max"])
        plot_field(paths["velocity_magnitude"], geometry.subcells, values["speed"], bounds, f"Velocity magnitude, {time_label}", "speed (m/s)", "turbo", args.dpi, vmin=0.0, vmax=limits["speed_max"])

        mismatch_limit = max(float(data.p_mismatch_pa.abs().max()) / 1000.0, 1.0e-12)
        mismatch_norm = mcolors.SymLogNorm(linthresh=max(mismatch_limit * 1.0e-3, 1.0e-14), vmin=-mismatch_limit, vmax=mismatch_limit, base=10)
        plot_field(paths["pressure_closure_error"], geometry.subcells, values["pressure_mismatch_kpa"], bounds, f"Pressure closure p_EOS-p_theta, {time_label}", r"$p_{EOS}-p_\theta$ (kPa, symlog)", "coolwarm", args.dpi, norm=mismatch_norm)
        plot_field(paths["theta"], geometry.subcells, values["theta"], bounds, f"Transported mixture parameter theta, {time_label}", r"$\theta=1/(\gamma-1)$", "cividis", args.dpi, vmin=limits["theta_min"], vmax=limits["theta_max"])
        plot_field(paths["numerical_schlieren"], geometry.subcells, normalized_schlieren(values["density_gradient"]), bounds, f"Density-gradient numerical schlieren, {time_label}", r"normalized $|\nabla\rho|$", "Greys", args.dpi, vmin=0.0, vmax=1.0)
        plot_field(paths["relative_density_gradient"], geometry.subcells, values["relative_density_gradient"], bounds, f"Relative density gradient, {time_label}", r"$|\nabla\rho|/\rho$ (1/m)", "Greys", args.dpi, vmin=0.0, vmax=robust_upper(values["relative_density_gradient"], 99.5))

        omega_limit = robust_symmetric(values["vorticity"])
        plot_field(paths["vorticity"], geometry.subcells, values["vorticity"], bounds, f"Vorticity, {time_label}", r"$\omega_z$ (1/s)", "coolwarm", args.dpi, vmin=-omega_limit, vmax=omega_limit)
        plot_field(paths["strain_rate"], geometry.subcells, values["strain_rate"], bounds, f"Strain-rate magnitude, {time_label}", "strain rate (1/s)", "inferno", args.dpi, vmin=0.0, vmax=robust_upper(values["strain_rate"]))
        plot_field(paths["viscous_dissipation"], geometry.subcells, values["viscous_dissipation"], bounds, f"Newtonian viscous dissipation, {time_label}", r"$\Phi$ (W/m$^3$)", "inferno", args.dpi, vmin=0.0, vmax=robust_upper(values["viscous_dissipation"]))
        plot_field(paths["heat_flux"], geometry.subcells, values["heat_flux"], bounds, f"Fourier heat-flux magnitude, {time_label}", r"$|q|$ (W/m$^2$)", "magma", args.dpi, vmin=0.0, vmax=robust_upper(values["heat_flux"]))
        plot_amr_diagnostics(paths["amr_diagnostics"], geometry, bounds, snapshot.time_us, args.dpi)
        plot_overview(paths["overview"], geometry, bounds, snapshot.time_us, limits, args.dpi)

        for key, path in paths.items():
            generated[key].append(path)
        summary = snapshot_summary(snapshot, data, geometry)
        summaries.append(summary)
        pressure_error = summary["pressure_equilibrium"]
        ns_diagnostics = summary["navier_stokes_diagnostics"]
        print(
            f"Processed {snapshot.time_us:>3d} us: "
            f"{snapshot.metadata['num_ranks']} ranks, "
            f"{snapshot.metadata['global_leaves']} leaves, "
            f"max |p_EOS-p_theta|={pressure_error['max_abs_mismatch_pa']:.6g} Pa, "
            f"max |q|={ns_diagnostics['peak_heat_flux_W_m2']:.6g} W/m^2, "
            f"HLLC fallback={snapshot.metadata['hllc_fallback_count']}."
        )

    montage_titles = {
        "density": "Navier-Stokes FD density evolution",
        "pressure_theta": "Transported-theta pressure evolution",
        "helium_mass_fraction": "Helium mass-fraction evolution",
        "temperature": "Temperature evolution with Fourier conduction",
        "velocity_magnitude": "Velocity-magnitude evolution",
        "pressure_closure_error": "Pressure-closure error evolution",
        "theta": "Transported-theta evolution",
        "numerical_schlieren": "Density-gradient numerical schlieren evolution",
        "relative_density_gradient": "Relative density-gradient evolution",
        "vorticity": "Vorticity evolution",
        "strain_rate": "Strain-rate evolution",
        "viscous_dissipation": "Newtonian viscous-dissipation evolution",
        "heat_flux": "Fourier heat-flux evolution",
        "amr_diagnostics": "AMR, indicator, and HG evolution",
    }
    montage_outputs: list[Path] = []
    for quantity, title in montage_titles.items():
        output = output_dir / output_name(batch_tag, f"{quantity}_evolution")
        plot_montage(generated[quantity], output, title, args.dpi)
        montage_outputs.append(output)

    pressure_history = output_dir / output_name(batch_tag, "pressure_theta_history")
    ns_history = output_dir / output_name(batch_tag, "navier_stokes_diagnostics_history")
    mesh_history = output_dir / output_name(batch_tag, "amr_mesh_history")
    plot_pressure_history(summaries, pressure_history, args.dpi)
    plot_ns_history(summaries, ns_history, args.dpi)
    plot_mesh_history(snapshots, mesh_history, args.dpi)

    all_images = [
        str(path) for paths in generated.values() for path in paths
    ] + [
        str(path)
        for path in montage_outputs
        + [pressure_history, ns_history, mesh_history]
    ]
    summary_document = {
        "case": "pressure-equilibrium Navier-Stokes pure-helium shock-bubble AMR MPI",
        "discretization": "pressure-equilibrium split-form flux differencing with BR1 viscous terms",
        "input_dir": str(input_dir),
        "output_tag": batch_tag,
        "validated_configuration": {
            key: reference[key]
            for key in (
                "equation_model",
                "parabolic_operator",
                "transport_model",
                "dynamic_viscosity_pa_s",
                "prandtl_number",
                "species_diffusion",
                "diffusive_enthalpy_transport",
                "gradient_variables",
                "degree",
                "root_mesh",
                "shock_mach",
                "volume_integral",
                "volume_flux",
                "theta_volume_form",
                "theta_interface_speed",
                "surface_flux",
                "subcell_flux",
                "subcell_reconstruction",
                "hg_variable",
                "hg_alpha_max",
                "hg_alpha_min",
                "num_ranks",
            )
        },
        "derived_diagnostics": {
            "strain_rate": "sqrt(2 S:S)",
            "viscous_stress": "Newtonian stress with Stokes hypothesis",
            "viscous_dissipation": "tau:grad(u)",
            "thermal_conductivity": "mu*cp/Pr with local mixture cp",
            "heat_flux_magnitude": "k*|grad(T)|",
        },
        "global_plot_limits": limits,
        "snapshots": summaries,
        "generated_images": all_images,
    }
    summary_path = output_dir / output_name(batch_tag, "summary", ".json")
    summary_path.write_text(
        json.dumps(summary_document, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(all_images) + 1} files to {output_dir}.")


if __name__ == "__main__":
    main()
