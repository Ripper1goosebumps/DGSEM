#!/usr/bin/env python3
"""Plot pressure-equilibrium Navier--Stokes helium-bubble output.

This script is intentionally specific to the six-variable pressure-equilibrium
model. It reads the rank table from every AMR/MPI manifest, reconstructs each
complete distributed snapshot, and diagnoses the closure between p_theta and
p_eos. Both the constant-mu/Pr stage-one fallback and the default stage-two
Chapman--Enskog/species-diffusion output are accepted.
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


FILE_PREFIX = "pressure_equilibrium_navier_stokes_helium_bubble_amr_mpi"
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
)


@dataclass(frozen=True)
class Snapshot:
    manifest: Path
    time_us: int
    metadata: dict[str, int | float | str]
    shards: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class PlotGeometry:
    subcells: np.ndarray
    leaves: np.ndarray
    subcell_values: dict[str, np.ndarray]
    leaf_values: dict[str, np.ndarray]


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


def parse_times(value: str | None) -> set[int] | None:
    if value is None:
        return None
    result = {int(item.strip()) for item in value.split(",") if item.strip()}
    if not result:
        raise ValueError("--times-us does not contain any integer times.")
    return result


def filename(batch_tag: str, quantity: str, extension: str = ".png") -> str:
    return f"{FILE_PREFIX}_{batch_tag}_{quantity}{extension}"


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
    required_metadata = {
        "time_s",
        "equation_model",
        "parabolic_operator",
        "transport_model",
        "global_leaves",
        "global_mortars",
        "mesh_revision",
        "degree",
        "root_mesh",
        "interface",
        "helium",
        "shock_mach",
    }
    missing = required_metadata.difference(raw)
    if missing:
        raise RuntimeError(
            f"{path.name} is missing metadata: {', '.join(sorted(missing))}"
        )

    header = rows[rank_header]
    shards = tuple(
        dict(zip(header, row)) for row in rows[rank_header + 1 :] if row
    )
    if not shards:
        raise RuntimeError(f"Manifest has no rank shards: {path}")

    time_s = float(raw["time_s"])
    time_us = int(round(time_s * 1.0e6))
    metadata: dict[str, int | float | str] = {
        "time_s": time_s,
        "time_us": time_us,
        "equation_model": raw["equation_model"],
        "parabolic_operator": raw["parabolic_operator"],
        "transport_model": raw["transport_model"],
        "dynamic_viscosity_pa_s": float(
            raw.get("dynamic_viscosity_pa_s", "nan")
        ),
        "prandtl_number": float(raw.get("prandtl_number", "nan")),
        "air_prandtl": float(raw.get("air_prandtl", "nan")),
        "helium_prandtl": float(raw.get("helium_prandtl", "nan")),
        "species_diffusion": raw.get("species_diffusion", "off"),
        "diffusive_enthalpy_transport": raw.get(
            "diffusive_enthalpy_transport", "off"
        ),
        "gradient_variables": raw.get(
            "gradient_variables", "u-v-T-Y_he"
        ),
        "global_leaves": int(raw["global_leaves"]),
        "global_mortars": int(raw["global_mortars"]),
        "mesh_revision": int(raw["mesh_revision"]),
        "degree": int(raw["degree"]),
        "root_mesh": raw["root_mesh"],
        "interface": raw["interface"],
        "helium": raw["helium"],
        "shock_mach": float(raw["shock_mach"]),
        "volume_integral": raw.get("volume_integral", "standard-legacy"),
        "volume_flux": raw.get("volume_flux", "physical-nodal-flux"),
        "theta_volume_form": raw.get(
            "theta_volume_form", "standard-advective"
        ),
        "surface_flux": raw.get(
            "surface_flux", "pressure-equilibrium-hllc"
        ),
        "subcell_flux": raw.get(
            "subcell_flux", "pressure-equilibrium-hllc"
        ),
        "subcell_reconstruction": raw.get(
            "subcell_reconstruction", "first-order"
        ),
        "hllc_fallback_count": int(raw.get("hllc_fallback_count", "0")),
        "num_ranks": len(shards),
    }
    return Snapshot(path, time_us, metadata, shards)


def discover_snapshots(input_dir: Path, requested: set[int] | None) -> list[Snapshot]:
    snapshots = sorted(
        (parse_manifest(path) for path in input_dir.glob(MANIFEST_GLOB)),
        key=lambda item: item.time_us,
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No manifests matching {MANIFEST_GLOB} in {input_dir}"
        )
    if requested is not None:
        snapshots = [item for item in snapshots if item.time_us in requested]
        found = {item.time_us for item in snapshots}
        missing = requested.difference(found)
        if missing:
            raise ValueError(
                "Missing requested snapshots: "
                + ", ".join(str(value) for value in sorted(missing))
                + " us"
            )
    if len({item.time_us for item in snapshots}) != len(snapshots):
        raise RuntimeError("Duplicate snapshot times were found.")
    return snapshots


def shard_path(snapshot: Snapshot, shard: dict[str, str]) -> Path:
    return snapshot.manifest.parent / shard["file"]


def scan_limits(snapshots: list[Snapshot]) -> dict[str, float]:
    limits = {
        "rho_min": math.inf,
        "rho_max": -math.inf,
        "pressure_min_kpa": math.inf,
        "pressure_max_kpa": -math.inf,
        "theta_min": math.inf,
        "theta_max": -math.inf,
        "speed_max": 0.0,
    }
    for snapshot in snapshots:
        for shard in snapshot.shards:
            path = shard_path(snapshot, shard)
            frame = pd.read_csv(path, usecols=SCAN_COLUMNS)
            if frame.empty:
                continue
            limits["rho_min"] = min(limits["rho_min"], float(frame.rho_kg_m3.min()))
            limits["rho_max"] = max(limits["rho_max"], float(frame.rho_kg_m3.max()))
            pressure = frame.p_theta_pa / 1000.0
            limits["pressure_min_kpa"] = min(
                limits["pressure_min_kpa"], float(pressure.min())
            )
            limits["pressure_max_kpa"] = max(
                limits["pressure_max_kpa"], float(pressure.max())
            )
            limits["theta_min"] = min(limits["theta_min"], float(frame.theta.min()))
            limits["theta_max"] = max(limits["theta_max"], float(frame.theta.max()))
            speed = np.hypot(frame.u_m_s.to_numpy(), frame.v_m_s.to_numpy())
            limits["speed_max"] = max(limits["speed_max"], float(np.max(speed)))
    if not all(np.isfinite(value) for value in limits.values()):
        raise RuntimeError("Unable to determine finite global plotting limits.")
    return limits


def load_snapshot(snapshot: Snapshot) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    leaf_count = 0
    for shard in sorted(snapshot.shards, key=lambda item: int(item["rank"])):
        path = shard_path(snapshot, shard)
        if not path.exists():
            raise FileNotFoundError(f"Missing rank shard: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path.name} is missing columns: {', '.join(sorted(missing))}"
            )
        expected_leaves = int(shard["owned_leaves"])
        actual_leaves = int(frame.global_leaf.nunique())
        if actual_leaves != expected_leaves:
            raise RuntimeError(
                f"{path.name} has {actual_leaves} leaves; expected {expected_leaves}."
            )
        if not frame.empty:
            ranks = frame["rank"].unique()
            if len(ranks) != 1 or int(ranks[0]) != int(shard["rank"]):
                raise RuntimeError(f"Rank column does not match {path.name}.")
            frames.append(frame)
        leaf_count += actual_leaves

    expected_leaves = int(snapshot.metadata["global_leaves"])
    if leaf_count != expected_leaves:
        raise RuntimeError(
            f"Loaded {leaf_count} leaves at {snapshot.time_us} us; "
            f"manifest declares {expected_leaves}."
        )
    data = pd.concat(frames, ignore_index=True)
    data.sort_values(["global_leaf", "node"], inplace=True, ignore_index=True)
    if data.duplicated(["global_leaf", "node"]).any():
        raise RuntimeError(f"Duplicate leaf/node rows at {snapshot.time_us} us.")
    nodes_per_leaf = (int(snapshot.metadata["degree"]) + 1) ** 2
    expected_rows = expected_leaves * nodes_per_leaf
    if len(data) != expected_rows:
        raise RuntimeError(
            f"Loaded {len(data)} nodes at {snapshot.time_us} us; "
            f"expected {expected_rows}."
        )
    expected_node_numbers = np.tile(np.arange(nodes_per_leaf), expected_leaves)
    if not np.array_equal(data.node.to_numpy(dtype=int), expected_node_numbers):
        raise RuntimeError(f"Incomplete node numbering at {snapshot.time_us} us.")
    return data


def lgl_differentiation_matrix(degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("Polynomial degree must be at least one.")
    interior = Legendre.basis(degree).deriv().roots()
    nodes = np.concatenate(([-1.0], interior, [1.0]))
    weights = np.ones_like(nodes)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
    matrix = np.empty((len(nodes), len(nodes)))
    for row in range(len(nodes)):
        for column in range(len(nodes)):
            if row != column:
                matrix[row, column] = (
                    weights[column]
                    / weights[row]
                    / (nodes[row] - nodes[column])
                )
        matrix[row, row] = -np.sum(np.delete(matrix[row], row))
    return matrix


def build_geometry(data: pd.DataFrame, degree: int) -> PlotGeometry:
    nodes_1d = degree + 1
    leaves = int(data.global_leaf.nunique())

    def nodal(name: str) -> np.ndarray:
        return data[name].to_numpy(dtype=float).reshape(
            leaves, nodes_1d, nodes_1d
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
    temperature = nodal("T_K")

    lower_left = np.stack((x[:, :-1, :-1], y[:, :-1, :-1]), axis=-1)
    lower_right = np.stack((x[:, :-1, 1:], y[:, :-1, 1:]), axis=-1)
    upper_right = np.stack((x[:, 1:, 1:], y[:, 1:, 1:]), axis=-1)
    upper_left = np.stack((x[:, 1:, :-1], y[:, 1:, :-1]), axis=-1)
    subcells = np.stack(
        (lower_left, lower_right, upper_right, upper_left), axis=-2
    ).reshape(-1, 4, 2)
    leaf_polygons = np.stack(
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
    drho_dxi = np.einsum("ij,lkj->lki", derivative, rho)
    dx_dxi = np.einsum("ij,lkj->lki", derivative, x)
    dv_dxi = np.einsum("ij,lkj->lki", derivative, v)
    drho_deta = np.einsum("ij,ljk->lik", derivative, rho)
    dy_deta = np.einsum("ij,ljk->lik", derivative, y)
    du_deta = np.einsum("ij,ljk->lik", derivative, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        drho_dx = np.divide(
            drho_dxi, dx_dxi, out=np.zeros_like(rho), where=np.abs(dx_dxi) > 0.0
        )
        drho_dy = np.divide(
            drho_deta,
            dy_deta,
            out=np.zeros_like(rho),
            where=np.abs(dy_deta) > 0.0,
        )
        dv_dx = np.divide(
            dv_dxi, dx_dxi, out=np.zeros_like(v), where=np.abs(dx_dxi) > 0.0
        )
        du_dy = np.divide(
            du_deta, dy_deta, out=np.zeros_like(u), where=np.abs(dy_deta) > 0.0
        )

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
        "vorticity": subcell_average(dv_dx - du_dy),
        "density_gradient": subcell_average(np.hypot(drho_dx, drho_dy)),
    }
    first = np.arange(0, len(data), nodes_1d * nodes_1d)
    helium_variation = np.ptp(helium, axis=(1, 2))
    pressure_variation = np.ptp(p_theta, axis=(1, 2))
    leaf_values = {
        "level": data.level.to_numpy(dtype=float)[first],
        "amr_indicator": data.amr_indicator.to_numpy(dtype=float)[first],
        "hg_alpha": data.hg_alpha.to_numpy(dtype=float)[first],
        "helium_variation": helium_variation,
        "pressure_variation": pressure_variation,
    }
    return PlotGeometry(subcells, leaf_polygons, subcell_values, leaf_values)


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
    ax: plt.Axes, bounds: tuple[float, float, float, float], title: str
) -> None:
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)


def add_collection(
    ax: plt.Axes,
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
        edgecolors=(0.05, 0.05, 0.05, 0.58) if edges else "none",
        linewidths=0.11 if edges else 0.0,
        rasterized=True,
    )
    if norm is None and vmin is not None and vmax is not None:
        artist.set_clim(vmin, vmax)
    ax.add_collection(artist)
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
    fig, ax = plt.subplots(figsize=(11.2, 3.55), constrained_layout=True)
    artist = add_collection(
        ax,
        polygons,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        edges=edges,
    )
    configure_domain(ax, bounds, title)
    colorbar = fig.colorbar(artist, ax=ax, label=label, pad=0.018, shrink=0.91)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def robust_positive_limit(values: np.ndarray, percentile: float = 99.7) -> float:
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 1.0
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def robust_symmetric_limit(values: np.ndarray, percentile: float = 99.7) -> float:
    finite = np.abs(values[np.isfinite(values)])
    if not finite.size:
        return 1.0
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def numerical_schlieren(gradient: np.ndarray) -> np.ndarray:
    scale = robust_positive_limit(gradient, 99.5)
    return np.clip(gradient / scale, 0.0, 1.0)


def paper_density_gradient(gradient: np.ndarray) -> np.ndarray:
    """Return the 50-level density-gradient diagnostic used for A/B plots.

    The normalization is snapshot-local so that fine secondary structures are
    not hidden by the incident or transmitted shock.  Values are mapped to the
    fixed interval [1, 1.5], matching the convention used in the comparison
    guide; the discrete color normalization supplies the 50 filled levels.
    """
    scale = robust_positive_limit(gradient, 99.5)
    return 1.0 + 0.5 * np.clip(gradient / scale, 0.0, 1.0)


def plot_amr_diagnostics(
    output: Path,
    geometry: PlotGeometry,
    bounds: tuple[float, float, float, float],
    time_us: int,
    dpi: int,
) -> None:
    levels = geometry.leaf_values["level"]
    minimum = int(np.min(levels))
    maximum = int(np.max(levels))
    level_cmap = plt.get_cmap("viridis", maximum - minimum + 1)
    level_norm = mcolors.BoundaryNorm(
        np.arange(minimum - 0.5, maximum + 1.5), level_cmap.N
    )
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
                vmin=0.0,
                vmax=max(
                    0.1, float(np.max(geometry.leaf_values["amr_indicator"]))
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
                vmin=0.0,
                vmax=max(0.5, float(np.max(geometry.leaf_values["hg_alpha"]))),
            ),
            "HG blending factor",
            r"$\alpha$",
            False,
        ),
    )
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.8), constrained_layout=True)
    for ax, (values, cmap, norm, title, label, edges) in zip(axes, panels):
        artist = add_collection(
            ax,
            geometry.leaves,
            values,
            cmap=cmap,
            norm=norm,
            edges=edges,
        )
        configure_domain(ax, bounds, title)
        colorbar = fig.colorbar(artist, ax=ax, label=label, pad=0.018, shrink=0.90)
        if title.startswith("AMR level"):
            colorbar.set_ticks(np.arange(minimum, maximum + 1))
    fig.suptitle(
        f"Pressure-equilibrium Navier--Stokes helium bubble, t={time_us} us"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_montage(paths: list[Path], output: Path, title: str, dpi: int) -> None:
    columns = 2
    rows = math.ceil(len(paths) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(13.5, 3.0 * rows))
    flat = np.atleast_1d(axes).ravel()
    for ax, path in zip(flat, paths):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    for ax in flat[len(paths) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def snapshot_summary(
    snapshot: Snapshot, data: pd.DataFrame, geometry: PlotGeometry
) -> dict[str, object]:
    mismatch = data.p_mismatch_pa.to_numpy(dtype=float)
    pressure = data.p_theta_pa.to_numpy(dtype=float)
    relative = np.abs(mismatch) / np.maximum(np.abs(pressure), 1.0)
    helium = data.Y_he.to_numpy(dtype=float)
    interface = (helium > 1.0e-4) & (helium < 1.0 - 1.0e-4)
    worst = int(np.argmax(np.abs(mismatch)))
    levels = geometry.leaf_values["level"].astype(int)
    unique_levels, counts = np.unique(levels, return_counts=True)
    pressure_span = max(float(np.ptp(pressure)), 1.0)
    feature = np.maximum(
        geometry.leaf_values["helium_variation"],
        geometry.leaf_values["pressure_variation"] / pressure_span,
    )
    feature_threshold = float(np.percentile(feature, 90.0))
    high_feature = feature >= feature_threshold
    finest = levels == int(np.max(levels))
    hg_alpha = geometry.leaf_values["hg_alpha"]
    hg_active = hg_alpha > 0.0
    polygon_x = geometry.subcells[:, :, 0]
    polygon_y = geometry.subcells[:, :, 1]
    subcell_area = 0.5 * np.abs(
        np.sum(
            polygon_x * np.roll(polygon_y, -1, axis=1)
            - polygon_y * np.roll(polygon_x, -1, axis=1),
            axis=1,
        )
    )
    subcell_helium = geometry.subcell_values["helium_mass_fraction"]
    mixing = (subcell_helium > 0.01) & (subcell_helium < 0.99)
    helium_support = subcell_helium > 0.01
    vorticity = geometry.subcell_values["vorticity"]
    density_gradient = geometry.subcell_values["density_gradient"]
    subcell_centres = np.mean(geometry.subcells, axis=1)
    speed = np.hypot(data.u_m_s.to_numpy(), data.v_m_s.to_numpy())
    theta = data.theta.to_numpy(dtype=float)
    interface_abs = np.abs(mismatch[interface])
    interface_relative = relative[interface]
    return {
        **snapshot.metadata,
        "solution_nodes": int(len(data)),
        "ranges": {
            "density_kg_m3": [float(data.rho_kg_m3.min()), float(data.rho_kg_m3.max())],
            "pressure_theta_pa": [float(data.p_theta_pa.min()), float(data.p_theta_pa.max())],
            "pressure_eos_pa": [float(data.p_eos_pa.min()), float(data.p_eos_pa.max())],
            "temperature_K": [float(data.T_K.min()), float(data.T_K.max())],
            "speed_m_s": [float(speed.min()), float(speed.max())],
            "helium_mass_fraction": [float(helium.min()), float(helium.max())],
            "theta": [float(theta.min()), float(theta.max())],
            "gamma_mix": [float(data.gamma_mix.min()), float(data.gamma_mix.max())],
            "amr_indicator": [float(data.amr_indicator.min()), float(data.amr_indicator.max())],
            "hg_alpha": [float(data.hg_alpha.min()), float(data.hg_alpha.max())],
        },
        "pressure_equilibrium": {
            "max_abs_mismatch_pa": float(np.max(np.abs(mismatch))),
            "rms_mismatch_pa": float(np.sqrt(np.mean(mismatch**2))),
            "max_abs_relative_mismatch_percent": float(100.0 * np.max(relative)),
            "interface_node_count": int(np.count_nonzero(interface)),
            "interface_max_abs_mismatch_pa": (
                float(np.max(interface_abs)) if interface_abs.size else None
            ),
            "interface_rms_mismatch_pa": (
                float(np.sqrt(np.mean(mismatch[interface] ** 2)))
                if interface_abs.size
                else None
            ),
            "interface_max_abs_relative_mismatch_percent": (
                float(100.0 * np.max(interface_relative))
                if interface_relative.size
                else None
            ),
            "worst_location_m": {
                "x": float(data.iloc[worst].x_m),
                "y": float(data.iloc[worst].y_m),
                "Y_he": float(data.iloc[worst].Y_he),
                "p_theta_pa": float(data.iloc[worst].p_theta_pa),
                "p_eos_pa": float(data.iloc[worst].p_eos_pa),
                "mismatch_pa": float(data.iloc[worst].p_mismatch_pa),
            },
        },
        "theta_bounds": {
            "minimum": float(np.min(theta)),
            "maximum": float(np.max(theta)),
            "undershoot_below_helium_value": max(0.0, 1.5 - float(np.min(theta))),
            "overshoot_above_air_value": max(0.0, float(np.max(theta)) - 2.5),
        },
        "physical_checks": {
            "positive_density": bool((data.rho_kg_m3 > 0.0).all()),
            "positive_pressure_theta": bool((data.p_theta_pa > 0.0).all()),
            "positive_pressure_eos": bool((data.p_eos_pa > 0.0).all()),
            "positive_temperature": bool((data.T_K > 0.0).all()),
            "nonnegative_air_partial_density": bool((data.rho_air_kg_m3 >= 0.0).all()),
            "nonnegative_helium_partial_density": bool((data.rho_he_kg_m3 >= 0.0).all()),
            "helium_mass_fraction_in_unit_interval": bool(
                ((data.Y_he >= -1.0e-12) & (data.Y_he <= 1.0 + 1.0e-12)).all()
            ),
        },
        "amr": {
            "level_counts_by_leaf": {
                str(level): int(count)
                for level, count in zip(unique_levels, counts)
            },
            "finest_level_leaf_fraction": float(np.mean(finest)),
            "high_feature_leaf_count": int(np.count_nonzero(high_feature)),
            "high_feature_finest_level_overlap_fraction": float(
                np.mean(finest[high_feature])
            ),
            "hg_active_leaf_fraction": float(
                np.mean(hg_active)
            ),
            "hg_active_leaf_count": int(np.count_nonzero(hg_active)),
            "hg_mean_active_alpha": (
                float(np.mean(hg_alpha[hg_active]))
                if np.any(hg_active)
                else 0.0
            ),
        },
        "flow_structure": {
            "peak_abs_vorticity_per_s": float(np.max(np.abs(vorticity))),
            "absolute_circulation_m2_s": float(
                np.sum(np.abs(vorticity) * subcell_area)
            ),
            "enstrophy_m2_s2": float(
                0.5 * np.sum(vorticity**2 * subcell_area)
            ),
            "peak_density_gradient_kg_m4": float(
                np.max(density_gradient)
            ),
            "mixing_area_m2_Y_0p01_to_0p99": float(
                np.sum(subcell_area[mixing])
            ),
            "helium_support_x_min_m": (
                float(np.min(subcell_centres[helium_support, 0]))
                if np.any(helium_support)
                else None
            ),
            "helium_support_x_max_m": (
                float(np.max(subcell_centres[helium_support, 0]))
                if np.any(helium_support)
                else None
            ),
        },
    }


def plot_pressure_error_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    equilibrium = [item["pressure_equilibrium"] for item in summaries]
    max_error = np.asarray(
        [item["max_abs_mismatch_pa"] for item in equilibrium], dtype=float
    )
    rms_error = np.asarray(
        [item["rms_mismatch_pa"] for item in equilibrium], dtype=float
    )
    interface_error = np.asarray(
        [
            item["interface_max_abs_mismatch_pa"]
            if item["interface_max_abs_mismatch_pa"] is not None
            else np.nan
            for item in equilibrium
        ],
        dtype=float,
    )
    relative = np.asarray(
        [item["max_abs_relative_mismatch_percent"] for item in equilibrium],
        dtype=float,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    axes[0].semilogy(time, max_error, "o-", label="global max")
    axes[0].semilogy(time, rms_error, "s--", label="global RMS")
    axes[0].semilogy(time, interface_error, "^-.", label="interface max")
    axes[0].set_xlabel("time (us)")
    axes[0].set_ylabel(r"$|p_{EOS}-p_{\theta}|$ (Pa)")
    axes[0].set_title("Pressure-closure error")
    axes[0].legend()
    axes[1].semilogy(time, relative, "o-", color="#c43c39")
    axes[1].set_xlabel("time (us)")
    axes[1].set_ylabel("maximum relative mismatch (%)")
    axes[1].set_title("Relative pressure-closure error")
    for ax in axes:
        ax.grid(True, which="both", color="0.87", linewidth=0.7)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_theta_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    bounds = [item["theta_bounds"] for item in summaries]
    minimum = np.asarray([item["minimum"] for item in bounds], dtype=float)
    maximum = np.asarray([item["maximum"] for item in bounds], dtype=float)
    undershoot = np.asarray(
        [item["undershoot_below_helium_value"] for item in bounds], dtype=float
    )
    overshoot = np.asarray(
        [item["overshoot_above_air_value"] for item in bounds], dtype=float
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    axes[0].plot(time, minimum, "o-", label="minimum")
    axes[0].plot(time, maximum, "s-", label="maximum")
    axes[0].axhline(1.5, color="0.35", linestyle="--", label="pure He")
    axes[0].axhline(2.5, color="0.35", linestyle=":", label="pure air")
    axes[0].set_xlabel("time (us)")
    axes[0].set_ylabel(r"$\theta=1/(\gamma-1)$")
    axes[0].set_title("Theta bounds")
    axes[0].legend(ncol=2)
    positive = np.maximum(np.maximum(undershoot, overshoot), 1.0e-16)
    axes[1].semilogy(time, np.maximum(undershoot, 1.0e-16), "o-", label="undershoot")
    axes[1].semilogy(time, np.maximum(overshoot, 1.0e-16), "s-", label="overshoot")
    axes[1].set_ylim(max(1.0e-17, float(np.min(positive)) * 0.5), float(np.max(positive)) * 2.0)
    axes[1].set_xlabel("time (us)")
    axes[1].set_ylabel("departure from [1.5, 2.5]")
    axes[1].set_title("Theta bound departure")
    axes[1].legend()
    for ax in axes:
        ax.grid(True, which="both", color="0.87", linewidth=0.7)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_mesh_history(
    snapshots: list[Snapshot], output: Path, dpi: int
) -> None:
    time = np.asarray([item.time_us for item in snapshots], dtype=float)
    leaves = np.asarray(
        [item.metadata["global_leaves"] for item in snapshots], dtype=float
    )
    mortars = np.asarray(
        [item.metadata["global_mortars"] for item in snapshots], dtype=float
    )
    revisions = np.asarray(
        [item.metadata["mesh_revision"] for item in snapshots], dtype=float
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    axes[0].plot(time, leaves, "o-", color="#1f77b4", label="leaf elements")
    twin = axes[0].twinx()
    twin.plot(time, mortars, "s--", color="#c43c39", label="mortars")
    axes[0].set_xlabel("time (us)")
    axes[0].set_ylabel("global leaf elements", color="#1f77b4")
    twin.set_ylabel("nonconforming mortars", color="#c43c39")
    axes[0].set_title("AMR mesh size")
    lines = axes[0].get_lines() + twin.get_lines()
    axes[0].legend(lines, [line.get_label() for line in lines], loc="upper left")
    axes[1].plot(time, revisions, "o-", color="#6a3d9a")
    axes[1].set_xlabel("time (us)")
    axes[1].set_ylabel("mesh revision")
    axes[1].set_title("Accumulated AMR revisions")
    for ax in axes:
        ax.grid(True, color="0.87", linewidth=0.7)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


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
    snapshots = discover_snapshots(input_dir, parse_times(args.times_us))
    configure_style()
    limits = scan_limits(snapshots)

    generated: dict[str, list[Path]] = {
        "density": [],
        "pressure_theta": [],
        "helium_mass_fraction": [],
        "pressure_closure_error": [],
        "theta": [],
        "numerical_schlieren": [],
        "paper_density_gradient": [],
        "vorticity": [],
        "amr_diagnostics": [],
    }
    summaries: list[dict[str, object]] = []

    for snapshot in snapshots:
        data = load_snapshot(snapshot)
        geometry = build_geometry(data, int(snapshot.metadata["degree"]))
        values = geometry.subcell_values
        bounds = (
            float(data.x_m.min()),
            float(data.x_m.max()),
            float(data.y_m.min()),
            float(data.y_m.max()),
        )
        time_label = f"t={snapshot.time_us} us"
        tag = f"t{snapshot.time_us:06d}us"
        paths = {
            key: output_dir / filename(batch_tag, f"{tag}_{key}")
            for key in generated
        }

        plot_field(
            paths["density"],
            geometry.subcells,
            values["density"],
            bounds,
            f"Pressure-equilibrium NS helium-bubble density, {time_label}",
            r"$\rho$ (kg/m$^3$)",
            "magma",
            args.dpi,
            vmin=limits["rho_min"],
            vmax=limits["rho_max"],
        )
        plot_field(
            paths["pressure_theta"],
            geometry.subcells,
            values["pressure_theta_kpa"],
            bounds,
            f"Pressure from transported theta, {time_label}",
            r"$p_{\theta}$ (kPa)",
            "viridis",
            args.dpi,
            vmin=limits["pressure_min_kpa"],
            vmax=limits["pressure_max_kpa"],
        )
        plot_field(
            paths["helium_mass_fraction"],
            geometry.subcells,
            values["helium_mass_fraction"],
            bounds,
            f"Helium mass fraction, {time_label}",
            r"$Y_{He}$",
            "plasma",
            args.dpi,
            vmin=0.0,
            vmax=1.0,
        )

        mismatch = values["pressure_mismatch_kpa"]
        nodal_mismatch_max_pa = float(data.p_mismatch_pa.abs().max())
        mismatch_limit = max(nodal_mismatch_max_pa / 1000.0, 1.0e-12)
        mismatch_norm = mcolors.SymLogNorm(
            linthresh=max(mismatch_limit * 1.0e-3, 1.0e-14),
            linscale=1.0,
            vmin=-mismatch_limit,
            vmax=mismatch_limit,
            base=10,
        )
        plot_field(
            paths["pressure_closure_error"],
            geometry.subcells,
            mismatch,
            bounds,
            (
                f"Pressure closure p_EOS - p_theta, {time_label}; "
                f"nodal max |error|={nodal_mismatch_max_pa:.3g} Pa"
            ),
            r"$p_{EOS}-p_{\theta}$ (kPa, symlog)",
            "coolwarm",
            args.dpi,
            norm=mismatch_norm,
        )
        plot_field(
            paths["theta"],
            geometry.subcells,
            values["theta"],
            bounds,
            f"Transported mixture parameter theta, {time_label}",
            r"$\theta=1/(\gamma-1)$",
            "cividis",
            args.dpi,
            vmin=limits["theta_min"],
            vmax=limits["theta_max"],
        )
        plot_field(
            paths["numerical_schlieren"],
            geometry.subcells,
            numerical_schlieren(values["density_gradient"]),
            bounds,
            f"Density-gradient numerical schlieren, {time_label}",
            r"normalized $|\nabla\rho|$",
            "Greys",
            args.dpi,
            vmin=0.0,
            vmax=1.0,
        )
        gradient_levels = np.linspace(1.0, 1.5, 51)
        gradient_cmap = plt.get_cmap("Greys", 50)
        plot_field(
            paths["paper_density_gradient"],
            geometry.subcells,
            paper_density_gradient(values["density_gradient"]),
            bounds,
            f"50-level normalized density gradient, {time_label}",
            r"$1+0.5|\nabla\rho|/|\nabla\rho|_{99.5\%}$",
            gradient_cmap,
            args.dpi,
            norm=mcolors.BoundaryNorm(gradient_levels, gradient_cmap.N),
            ticks=np.linspace(1.0, 1.5, 6),
        )
        vorticity_limit = robust_symmetric_limit(values["vorticity"])
        plot_field(
            paths["vorticity"],
            geometry.subcells,
            values["vorticity"],
            bounds,
            f"Vorticity, {time_label}",
            r"$\omega_z$ (1/s)",
            "coolwarm",
            args.dpi,
            vmin=-vorticity_limit,
            vmax=vorticity_limit,
        )
        plot_amr_diagnostics(
            paths["amr_diagnostics"],
            geometry,
            bounds,
            snapshot.time_us,
            args.dpi,
        )

        for key, path in paths.items():
            generated[key].append(path)
        summary = snapshot_summary(snapshot, data, geometry)
        summaries.append(summary)
        pressure_error = summary["pressure_equilibrium"]
        print(
            f"Processed {snapshot.time_us:>3d} us: "
            f"{snapshot.metadata['num_ranks']} ranks, "
            f"{snapshot.metadata['global_leaves']} leaves, "
            f"max |p_EOS-p_theta|="
            f"{pressure_error['max_abs_mismatch_pa']:.6g} Pa."
        )

    montage_titles = {
        "density": "Pressure-equilibrium NS helium-bubble density evolution",
        "pressure_theta": "Pressure-equilibrium NS helium-bubble pressure evolution",
        "helium_mass_fraction": "Helium mass-fraction evolution",
        "pressure_closure_error": "Pressure-closure error evolution",
        "theta": "Transported theta evolution",
        "numerical_schlieren": "Numerical schlieren evolution",
        "paper_density_gradient": "50-level normalized density-gradient evolution",
        "amr_diagnostics": "AMR, indicator, and HG evolution",
    }
    montage_outputs: list[Path] = []
    for quantity, title in montage_titles.items():
        output = output_dir / filename(batch_tag, f"{quantity}_evolution")
        plot_montage(generated[quantity], output, title, args.dpi)
        montage_outputs.append(output)

    pressure_history = output_dir / filename(
        batch_tag, "pressure_equilibrium_error_history"
    )
    theta_history = output_dir / filename(batch_tag, "theta_bounds_history")
    mesh_history = output_dir / filename(batch_tag, "mesh_size_history")
    plot_pressure_error_history(summaries, pressure_history, args.dpi)
    plot_theta_history(summaries, theta_history, args.dpi)
    plot_mesh_history(snapshots, mesh_history, args.dpi)

    all_images = [
        str(path) for paths in generated.values() for path in paths
    ] + [
        str(path)
        for path in montage_outputs
        + [pressure_history, theta_history, mesh_history]
    ]
    summary_document = {
        "case": (
            "pressure-equilibrium Navier-Stokes pure-helium "
            "shock-bubble AMR MPI"
        ),
        "transport_model": snapshots[0].metadata["transport_model"],
        "species_diffusion": snapshots[0].metadata["species_diffusion"],
        "model_pressure_definition": "p_theta = internal_energy / theta",
        "closure_error_definition": "p_mismatch = p_eos - p_theta",
        "input_dir": str(input_dir),
        "output_tag": batch_tag,
        "snapshot_times_us": [item.time_us for item in snapshots],
        "global_plot_limits": limits,
        "snapshots": summaries,
        "generated_images": all_images,
    }
    summary_path = output_dir / filename(batch_tag, "summary", ".json")
    summary_path.write_text(json.dumps(summary_document, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_images) + 1} files to {output_dir}.")


if __name__ == "__main__":
    main()
