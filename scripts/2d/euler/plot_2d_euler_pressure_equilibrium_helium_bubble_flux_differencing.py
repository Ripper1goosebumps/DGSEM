#!/usr/bin/env python3
"""Plot pressure-equilibrium helium-bubble flux-differencing AMR/MPI data.

This is a standalone reader and plotting pipeline for the split-form volume
integral output. It validates flux-differencing metadata, reconstructs every
rank-sharded snapshot, and reports flow-structure and volume-form diagnostics.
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
import tempfile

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


FILE_PREFIX = "pressure_equilibrium_helium_bubble_flux_differencing"
MANIFEST_GLOB = "pressure_equilibrium_helium_bubble_t*us_manifest.csv"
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
    metadata: dict[str, object]
    shards: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class FieldGeometry:
    subcells: np.ndarray
    leaves: np.ndarray
    subcell_values: dict[str, np.ndarray]
    leaf_values: dict[str, np.ndarray]
    subcell_area: np.ndarray
    subcell_centres: np.ndarray


@dataclass(frozen=True)
class AmrMeshFrame:
    time_us: int
    leaves: np.ndarray
    levels: np.ndarray
    bounds: tuple[float, float, float, float]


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
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--amr-mesh-only",
        action="store_true",
        help="Only create the all-times AMR-level and leaf-mesh summary.",
    )
    output_mode.add_argument(
        "--relative-density-gradient-only",
        action="store_true",
        help="Only create the all-times relative-density-gradient summary.",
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


def parse_requested_times(value: str | None) -> set[int] | None:
    if value is None:
        return None
    result = {int(item.strip()) for item in value.split(",") if item.strip()}
    if not result:
        raise ValueError("--times-us contains no integer snapshot times.")
    return result


def output_name(batch_tag: str, quantity: str, extension: str = ".png") -> str:
    return f"{FILE_PREFIX}_{batch_tag}_{quantity}{extension}"


def read_key_value_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if rows and rows[0] == ["parameter", "value"]:
        rows = rows[1:]
    return {row[0]: row[1] for row in rows if len(row) >= 2 and row[0]}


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
        "global_leaves",
        "global_mortars",
        "mesh_revision",
        "degree",
        "root_mesh",
        "interface",
        "helium",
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
    missing = required_metadata.difference(raw)
    if missing:
        raise RuntimeError(
            f"{path.name} is missing metadata: {', '.join(sorted(missing))}"
        )
    if raw["volume_integral"] != "flux-differencing":
        raise RuntimeError(
            f"{path.name} is not flux-differencing output: "
            f"volume_integral={raw['volume_integral']}"
        )
    if raw["volume_flux"] != "pressure-equilibrium-split":
        raise RuntimeError(
            f"Unexpected volume flux in {path.name}: {raw['volume_flux']}"
        )
    if raw["theta_volume_form"] != "flux-differencing-split":
        raise RuntimeError(
            f"Unexpected theta volume form in {path.name}: "
            f"{raw['theta_volume_form']}"
        )

    shards = tuple(
        dict(zip(rows[rank_header], row))
        for row in rows[rank_header + 1 :]
        if row
    )
    if not shards:
        raise RuntimeError(f"Manifest contains no rank shards: {path}")

    time_s = float(raw["time_s"])
    time_us = int(round(time_s * 1.0e6))
    metadata: dict[str, object] = {
        "time_s": time_s,
        "time_us": time_us,
        "global_leaves": int(raw["global_leaves"]),
        "global_mortars": int(raw["global_mortars"]),
        "mesh_revision": int(raw["mesh_revision"]),
        "degree": int(raw["degree"]),
        "root_mesh": raw["root_mesh"],
        "interface": raw["interface"],
        "helium": raw["helium"],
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
    reference = snapshots[0].metadata
    invariant_keys = (
        "degree",
        "root_mesh",
        "interface",
        "helium",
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
    for snapshot in snapshots[1:]:
        for key in invariant_keys:
            if snapshot.metadata[key] != reference[key]:
                raise RuntimeError(
                    f"Snapshot configuration changes at {snapshot.time_us} us: {key}"
                )
    return snapshots


def shard_path(snapshot: Snapshot, shard: dict[str, str]) -> Path:
    return snapshot.manifest.parent / shard["file"]


def scan_global_limits(snapshots: list[Snapshot]) -> dict[str, float]:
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
            frame = pd.read_csv(shard_path(snapshot, shard), usecols=SCAN_COLUMNS)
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
    loaded_leaves = 0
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
        loaded_leaves += actual_leaves

    expected_leaves = int(snapshot.metadata["global_leaves"])
    if loaded_leaves != expected_leaves:
        raise RuntimeError(
            f"Loaded {loaded_leaves} leaves at {snapshot.time_us} us; "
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
            f"Loaded {len(data)} rows at {snapshot.time_us} us; expected {expected_rows}."
        )
    expected_nodes = np.tile(np.arange(nodes_per_leaf), expected_leaves)
    if not np.array_equal(data.node.to_numpy(dtype=int), expected_nodes):
        raise RuntimeError(f"Incomplete node numbering at {snapshot.time_us} us.")
    return data


def lgl_differentiation_matrix(degree: int) -> np.ndarray:
    nodes = np.concatenate(
        ([-1.0], Legendre.basis(degree).deriv().roots(), [1.0])
    )
    weights = np.ones_like(nodes)
    for index in range(len(nodes)):
        weights[index] = 1.0 / np.prod(nodes[index] - np.delete(nodes, index))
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


def build_field_geometry(data: pd.DataFrame, degree: int) -> FieldGeometry:
    nodes_1d = degree + 1
    nodes_per_leaf = nodes_1d**2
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
    rho_xi = np.einsum("ij,lkj->lki", derivative, rho)
    x_xi = np.einsum("ij,lkj->lki", derivative, x)
    v_xi = np.einsum("ij,lkj->lki", derivative, v)
    rho_eta = np.einsum("ij,ljk->lik", derivative, rho)
    y_eta = np.einsum("ij,ljk->lik", derivative, y)
    u_eta = np.einsum("ij,ljk->lik", derivative, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_x = np.divide(
            rho_xi, x_xi, out=np.zeros_like(rho), where=np.abs(x_xi) > 0.0
        )
        rho_y = np.divide(
            rho_eta, y_eta, out=np.zeros_like(rho), where=np.abs(y_eta) > 0.0
        )
        v_x = np.divide(v_xi, x_xi, out=np.zeros_like(v), where=np.abs(x_xi) > 0.0)
        u_y = np.divide(u_eta, y_eta, out=np.zeros_like(u), where=np.abs(y_eta) > 0.0)

    relative_mismatch = 100.0 * mismatch / np.maximum(np.abs(p_theta), 1.0)
    subcell_values = {
        "density": subcell_average(rho),
        "relative_density_gradient": subcell_average(
            np.hypot(rho_x, rho_y) / np.maximum(rho, np.finfo(float).tiny)
        ),
        "pressure_theta_kpa": subcell_average(p_theta) / 1000.0,
        "pressure_eos_kpa": subcell_average(p_eos) / 1000.0,
        "pressure_mismatch_kpa": subcell_average(mismatch) / 1000.0,
        "relative_mismatch_percent": subcell_average(relative_mismatch),
        "helium_mass_fraction": subcell_average(helium),
        "theta": subcell_average(theta),
        "temperature": subcell_average(temperature),
        "speed": subcell_average(np.hypot(u, v)),
        "vorticity": subcell_average(v_x - u_y),
        "density_gradient": subcell_average(np.hypot(rho_x, rho_y)),
    }
    first = np.arange(0, len(data), nodes_per_leaf)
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
    centres = np.mean(subcells, axis=1)
    return FieldGeometry(
        subcells, leaves, subcell_values, leaf_values, area, centres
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
        edgecolors=(0.04, 0.04, 0.04, 0.58) if edges else "none",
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


def schlieren(values: np.ndarray) -> np.ndarray:
    return np.clip(values / robust_upper(values, 99.5), 0.0, 1.0)


def level_style(levels: np.ndarray) -> tuple[mcolors.Colormap, mcolors.BoundaryNorm]:
    minimum = int(np.min(levels))
    maximum = int(np.max(levels))
    cmap = plt.get_cmap("viridis", maximum - minimum + 1)
    norm = mcolors.BoundaryNorm(
        np.arange(minimum - 0.5, maximum + 1.5), cmap.N
    )
    return cmap, norm


def plot_amr_hg_panel(
    output: Path,
    geometry: FieldGeometry,
    bounds: tuple[float, float, float, float],
    time_us: int,
    dpi: int,
) -> None:
    levels = geometry.leaf_values["level"]
    level_cmap, level_norm = level_style(levels)
    panels = (
        (levels, level_cmap, level_norm, "AMR level and leaf mesh", "level", True),
        (
            geometry.leaf_values["amr_indicator"],
            "inferno",
            mcolors.Normalize(
                0.0, max(0.1, float(np.max(geometry.leaf_values["amr_indicator"])))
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
            colorbar.set_ticks(
                np.arange(int(np.min(levels)), int(np.max(levels)) + 1)
            )
    fig.suptitle(
        f"Flux-differencing pressure-equilibrium helium bubble, t={time_us} us"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overview(
    output: Path,
    geometry: FieldGeometry,
    bounds: tuple[float, float, float, float],
    time_us: int,
    limits: dict[str, float],
    dpi: int,
) -> None:
    values = geometry.subcell_values
    levels = geometry.leaf_values["level"]
    level_cmap, level_norm = level_style(levels)
    omega_limit = robust_symmetric(values["vorticity"])
    mismatch_limit = max(float(np.max(np.abs(values["pressure_mismatch_kpa"]))), 1.0e-12)
    mismatch_norm = mcolors.SymLogNorm(
        linthresh=max(mismatch_limit * 1.0e-3, 1.0e-14),
        vmin=-mismatch_limit,
        vmax=mismatch_limit,
        base=10,
    )
    panels = (
        (geometry.subcells, values["density"], "magma", mcolors.Normalize(limits["rho_min"], limits["rho_max"]), "density", r"$\rho$ (kg/m$^3$)", False),
        (geometry.subcells, values["pressure_theta_kpa"], "viridis", mcolors.Normalize(limits["pressure_min_kpa"], limits["pressure_max_kpa"]), r"pressure $p_\theta$", "kPa", False),
        (geometry.subcells, values["helium_mass_fraction"], "plasma", mcolors.Normalize(0.0, 1.0), "helium mass fraction", r"$Y_{He}$", False),
        (geometry.subcells, schlieren(values["density_gradient"]), "Greys", mcolors.Normalize(0.0, 1.0), "numerical schlieren", r"normalized $|\nabla\rho|$", False),
        (geometry.subcells, values["pressure_mismatch_kpa"], "coolwarm", mismatch_norm, "pressure closure error", "kPa", False),
        (geometry.subcells, values["vorticity"], "coolwarm", mcolors.Normalize(-omega_limit, omega_limit), "vorticity", "1/s", False),
        (geometry.leaves, geometry.leaf_values["amr_indicator"], "inferno", mcolors.Normalize(0.0, max(0.1, float(np.max(geometry.leaf_values["amr_indicator"])))), "AMR indicator", "indicator", False),
        (geometry.leaves, geometry.leaf_values["hg_alpha"], "plasma", mcolors.Normalize(0.0, max(0.5, float(np.max(geometry.leaf_values["hg_alpha"])))), "HG blending", r"$\alpha$", False),
        (geometry.leaves, levels, level_cmap, level_norm, "AMR level", "level", True),
    )
    fig, axes = plt.subplots(3, 3, figsize=(14.0, 6.5), constrained_layout=True)
    for ax, (polygons, field, cmap, norm, title, label, edges) in zip(axes.flat, panels):
        artist = add_collection(
            ax, polygons, field, cmap=cmap, norm=norm, edges=edges
        )
        configure_domain(ax, bounds, title)
        colorbar = fig.colorbar(artist, ax=ax, label=label, shrink=0.84)
        if title == "AMR level":
            colorbar.set_ticks(
                np.arange(int(np.min(levels)), int(np.max(levels)) + 1)
            )
    fig.suptitle(
        "Pressure-equilibrium split-form flux differencing, "
        f"t={time_us} us"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def calculate_summary(
    snapshot: Snapshot, data: pd.DataFrame, geometry: FieldGeometry
) -> dict[str, object]:
    pressure = data.p_theta_pa.to_numpy(dtype=float)
    mismatch = data.p_mismatch_pa.to_numpy(dtype=float)
    relative = np.abs(mismatch) / np.maximum(np.abs(pressure), 1.0)
    helium_nodes = data.Y_he.to_numpy(dtype=float)
    interface_nodes = (helium_nodes > 1.0e-4) & (helium_nodes < 1.0 - 1.0e-4)
    interface_mismatch = np.abs(mismatch[interface_nodes])
    helium = geometry.subcell_values["helium_mass_fraction"]
    mixed = (helium > 0.01) & (helium < 0.99)
    helium_support = helium > 0.01
    omega = geometry.subcell_values["vorticity"]
    hg_alpha = geometry.leaf_values["hg_alpha"]
    hg_active = hg_alpha > 0.0
    levels = geometry.leaf_values["level"].astype(int)
    unique_levels, level_counts = np.unique(levels, return_counts=True)
    worst = int(np.argmax(np.abs(mismatch)))
    speed = np.hypot(data.u_m_s.to_numpy(), data.v_m_s.to_numpy())
    theta = data.theta.to_numpy(dtype=float)
    return {
        **snapshot.metadata,
        "solution_nodes": int(len(data)),
        "ranges": {
            "density_kg_m3": [float(data.rho_kg_m3.min()), float(data.rho_kg_m3.max())],
            "pressure_theta_pa": [float(data.p_theta_pa.min()), float(data.p_theta_pa.max())],
            "pressure_eos_pa": [float(data.p_eos_pa.min()), float(data.p_eos_pa.max())],
            "temperature_K": [float(data.T_K.min()), float(data.T_K.max())],
            "speed_m_s": [float(speed.min()), float(speed.max())],
            "helium_mass_fraction": [float(helium_nodes.min()), float(helium_nodes.max())],
            "theta": [float(theta.min()), float(theta.max())],
            "gamma_mix": [float(data.gamma_mix.min()), float(data.gamma_mix.max())],
        },
        "pressure_equilibrium": {
            "max_abs_mismatch_pa": float(np.max(np.abs(mismatch))),
            "rms_mismatch_pa": float(np.sqrt(np.mean(mismatch**2))),
            "max_abs_relative_mismatch_percent": float(100.0 * np.max(relative)),
            "interface_node_count": int(np.count_nonzero(interface_nodes)),
            "interface_max_abs_mismatch_pa": (
                float(np.max(interface_mismatch)) if interface_mismatch.size else None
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
        "flow_structure": {
            "peak_abs_vorticity_per_s": float(np.max(np.abs(omega))),
            "absolute_circulation_m2_s": float(
                np.sum(np.abs(omega) * geometry.subcell_area)
            ),
            "enstrophy_m2_s2": float(
                0.5 * np.sum(omega**2 * geometry.subcell_area)
            ),
            "mixing_area_m2_Y_0p01_to_0p99": float(
                np.sum(geometry.subcell_area[mixed])
            ),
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
            "nonnegative_air_partial_density": bool((data.rho_air_kg_m3 >= 0.0).all()),
            "nonnegative_helium_partial_density": bool((data.rho_he_kg_m3 >= 0.0).all()),
            "helium_mass_fraction_in_unit_interval": bool(
                ((data.Y_he >= -1.0e-12) & (data.Y_he <= 1.0 + 1.0e-12)).all()
            ),
        },
    }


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


def plot_amr_mesh_evolution(
    frames: list[AmrMeshFrame],
    output: Path,
    batch_tag: str,
    dpi: int,
) -> None:
    columns = 2
    rows = math.ceil(len(frames) / columns)
    minimum = min(int(np.min(frame.levels)) for frame in frames)
    maximum = max(int(np.max(frame.levels)) for frame in frames)
    cmap = plt.get_cmap("viridis", maximum - minimum + 1)
    norm = mcolors.BoundaryNorm(
        np.arange(minimum - 0.5, maximum + 1.5), cmap.N
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14.2, 2.45 * rows + 0.8),
        constrained_layout=True,
    )
    flat = np.atleast_1d(axes).ravel()
    artists: list[PolyCollection] = []
    for ax, frame in zip(flat, frames):
        artist = add_collection(
            ax,
            frame.leaves,
            frame.levels,
            cmap=cmap,
            norm=norm,
            edges=True,
        )
        configure_domain(ax, frame.bounds, f"t = {frame.time_us} us")
        artists.append(artist)
    for ax in flat[len(frames) :]:
        ax.axis("off")

    colorbar = fig.colorbar(
        artists[0], ax=list(flat[: len(frames)]), label="AMR level", shrink=0.92
    )
    colorbar.set_ticks(np.arange(minimum, maximum + 1))
    fig.suptitle(
        f"Flux-differencing AMR level and leaf mesh - {batch_tag}",
        fontsize=15,
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def collect_amr_mesh_frames(snapshots: list[Snapshot]) -> list[AmrMeshFrame]:
    frames: list[AmrMeshFrame] = []
    for snapshot in snapshots:
        data = load_snapshot(snapshot)
        geometry = build_field_geometry(data, int(snapshot.metadata["degree"]))
        bounds = (
            float(data.x_m.min()),
            float(data.x_m.max()),
            float(data.y_m.min()),
            float(data.y_m.max()),
        )
        frames.append(
            AmrMeshFrame(
                snapshot.time_us,
                geometry.leaves,
                geometry.leaf_values["level"],
                bounds,
            )
        )
        print(
            f"Loaded AMR mesh at {snapshot.time_us:>3d} us: "
            f"{snapshot.metadata['global_leaves']} leaves."
        )
    return frames


def plot_relative_density_gradient_evolution(
    snapshots: list[Snapshot],
    output: Path,
    batch_tag: str,
    dpi: int,
) -> None:
    values_for_limit: list[np.ndarray] = []
    for snapshot in snapshots:
        data = load_snapshot(snapshot)
        geometry = build_field_geometry(data, int(snapshot.metadata["degree"]))
        values_for_limit.append(
            geometry.subcell_values["relative_density_gradient"]
        )
        print(
            f"Scanned relative density gradient at {snapshot.time_us:>3d} us."
        )
    upper = robust_upper(np.concatenate(values_for_limit), 99.5)
    del values_for_limit

    with tempfile.TemporaryDirectory(
        prefix=f"{FILE_PREFIX}_{batch_tag}_", dir="/private/tmp"
    ) as temporary_directory:
        temporary_root = Path(temporary_directory)
        frame_paths: list[Path] = []
        for snapshot in snapshots:
            data = load_snapshot(snapshot)
            geometry = build_field_geometry(
                data, int(snapshot.metadata["degree"])
            )
            bounds = (
                float(data.x_m.min()),
                float(data.x_m.max()),
                float(data.y_m.min()),
                float(data.y_m.max()),
            )
            frame_path = temporary_root / f"t{snapshot.time_us:06d}us.png"
            plot_field(
                frame_path,
                geometry.subcells,
                geometry.subcell_values["relative_density_gradient"],
                bounds,
                f"t = {snapshot.time_us} us",
                r"$\|\nabla\rho\|/\rho$ (1/m)",
                "Greys",
                dpi,
                vmin=0.0,
                vmax=upper,
            )
            frame_paths.append(frame_path)
            print(
                f"Rendered relative density gradient at "
                f"{snapshot.time_us:>3d} us."
            )
        plot_montage(
            frame_paths,
            output,
            f"Relative density-gradient evolution - {batch_tag} "
            f"(common 99.5th-percentile limit: {upper:.4g} 1/m)",
            dpi,
        )


def plot_diagnostic_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    pressure = [item["pressure_equilibrium"] for item in summaries]
    flow = [item["flow_structure"] for item in summaries]
    amr = [item["amr_hg"] for item in summaries]
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 11.0), constrained_layout=True)

    axes[0, 0].semilogy(
        time, [item["max_abs_mismatch_pa"] for item in pressure], "o-", label="max"
    )
    axes[0, 0].semilogy(
        time, [item["rms_mismatch_pa"] for item in pressure], "s--", label="RMS"
    )
    axes[0, 0].set_ylabel(r"$|p_{EOS}-p_\theta|$ (Pa)")
    axes[0, 0].set_title("Pressure-closure error")
    axes[0, 0].legend()

    axes[0, 1].plot(
        time, [item["peak_abs_vorticity_per_s"] for item in flow], "o-"
    )
    axes[0, 1].set_ylabel(r"max $|\omega_z|$ (1/s)")
    axes[0, 1].set_title("Peak vorticity")

    axes[1, 0].plot(
        time, [item["absolute_circulation_m2_s"] for item in flow], "o-", label="absolute circulation"
    )
    circulation_axis = axes[1, 0].twinx()
    circulation_axis.plot(
        time, [item["enstrophy_m2_s2"] for item in flow], "s--", color="#c43c39", label="enstrophy"
    )
    axes[1, 0].set_ylabel(r"$\int |\omega|\,dA$ (m$^2$/s)")
    circulation_axis.set_ylabel(r"$\frac{1}{2}\int\omega^2dA$ (m$^2$/s$^2$)")
    axes[1, 0].set_title("Circulation and enstrophy")
    lines = axes[1, 0].get_lines() + circulation_axis.get_lines()
    axes[1, 0].legend(lines, [line.get_label() for line in lines])

    axes[1, 1].plot(
        time, [item["mixing_area_m2_Y_0p01_to_0p99"] for item in flow], "o-", color="#6a3d9a"
    )
    axes[1, 1].set_ylabel(r"mixed area (m$^2$)")
    axes[1, 1].set_title(r"Mixing area, $0.01<Y_{He}<0.99$")

    axes[2, 0].plot(
        time, [item["hg_active_leaf_fraction"] for item in amr], "o-", label="active fraction"
    )
    hg_axis = axes[2, 0].twinx()
    hg_axis.plot(
        time, [item["hg_mean_active_alpha"] for item in amr], "s--", color="#c43c39", label="mean active alpha"
    )
    axes[2, 0].set_ylabel("HG-active leaf fraction")
    hg_axis.set_ylabel(r"mean active $\alpha$")
    axes[2, 0].set_title("HG activation")
    lines = axes[2, 0].get_lines() + hg_axis.get_lines()
    axes[2, 0].legend(lines, [line.get_label() for line in lines])

    axes[2, 1].plot(
        time, [item["global_leaves"] for item in summaries], "o-", label="leaves"
    )
    mesh_axis = axes[2, 1].twinx()
    mesh_axis.plot(
        time, [item["global_mortars"] for item in summaries], "s--", color="#c43c39", label="mortars"
    )
    axes[2, 1].set_ylabel("global leaves")
    mesh_axis.set_ylabel("mortars")
    axes[2, 1].set_title("AMR mesh size")
    lines = axes[2, 1].get_lines() + mesh_axis.get_lines()
    axes[2, 1].legend(lines, [line.get_label() for line in lines])

    for ax in axes.flat:
        ax.set_xlabel("time (us)")
        ax.grid(True, which="both", color="0.87", linewidth=0.7)
    fig.suptitle("Flux-differencing diagnostics")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_transport_history(
    summaries: list[dict[str, object]], output: Path, dpi: int
) -> None:
    time = np.asarray([item["time_us"] for item in summaries], dtype=float)
    flow = [item["flow_structure"] for item in summaries]
    theta = [item["theta_bounds"] for item in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), constrained_layout=True)

    axes[0].plot(time, [item["helium_support_x_min_m"] for item in flow], "o-", label="front/min x")
    axes[0].plot(time, [item["helium_support_x_max_m"] for item in flow], "s-", label="rear/max x")
    axes[0].set_ylabel("helium support x (m)")
    axes[0].set_title("Bubble streamwise extent")
    axes[0].legend()

    axes[1].plot(time, [item["minimum"] for item in theta], "o-", label="minimum")
    axes[1].plot(time, [item["maximum"] for item in theta], "s-", label="maximum")
    axes[1].axhline(1.5, color="0.4", linestyle="--", label="pure He")
    axes[1].axhline(2.5, color="0.4", linestyle=":", label="pure air")
    axes[1].set_ylabel(r"$\theta=1/(\gamma-1)$")
    axes[1].set_title("Theta bounds")
    axes[1].legend(ncol=2)

    axes[2].step(
        time,
        [item["hllc_fallback_count"] for item in summaries],
        where="mid",
        linewidth=1.8,
    )
    axes[2].set_ylabel("cumulative HLLC fallbacks")
    axes[2].set_title("HLLC fallback history")
    for ax in axes:
        ax.set_xlabel("time (us)")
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
    snapshots = discover_snapshots(input_dir, parse_requested_times(args.times_us))
    run_config = read_key_value_csv(input_dir / "run_config.csv")
    if run_config and run_config.get("volume_integral") != "flux-differencing":
        raise RuntimeError("run_config.csv is not a flux-differencing run.")
    configure_style()
    amr_mesh_output = output_dir / output_name(
        batch_tag, "amr_level_leaf_mesh_all_times"
    )
    if args.amr_mesh_only:
        plot_amr_mesh_evolution(
            collect_amr_mesh_frames(snapshots),
            amr_mesh_output,
            batch_tag,
            args.dpi,
        )
        print(f"Wrote AMR mesh summary to {amr_mesh_output}")
        return
    if args.relative_density_gradient_only:
        relative_gradient_output = output_dir / output_name(
            batch_tag, "relative_density_gradient_all_times"
        )
        plot_relative_density_gradient_evolution(
            snapshots,
            relative_gradient_output,
            batch_tag,
            args.dpi,
        )
        print(
            "Wrote relative-density-gradient summary to "
            f"{relative_gradient_output}"
        )
        return

    global_limits = scan_global_limits(snapshots)

    generated: dict[str, list[Path]] = {
        "density": [],
        "pressure_theta": [],
        "helium_mass_fraction": [],
        "pressure_closure_error": [],
        "theta": [],
        "velocity_magnitude": [],
        "vorticity": [],
        "numerical_schlieren": [],
        "amr_hg_diagnostics": [],
        "flux_differencing_overview": [],
    }
    summaries: list[dict[str, object]] = []
    amr_mesh_frames: list[AmrMeshFrame] = []

    for snapshot in snapshots:
        data = load_snapshot(snapshot)
        geometry = build_field_geometry(data, int(snapshot.metadata["degree"]))
        values = geometry.subcell_values
        bounds = (
            float(data.x_m.min()),
            float(data.x_m.max()),
            float(data.y_m.min()),
            float(data.y_m.max()),
        )
        amr_mesh_frames.append(
            AmrMeshFrame(
                snapshot.time_us,
                geometry.leaves,
                geometry.leaf_values["level"],
                bounds,
            )
        )
        time_label = f"t={snapshot.time_us} us"
        time_tag = f"t{snapshot.time_us:06d}us"
        paths = {
            key: output_dir / output_name(batch_tag, f"{time_tag}_{key}")
            for key in generated
        }

        plot_field(
            paths["density"], geometry.subcells, values["density"], bounds,
            f"Flux-differencing density, {time_label}", r"$\rho$ (kg/m$^3$)",
            "magma", args.dpi, vmin=global_limits["rho_min"], vmax=global_limits["rho_max"]
        )
        plot_field(
            paths["pressure_theta"], geometry.subcells, values["pressure_theta_kpa"], bounds,
            rf"Flux-differencing pressure $p_\theta$, {time_label}", r"$p_\theta$ (kPa)",
            "viridis", args.dpi, vmin=global_limits["pressure_min_kpa"], vmax=global_limits["pressure_max_kpa"]
        )
        plot_field(
            paths["helium_mass_fraction"], geometry.subcells, values["helium_mass_fraction"], bounds,
            f"Flux-differencing helium mass fraction, {time_label}", r"$Y_{He}$",
            "plasma", args.dpi, vmin=0.0, vmax=1.0
        )

        nodal_mismatch_max = float(data.p_mismatch_pa.abs().max())
        mismatch_limit = max(nodal_mismatch_max / 1000.0, 1.0e-12)
        mismatch_norm = mcolors.SymLogNorm(
            linthresh=max(mismatch_limit * 1.0e-3, 1.0e-14),
            vmin=-mismatch_limit,
            vmax=mismatch_limit,
            base=10,
        )
        plot_field(
            paths["pressure_closure_error"], geometry.subcells, values["pressure_mismatch_kpa"], bounds,
            f"Flux-differencing pressure closure, {time_label}; nodal max={nodal_mismatch_max:.3g} Pa",
            r"$p_{EOS}-p_\theta$ (kPa, symlog)", "coolwarm", args.dpi, norm=mismatch_norm
        )
        plot_field(
            paths["theta"], geometry.subcells, values["theta"], bounds,
            f"Split-form transported theta, {time_label}", r"$\theta=1/(\gamma-1)$",
            "cividis", args.dpi, vmin=global_limits["theta_min"], vmax=global_limits["theta_max"]
        )
        plot_field(
            paths["velocity_magnitude"], geometry.subcells, values["speed"], bounds,
            f"Flux-differencing velocity magnitude, {time_label}", "speed (m/s)",
            "turbo", args.dpi, vmin=0.0, vmax=global_limits["speed_max"]
        )
        omega_limit = robust_symmetric(values["vorticity"])
        plot_field(
            paths["vorticity"], geometry.subcells, values["vorticity"], bounds,
            f"Flux-differencing vorticity, {time_label}", r"$\omega_z$ (1/s)",
            "coolwarm", args.dpi, vmin=-omega_limit, vmax=omega_limit
        )
        plot_field(
            paths["numerical_schlieren"], geometry.subcells, schlieren(values["density_gradient"]), bounds,
            f"Flux-differencing numerical schlieren, {time_label}", r"normalized $|\nabla\rho|$",
            "Greys", args.dpi, vmin=0.0, vmax=1.0
        )
        plot_amr_hg_panel(
            paths["amr_hg_diagnostics"], geometry, bounds, snapshot.time_us, args.dpi
        )
        plot_overview(
            paths["flux_differencing_overview"], geometry, bounds,
            snapshot.time_us, global_limits, args.dpi
        )

        for key, path in paths.items():
            generated[key].append(path)
        summary = calculate_summary(snapshot, data, geometry)
        summaries.append(summary)
        print(
            f"Processed {snapshot.time_us:>3d} us: "
            f"{snapshot.metadata['num_ranks']} ranks, "
            f"{snapshot.metadata['global_leaves']} leaves, "
            f"max |p_EOS-p_theta|="
            f"{summary['pressure_equilibrium']['max_abs_mismatch_pa']:.6g} Pa, "
            f"HLLC fallback={snapshot.metadata['hllc_fallback_count']}."
        )

    montage_titles = {
        "density": "Flux-differencing density evolution",
        "pressure_theta": "Flux-differencing pressure evolution",
        "helium_mass_fraction": "Flux-differencing helium mass-fraction evolution",
        "pressure_closure_error": "Flux-differencing pressure-closure evolution",
        "theta": "Flux-differencing transported-theta evolution",
        "vorticity": "Flux-differencing vorticity evolution",
        "numerical_schlieren": "Flux-differencing numerical schlieren evolution",
        "amr_hg_diagnostics": "Flux-differencing AMR and HG evolution",
    }
    montage_outputs: list[Path] = []
    for quantity, title in montage_titles.items():
        output = output_dir / output_name(batch_tag, f"{quantity}_evolution")
        plot_montage(generated[quantity], output, title, args.dpi)
        montage_outputs.append(output)
    plot_amr_mesh_evolution(
        amr_mesh_frames, amr_mesh_output, batch_tag, args.dpi
    )
    montage_outputs.append(amr_mesh_output)

    diagnostics_path = output_dir / output_name(batch_tag, "diagnostic_history")
    transport_path = output_dir / output_name(batch_tag, "transport_and_fallback_history")
    plot_diagnostic_history(summaries, diagnostics_path, args.dpi)
    plot_transport_history(summaries, transport_path, args.dpi)

    all_images = [
        str(path) for paths in generated.values() for path in paths
    ] + [str(path) for path in montage_outputs + [diagnostics_path, transport_path]]
    summary_document = {
        "case": "pressure-equilibrium pure-helium shock-bubble AMR MPI",
        "discretization": "pressure-equilibrium split-form flux differencing",
        "input_dir": str(input_dir),
        "output_tag": batch_tag,
        "run_config": run_config,
        "validated_configuration": {
            key: snapshots[0].metadata[key]
            for key in (
                "degree", "root_mesh", "shock_mach", "volume_integral",
                "volume_flux", "theta_volume_form", "theta_interface_speed",
                "surface_flux", "subcell_flux", "subcell_reconstruction",
                "hg_variable", "hg_alpha_max", "hg_alpha_min", "num_ranks"
            )
        },
        "global_plot_limits": global_limits,
        "snapshots": summaries,
        "generated_images": all_images,
    }
    summary_path = output_dir / output_name(batch_tag, "summary", ".json")
    summary_path.write_text(json.dumps(summary_document, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_images) + 1} files to {output_dir}.")


if __name__ == "__main__":
    main()
