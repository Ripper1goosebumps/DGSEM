#!/usr/bin/env python3
"""Plot rank-sharded Bagabir-Drikakis shock-bubble AMR MPI output."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
import re
from pathlib import Path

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
import pandas as pd


PREFIX = "bagabir_drikakis_shock_bubble_amr_mpi"
MANIFEST_PATTERN = "bagabir_drikakis_t*us_manifest.csv"
REQUIRED_COLUMNS = {
    "time_us",
    "time_since_contact_us",
    "paper_t_star",
    "rank",
    "global_leaf",
    "level",
    "node",
    "x_m",
    "y_m",
    "rho_kg_m3",
    "u_m_s",
    "v_m_s",
    "p_pa",
    "sound_speed_m_s",
    "mach",
    "specific_total_energy_j_kg",
    "amr_indicator",
    "hg_alpha",
}


@dataclass(frozen=True)
class SnapshotSpec:
    manifest: Path
    source_tag: str
    output_tag: str
    time_us: float
    paper_t_star: float
    metadata: dict[str, int | float | str]
    shards: tuple[dict[str, str], ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to <input-dir>/plots."
    )
    parser.add_argument(
        "--output-tag",
        help="Filename tag; defaults to batchNNN inferred from input directory.",
    )
    parser.add_argument(
        "--t-stars",
        help="Optional comma-separated paper dimensionless times.",
    )
    parser.add_argument(
        "--case-label", default="Bagabir-Drikakis shock-bubble AMR MPI"
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def infer_batch_tag(input_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested.strip().strip("_")
    match = re.search(r"batch[_-]?(\d+)", input_dir.name, re.IGNORECASE)
    if match:
        return f"batch{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9]+", "_", input_dir.name).strip("_")


def output_name(batch_tag: str, quantity: str, extension: str = ".png") -> str:
    return "_".join(
        part for part in (PREFIX, batch_tag, quantity) if part
    ) + extension


def tstar_tag(value: float) -> str:
    return f"tstar{value:05.1f}".replace(".", "p")


def parse_requested_tstars(value: str | None) -> list[float] | None:
    if value is None:
        return None
    requested = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not requested:
        raise ValueError("--t-stars did not contain any values.")
    return requested


def parse_manifest(path: Path) -> SnapshotSpec:
    rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
    try:
        header_index = next(
            index for index, row in enumerate(rows) if row and row[0] == "rank"
        )
    except StopIteration as exc:
        raise RuntimeError(f"Missing rank table in manifest: {path}") from exc

    raw = {
        row[0]: row[1]
        for row in rows[:header_index]
        if len(row) >= 2 and row[0]
    }
    required = {
        "time_us",
        "time_since_contact_us",
        "paper_t_star",
        "paper_time_scale_us",
        "first_contact_time_us",
        "shock_mach",
        "shock_speed_m_s",
        "pre_shock_density_kg_m3",
        "pre_shock_pressure_pa",
        "post_shock_density_kg_m3",
        "post_shock_velocity_m_s",
        "post_shock_pressure_pa",
        "bubble_density_kg_m3",
        "global_leaves",
        "global_mortars",
        "mesh_revision",
        "degree",
        "root_mesh",
        "initial_level",
        "medium_level",
        "maximum_level",
    }
    missing = required.difference(raw)
    if missing:
        raise RuntimeError(
            f"{path} is missing metadata: {', '.join(sorted(missing))}"
        )

    header = rows[header_index]
    shards = tuple(
        dict(zip(header, row))
        for row in rows[header_index + 1 :]
        if row
    )
    if not shards:
        raise RuntimeError(f"Manifest contains no rank shards: {path}")

    match = re.search(r"(t[0-9.]+us)_manifest\.csv$", path.name)
    if match is None:
        raise RuntimeError(f"Cannot infer snapshot tag from {path.name}.")
    time_us = float(raw["time_us"])
    paper_t_star = float(raw["paper_t_star"])
    metadata: dict[str, int | float | str] = {
        "time_us": time_us,
        "time_since_contact_us": float(raw["time_since_contact_us"]),
        "paper_t_star": paper_t_star,
        "paper_time_scale_us": float(raw["paper_time_scale_us"]),
        "first_contact_time_us": float(raw["first_contact_time_us"]),
        "shock_mach": float(raw["shock_mach"]),
        "shock_speed_m_s": float(raw["shock_speed_m_s"]),
        "pre_shock_density_kg_m3": float(raw["pre_shock_density_kg_m3"]),
        "pre_shock_pressure_pa": float(raw["pre_shock_pressure_pa"]),
        "post_shock_density_kg_m3": float(raw["post_shock_density_kg_m3"]),
        "post_shock_velocity_m_s": float(raw["post_shock_velocity_m_s"]),
        "post_shock_pressure_pa": float(raw["post_shock_pressure_pa"]),
        "bubble_density_kg_m3": float(raw["bubble_density_kg_m3"]),
        "left_boundary": raw.get("left_boundary", "unknown"),
        "right_boundary": raw.get("right_boundary", "unknown"),
        "bottom_boundary": raw.get("bottom_boundary", "unknown"),
        "top_boundary": raw.get("top_boundary", "unknown"),
        "global_leaves": int(raw["global_leaves"]),
        "global_mortars": int(raw["global_mortars"]),
        "mesh_revision": int(raw["mesh_revision"]),
        "degree": int(raw["degree"]),
        "root_mesh": raw["root_mesh"],
        "initial_level": int(raw["initial_level"]),
        "medium_level": int(raw["medium_level"]),
        "maximum_level": int(raw["maximum_level"]),
        "num_ranks": len(shards),
    }
    return SnapshotSpec(
        manifest=path,
        source_tag=match.group(1),
        output_tag=tstar_tag(paper_t_star),
        time_us=time_us,
        paper_t_star=paper_t_star,
        metadata=metadata,
        shards=shards,
    )


def discover_snapshots(
    input_dir: Path, requested: list[float] | None
) -> list[SnapshotSpec]:
    snapshots = sorted(
        (parse_manifest(path) for path in input_dir.glob(MANIFEST_PATTERN)),
        key=lambda item: item.paper_t_star,
    )
    if not snapshots:
        raise FileNotFoundError(
            f"No manifests matching {MANIFEST_PATTERN} in {input_dir}"
        )
    if requested is not None:
        selected: list[SnapshotSpec] = []
        missing: list[float] = []
        for value in requested:
            match = next(
                (
                    item
                    for item in snapshots
                    if math.isclose(item.paper_t_star, value, abs_tol=1.0e-10)
                ),
                None,
            )
            if match is None:
                missing.append(value)
            elif match not in selected:
                selected.append(match)
        if missing:
            raise ValueError(
                "Requested t* snapshots are missing: "
                + ", ".join(f"{value:g}" for value in missing)
            )
        snapshots = sorted(selected, key=lambda item: item.paper_t_star)
    if len({item.paper_t_star for item in snapshots}) != len(snapshots):
        raise RuntimeError("Duplicate paper t* values were discovered.")
    return snapshots


def load_snapshot(spec: SnapshotSpec) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    loaded_leaves = 0
    for shard in sorted(spec.shards, key=lambda item: int(item["rank"])):
        path = spec.manifest.parent / shard["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing rank shard: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path} is missing columns: {', '.join(sorted(missing))}"
            )
        expected_rank = int(shard["rank"])
        ranks = frame["rank"].unique()
        if len(ranks) != 1 or int(ranks[0]) != expected_rank:
            raise RuntimeError(f"Rank column does not match {path.name}.")
        actual_leaves = int(frame["global_leaf"].nunique())
        expected_leaves = int(shard["owned_leaves"])
        if actual_leaves != expected_leaves:
            raise RuntimeError(
                f"{path.name} has {actual_leaves} leaves; expected {expected_leaves}."
            )
        loaded_leaves += actual_leaves
        if not frame.empty:
            frames.append(frame)

    expected_global = int(spec.metadata["global_leaves"])
    if loaded_leaves != expected_global:
        raise RuntimeError(
            f"Loaded {loaded_leaves} leaves at t*={spec.paper_t_star:g}; "
            f"manifest declares {expected_global}."
        )
    data = pd.concat(frames, ignore_index=True)
    duplicate = data.duplicated(["global_leaf", "node"], keep=False)
    if duplicate.any():
        raise RuntimeError(
            f"Duplicate global_leaf/node rows at t*={spec.paper_t_star:g}."
        )
    degree = int(spec.metadata["degree"])
    expected_rows = expected_global * (degree + 1) ** 2
    if len(data) != expected_rows:
        raise RuntimeError(
            f"Loaded {len(data)} rows at t*={spec.paper_t_star:g}; "
            f"expected {expected_rows}."
        )
    return data


def build_plot_data(
    data: pd.DataFrame,
    degree: int,
) -> tuple[
    list[np.ndarray],
    dict[str, np.ndarray],
    list[np.ndarray],
    dict[str, np.ndarray],
]:
    nodes_1d = degree + 1
    nodes_per_leaf = nodes_1d * nodes_1d
    subcell_polygons: list[np.ndarray] = []
    subcell_values: dict[str, list[float]] = {
        "density": [],
        "pressure_kpa": [],
        "mach": [],
        "speed": [],
        "vorticity": [],
        "density_gradient": [],
    }
    leaf_polygons: list[np.ndarray] = []
    leaf_values: dict[str, list[float]] = {
        "level": [],
        "amr_indicator": [],
        "hg_alpha": [],
        "density_variation": [],
        "pressure_variation": [],
    }

    for leaf_id, leaf in data.groupby("global_leaf", sort=True):
        leaf = leaf.sort_values("node")
        if len(leaf) != nodes_per_leaf:
            raise RuntimeError(
                f"Leaf {leaf_id} has {len(leaf)} nodes; expected {nodes_per_leaf}."
            )
        if not np.array_equal(
            leaf["node"].to_numpy(dtype=int), np.arange(nodes_per_leaf)
        ):
            raise RuntimeError(f"Leaf {leaf_id} has incomplete node numbering.")

        def field(name: str) -> np.ndarray:
            return leaf[name].to_numpy(dtype=float).reshape(nodes_1d, nodes_1d)

        x = field("x_m")
        y = field("y_m")
        density = field("rho_kg_m3")
        pressure = field("p_pa")
        mach = field("mach")
        velocity_x = field("u_m_s")
        velocity_y = field("v_m_s")
        speed = np.hypot(velocity_x, velocity_y)
        edge_order = 2 if degree >= 2 else 1
        drho_dx = np.gradient(density, x[0, :], axis=1, edge_order=edge_order)
        drho_dy = np.gradient(density, y[:, 0], axis=0, edge_order=edge_order)
        dv_dx = np.gradient(velocity_y, x[0, :], axis=1, edge_order=edge_order)
        du_dy = np.gradient(velocity_x, y[:, 0], axis=0, edge_order=edge_order)
        fields = {
            "density": density,
            "pressure_kpa": pressure / 1000.0,
            "mach": mach,
            "speed": speed,
            "vorticity": dv_dx - du_dy,
            "density_gradient": np.hypot(drho_dx, drho_dy),
        }

        for j in range(degree):
            for i in range(degree):
                subcell_polygons.append(
                    np.array(
                        [
                            [x[j, i], y[j, i]],
                            [x[j, i + 1], y[j, i + 1]],
                            [x[j + 1, i + 1], y[j + 1, i + 1]],
                            [x[j + 1, i], y[j + 1, i]],
                        ]
                    )
                )
                for name, values in fields.items():
                    subcell_values[name].append(
                        0.25
                        * (
                            values[j, i]
                            + values[j, i + 1]
                            + values[j + 1, i + 1]
                            + values[j + 1, i]
                        )
                    )

        polygon = np.array(
            [
                [x[0, 0], y[0, 0]],
                [x[0, -1], y[0, -1]],
                [x[-1, -1], y[-1, -1]],
                [x[-1, 0], y[-1, 0]],
            ]
        )
        leaf_polygons.append(polygon)
        leaf_values["level"].append(float(leaf.iloc[0]["level"]))
        leaf_values["amr_indicator"].append(
            float(leaf.iloc[0]["amr_indicator"])
        )
        leaf_values["hg_alpha"].append(float(leaf.iloc[0]["hg_alpha"]))
        leaf_values["density_variation"].append(
            float(np.max(density) - np.min(density))
        )
        leaf_values["pressure_variation"].append(
            float(np.max(pressure) - np.min(pressure))
        )

    return (
        subcell_polygons,
        {key: np.asarray(values) for key, values in subcell_values.items()},
        leaf_polygons,
        {key: np.asarray(values) for key, values in leaf_values.items()},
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
        }
    )


def configure_axis(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
) -> None:
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)


def field_collection(
    polygons: list[np.ndarray],
    values: np.ndarray,
    *,
    cmap: str | mcolors.Colormap,
    vmin: float,
    vmax: float,
    edgecolors: str | tuple[float, float, float, float] = "none",
    linewidths: float = 0.0,
    norm: mcolors.Normalize | None = None,
) -> PolyCollection:
    collection = PolyCollection(
        polygons,
        array=values,
        cmap=cmap,
        norm=norm,
        edgecolors=edgecolors,
        linewidths=linewidths,
        rasterized=True,
    )
    if norm is None:
        collection.set_clim(vmin, vmax)
    return collection


def robust_upper(values: np.ndarray, percentile: float = 99.5) -> float:
    finite = values[np.isfinite(values)]
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def symmetric_limit(values: np.ndarray, percentile: float = 99.5) -> float:
    finite = np.abs(values[np.isfinite(values)])
    return max(float(np.percentile(finite, percentile)), 1.0e-14)


def plot_field(
    *,
    polygons: list[np.ndarray],
    values: np.ndarray,
    output: Path,
    bounds: tuple[float, float, float, float],
    title: str,
    label: str,
    cmap: str | mcolors.Colormap,
    vmin: float,
    vmax: float,
    dpi: int,
    edgecolors: str | tuple[float, float, float, float] = "none",
    linewidths: float = 0.0,
    norm: mcolors.Normalize | None = None,
    ticks: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 4.0), constrained_layout=True)
    artist = field_collection(
        polygons,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors=edgecolors,
        linewidths=linewidths,
        norm=norm,
    )
    ax.add_collection(artist)
    configure_axis(ax, bounds, title)
    colorbar = fig.colorbar(artist, ax=ax, label=label, pad=0.02, shrink=0.90)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overview(
    *,
    subcell_polygons: list[np.ndarray],
    subcell_values: dict[str, np.ndarray],
    leaf_polygons: list[np.ndarray],
    leaf_values: dict[str, np.ndarray],
    output: Path,
    bounds: tuple[float, float, float, float],
    spec: SnapshotSpec,
    dpi: int,
) -> None:
    level = leaf_values["level"]
    minimum_level = int(np.min(level))
    maximum_level = int(np.max(level))
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    level_norm = mcolors.BoundaryNorm(
        np.arange(minimum_level - 0.5, maximum_level + 1.5), level_cmap.N
    )
    gradient_scale = robust_upper(subcell_values["density_gradient"])
    schlieren = np.clip(
        subcell_values["density_gradient"] / gradient_scale, 0.0, 1.0
    )
    vorticity_limit = symmetric_limit(subcell_values["vorticity"])
    specs = (
        (subcell_polygons, subcell_values["density"], "magma", float(np.min(subcell_values["density"])), float(np.max(subcell_values["density"])), None, "density", r"$\rho$ (kg/m$^3$)"),
        (subcell_polygons, subcell_values["pressure_kpa"], "viridis", float(np.min(subcell_values["pressure_kpa"])), float(np.max(subcell_values["pressure_kpa"])), None, "pressure", "p (kPa)"),
        (subcell_polygons, subcell_values["mach"], "turbo", 0.0, robust_upper(subcell_values["mach"], 99.7), None, "Mach number", "M"),
        (subcell_polygons, schlieren, "Greys", 0.0, 1.0, None, "numerical schlieren", r"normalized $|\nabla\rho|$"),
        (subcell_polygons, subcell_values["speed"], "turbo", 0.0, robust_upper(subcell_values["speed"], 99.7), None, "velocity magnitude", "speed (m/s)"),
        (subcell_polygons, subcell_values["vorticity"], "coolwarm", -vorticity_limit, vorticity_limit, None, "vorticity", r"$\omega_z$ (1/s)"),
        (leaf_polygons, leaf_values["amr_indicator"], "inferno", 0.0, max(0.1, float(np.max(leaf_values["amr_indicator"]))), None, "AMR indicator", "indicator"),
        (leaf_polygons, leaf_values["hg_alpha"], "plasma", 0.0, max(0.5, float(np.max(leaf_values["hg_alpha"]))), None, "HG blending factor", r"$\alpha$"),
        (leaf_polygons, level, level_cmap, minimum_level, maximum_level, level_norm, "AMR level", "level"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13.8, 7.0), constrained_layout=True)
    for ax, item in zip(axes.flat, specs):
        polygons, values, cmap, vmin, vmax, norm, title, label = item
        is_level = title == "AMR level"
        artist = field_collection(
            polygons,
            values,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors=(0.08, 0.08, 0.08, 0.45) if is_level else "none",
            linewidths=0.10 if is_level else 0.0,
            norm=norm,
        )
        ax.add_collection(artist)
        configure_axis(ax, bounds, title)
        colorbar = fig.colorbar(artist, ax=ax, label=label, shrink=0.86)
        if is_level:
            colorbar.set_ticks(np.arange(minimum_level, maximum_level + 1))
    fig.suptitle(
        rf"Bagabir-Drikakis shock-bubble at $t^*={spec.paper_t_star:g}$ "
        f"({spec.time_us:.3f} us)"
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_montage(paths: list[Path], output: Path, title: str, dpi: int) -> None:
    columns = 3 if len(paths) > 6 else 2
    rows = math.ceil(len(paths) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(15.0, 2.75 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for ax, path in zip(axes_array, paths):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    for ax in axes_array[len(paths) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_mesh_history(
    snapshots: list[SnapshotSpec], output: Path, dpi: int
) -> None:
    times = np.asarray([item.paper_t_star for item in snapshots], dtype=float)
    leaves = np.asarray(
        [int(item.metadata["global_leaves"]) for item in snapshots], dtype=int
    )
    mortars = np.asarray(
        [int(item.metadata["global_mortars"]) for item in snapshots], dtype=int
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(times, leaves, "o-", color="#1f77b4", label="AMR leaves")
    ax.set_xlabel(r"paper time $t^*$")
    ax.set_ylabel("global leaf elements", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(True, color="0.88", linewidth=0.7)
    twin = ax.twinx()
    twin.plot(times, mortars, "s--", color="#c43c39", label="mortars")
    twin.set_ylabel("global nonconforming mortars", color="#c43c39")
    twin.tick_params(axis="y", labelcolor="#c43c39")
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper left")
    ax.set_title("Bagabir-Drikakis AMR mesh size history")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def snapshot_summary(
    spec: SnapshotSpec,
    data: pd.DataFrame,
    leaf_values: dict[str, np.ndarray],
) -> dict[str, object]:
    levels = leaf_values["level"].astype(int)
    unique, counts = np.unique(levels, return_counts=True)
    density_scale = max(
        float(data["rho_kg_m3"].max() - data["rho_kg_m3"].min()), 1.0e-14
    )
    pressure_scale = max(
        float(data["p_pa"].max() - data["p_pa"].min()), 1.0e-14
    )
    feature = np.maximum(
        leaf_values["density_variation"] / density_scale,
        leaf_values["pressure_variation"] / pressure_scale,
    )
    threshold = float(np.percentile(feature, 90.0))
    high_feature = feature >= threshold
    maximum_level = int(np.max(levels))
    near_maximum = levels >= maximum_level - 1
    speed = np.hypot(data["u_m_s"], data["v_m_s"])
    ranges = {
        "density_kg_m3": [float(data["rho_kg_m3"].min()), float(data["rho_kg_m3"].max())],
        "pressure_pa": [float(data["p_pa"].min()), float(data["p_pa"].max())],
        "velocity_magnitude_m_s": [float(speed.min()), float(speed.max())],
        "mach": [float(data["mach"].min()), float(data["mach"].max())],
        "sound_speed_m_s": [float(data["sound_speed_m_s"].min()), float(data["sound_speed_m_s"].max())],
        "specific_total_energy_j_kg": [float(data["specific_total_energy_j_kg"].min()), float(data["specific_total_energy_j_kg"].max())],
        "amr_indicator": [float(data["amr_indicator"].min()), float(data["amr_indicator"].max())],
        "hg_alpha": [float(data["hg_alpha"].min()), float(data["hg_alpha"].max())],
    }
    finite_columns = [
        "rho_kg_m3",
        "u_m_s",
        "v_m_s",
        "p_pa",
        "sound_speed_m_s",
        "mach",
        "specific_total_energy_j_kg",
    ]
    return {
        "source_tag": spec.source_tag,
        **spec.metadata,
        "num_solution_nodes": int(len(data)),
        "ranges": ranges,
        "physical_checks": {
            "all_finite": bool(np.isfinite(data[finite_columns].to_numpy()).all()),
            "positive_density": bool((data["rho_kg_m3"] > 0.0).all()),
            "positive_pressure": bool((data["p_pa"] > 0.0).all()),
            "positive_sound_speed": bool((data["sound_speed_m_s"] > 0.0).all()),
            "nonnegative_mach": bool((data["mach"] >= 0.0).all()),
        },
        "amr_check": {
            "level_counts_by_leaf": {
                str(int(level)): int(count)
                for level, count in zip(unique, counts)
            },
            "feature_indicator_p90": threshold,
            "high_feature_leaf_count": int(np.count_nonzero(high_feature)),
            "high_feature_near_max_level_overlap_fraction": float(
                np.mean(near_maximum[high_feature])
            ),
            "high_feature_nonzero_hg_alpha_overlap_fraction": float(
                np.mean(leaf_values["hg_alpha"][high_feature] > 0.0)
            ),
        },
    }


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
    snapshots = discover_snapshots(
        input_dir, parse_requested_tstars(args.t_stars)
    )
    configure_style()

    generated_by_field: dict[str, list[Path]] = {
        "density": [],
        "pressure": [],
        "mach": [],
        "numerical_schlieren": [],
        "vorticity": [],
        "amr_level_leaf_mesh": [],
        "overview": [],
    }
    summaries: list[dict[str, object]] = []

    for spec in snapshots:
        data = load_snapshot(spec)
        subcell_polygons, subcell_values, leaf_polygons, leaf_values = build_plot_data(
            data, int(spec.metadata["degree"])
        )
        bounds = (
            float(data["x_m"].min()),
            float(data["x_m"].max()),
            float(data["y_m"].min()),
            float(data["y_m"].max()),
        )
        title_suffix = (
            rf"$t^*={spec.paper_t_star:g}$, {spec.time_us:.3f} us"
        )
        paths = {
            key: output_dir
            / output_name(batch_tag, f"{spec.output_tag}_{key}")
            for key in generated_by_field
        }

        plot_field(
            polygons=subcell_polygons,
            values=subcell_values["density"],
            output=paths["density"],
            bounds=bounds,
            title=f"Bagabir-Drikakis density, {title_suffix}",
            label=r"$\rho$ (kg/m$^3$)",
            cmap="magma",
            vmin=float(np.min(subcell_values["density"])),
            vmax=float(np.max(subcell_values["density"])),
            dpi=args.dpi,
        )
        plot_field(
            polygons=subcell_polygons,
            values=subcell_values["pressure_kpa"],
            output=paths["pressure"],
            bounds=bounds,
            title=f"Bagabir-Drikakis pressure, {title_suffix}",
            label="p (kPa)",
            cmap="viridis",
            vmin=float(np.min(subcell_values["pressure_kpa"])),
            vmax=float(np.max(subcell_values["pressure_kpa"])),
            dpi=args.dpi,
        )
        plot_field(
            polygons=subcell_polygons,
            values=subcell_values["mach"],
            output=paths["mach"],
            bounds=bounds,
            title=f"Bagabir-Drikakis Mach number, {title_suffix}",
            label="M",
            cmap="turbo",
            vmin=0.0,
            vmax=robust_upper(subcell_values["mach"], 99.7),
            dpi=args.dpi,
        )
        gradient_scale = robust_upper(subcell_values["density_gradient"])
        schlieren = np.clip(
            subcell_values["density_gradient"] / gradient_scale, 0.0, 1.0
        )
        plot_field(
            polygons=subcell_polygons,
            values=schlieren,
            output=paths["numerical_schlieren"],
            bounds=bounds,
            title=f"Density-gradient numerical schlieren, {title_suffix}",
            label=r"normalized $|\nabla\rho|$",
            cmap="Greys",
            vmin=0.0,
            vmax=1.0,
            dpi=args.dpi,
        )
        omega_limit = symmetric_limit(subcell_values["vorticity"])
        plot_field(
            polygons=subcell_polygons,
            values=subcell_values["vorticity"],
            output=paths["vorticity"],
            bounds=bounds,
            title=f"Bagabir-Drikakis vorticity, {title_suffix}",
            label=r"$\omega_z$ (1/s)",
            cmap="coolwarm",
            vmin=-omega_limit,
            vmax=omega_limit,
            dpi=args.dpi,
        )

        level = leaf_values["level"]
        minimum_level = int(np.min(level))
        maximum_level = int(np.max(level))
        level_cmap = plt.get_cmap(
            "viridis", maximum_level - minimum_level + 1
        )
        level_norm = mcolors.BoundaryNorm(
            np.arange(minimum_level - 0.5, maximum_level + 1.5),
            level_cmap.N,
        )
        plot_field(
            polygons=leaf_polygons,
            values=level,
            output=paths["amr_level_leaf_mesh"],
            bounds=bounds,
            title=f"AMR level and leaf mesh, {title_suffix}",
            label="level",
            cmap=level_cmap,
            vmin=minimum_level,
            vmax=maximum_level,
            dpi=args.dpi,
            edgecolors=(0.08, 0.08, 0.08, 0.65),
            linewidths=0.13,
            norm=level_norm,
            ticks=np.arange(minimum_level, maximum_level + 1),
        )
        plot_overview(
            subcell_polygons=subcell_polygons,
            subcell_values=subcell_values,
            leaf_polygons=leaf_polygons,
            leaf_values=leaf_values,
            output=paths["overview"],
            bounds=bounds,
            spec=spec,
            dpi=args.dpi,
        )

        for key, path in paths.items():
            generated_by_field[key].append(path)
        summaries.append(snapshot_summary(spec, data, leaf_values))
        print(
            f"Processed t*={spec.paper_t_star:g} ({spec.time_us:.3f} us): "
            f"{spec.metadata['num_ranks']} ranks, "
            f"{spec.metadata['global_leaves']} leaves, {len(data)} nodes."
        )

    montage_titles = {
        "density": "Bagabir-Drikakis density evolution",
        "pressure": "Bagabir-Drikakis pressure evolution",
        "mach": "Bagabir-Drikakis Mach-number evolution",
        "numerical_schlieren": "Bagabir-Drikakis numerical schlieren evolution",
        "vorticity": "Bagabir-Drikakis vorticity evolution",
        "amr_level_leaf_mesh": "Bagabir-Drikakis AMR evolution",
    }
    montage_paths: list[Path] = []
    for field, title in montage_titles.items():
        output = output_dir / output_name(batch_tag, f"{field}_evolution")
        plot_montage(generated_by_field[field], output, title, args.dpi)
        montage_paths.append(output)

    history_path = output_dir / output_name(batch_tag, "mesh_size_history")
    plot_mesh_history(snapshots, history_path, args.dpi)

    all_generated = [
        str(path)
        for paths in generated_by_field.values()
        for path in paths
    ] + [str(path) for path in montage_paths] + [str(history_path)]
    summary = {
        "case_label": args.case_label,
        "output_tag": batch_tag,
        "input_dir": str(input_dir),
        "paper_t_stars": [item.paper_t_star for item in snapshots],
        "physical_times_us": [item.time_us for item in snapshots],
        "snapshots": summaries,
        "generated": all_generated,
    }
    summary_path = output_dir / output_name(batch_tag, "summary", ".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_generated) + 1} files to {output_dir}.")


if __name__ == "__main__":
    main()
