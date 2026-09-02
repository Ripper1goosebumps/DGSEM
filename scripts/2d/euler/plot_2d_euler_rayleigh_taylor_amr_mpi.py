#!/usr/bin/env python3
"""Plot rank-sharded 2D Euler Rayleigh-Taylor AMR MPI output."""

from __future__ import annotations

import argparse
import json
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


PREFIX = "rayleigh_taylor_amr_mpi"
MANIFEST = "rayleigh_taylor_amr_solution_manifest.csv"
REQUIRED_COLUMNS = {
    "rank",
    "global_leaf_index",
    "level",
    "node",
    "x",
    "y",
    "density",
    "velocity_x",
    "velocity_y",
    "pressure",
    "alpha",
}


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
    parser.add_argument("--case-label", default="2D Rayleigh-Taylor AMR MPI")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def infer_output_tag(input_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested.strip().strip("_")
    match = re.search(r"batch[_-]?(\d+)", input_dir.name, re.IGNORECASE)
    if match:
        return f"batch{int(match.group(1)):03d}"
    return re.sub(r"[^A-Za-z0-9]+", "_", input_dir.name).strip("_")


def output_name(tag: str, quantity: str, extension: str = ".png") -> str:
    return "_".join(part for part in (PREFIX, tag, quantity) if part) + extension


def load_rank_shards(
    input_dir: Path,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    manifest_path = input_dir / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    first = manifest.iloc[0]
    expected_ranks = int(first["num_ranks"])
    expected_leaves = int(first["num_global_leaves"])
    if len(manifest) != expected_ranks:
        raise RuntimeError(
            f"Manifest lists {len(manifest)} ranks; expected {expected_ranks}."
        )

    frames: list[pd.DataFrame] = []
    owned_leaf_total = 0
    for _, entry in manifest.sort_values("rank").iterrows():
        path = input_dir / str(entry["file"])
        if not path.exists():
            raise FileNotFoundError(f"Missing rank shard: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path} is missing columns: {', '.join(sorted(missing))}"
            )
        actual_leaves = int(frame["global_leaf_index"].nunique())
        expected_owned = int(entry["owned_leaves"])
        if actual_leaves != expected_owned:
            raise RuntimeError(
                f"{path.name} contains {actual_leaves} leaves; "
                f"manifest declares {expected_owned}."
            )
        owned_leaf_total += actual_leaves
        if not frame.empty:
            frames.append(frame)

    if owned_leaf_total != expected_leaves:
        raise RuntimeError(
            f"Loaded {owned_leaf_total} leaves; manifest declares {expected_leaves}."
        )
    if not frames:
        raise RuntimeError("All Rayleigh-Taylor rank shards are empty.")
    data = pd.concat(frames, ignore_index=True)
    duplicate = data.duplicated(["global_leaf_index", "node"], keep=False)
    if duplicate.any():
        raise RuntimeError("Duplicate global_leaf_index/node rows detected.")

    metadata: dict[str, int | float] = {
        "format_version": int(first["format_version"]),
        "time": float(first["time"]),
        "mesh_revision": int(first["mesh_revision"]),
        "num_ranks": expected_ranks,
        "num_global_leaves": expected_leaves,
        "degree": int(first["degree"]),
        "root_nx": int(first["root_nx"]),
        "root_ny": int(first["root_ny"]),
        "max_level": int(first["max_level"]),
        "gamma": float(first["gamma"]),
        "gravity": float(first["gravity"]),
        "perturbation": float(first["perturbation"]),
        "smoothed_interface": int(first["smoothed_interface"]),
        "density_smoothing_slope": float(first["density_smoothing_slope"]),
        "subcell_fv_order": (
            int(first["subcell_fv_order"])
            if "subcell_fv_order" in manifest.columns
            else 1
        ),
    }
    return data, metadata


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
        "pressure": [],
        "speed": [],
        "velocity_y": [],
        "vorticity": [],
    }
    leaf_polygons: list[np.ndarray] = []
    leaf_values: dict[str, list[float]] = {
        "alpha": [],
        "level": [],
        "density_variation": [],
        "center_x": [],
        "center_y": [],
    }

    for leaf_id, leaf in data.groupby("global_leaf_index", sort=True):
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

        x = field("x")
        y = field("y")
        density = field("density")
        velocity_x = field("velocity_x")
        velocity_y = field("velocity_y")
        pressure = field("pressure")
        speed = np.hypot(velocity_x, velocity_y)
        dv_dx = np.gradient(
            velocity_y, x[0, :], axis=1, edge_order=2
        )
        du_dy = np.gradient(
            velocity_x, y[:, 0], axis=0, edge_order=2
        )
        vorticity = dv_dx - du_dy
        fields = {
            "density": density,
            "pressure": pressure,
            "speed": speed,
            "velocity_y": velocity_y,
            "vorticity": vorticity,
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
        leaf_values["alpha"].append(float(leaf.iloc[0]["alpha"]))
        leaf_values["level"].append(float(leaf.iloc[0]["level"]))
        leaf_values["density_variation"].append(
            float(np.max(density) - np.min(density))
        )
        leaf_values["center_x"].append(float(np.mean(polygon[:, 0])))
        leaf_values["center_y"].append(float(np.mean(polygon[:, 1])))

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


def configure_axis(ax: plt.Axes, bounds: tuple[float, float, float, float], title: str) -> None:
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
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


def symmetric_limit(values: np.ndarray, percentile: float = 99.5) -> float:
    limit = float(np.percentile(np.abs(values[np.isfinite(values)]), percentile))
    return max(limit, 1.0e-14)


def upper_limit(values: np.ndarray, percentile: float = 99.7) -> float:
    limit = float(np.percentile(values[np.isfinite(values)], percentile))
    return max(limit, 1.0e-14)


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
    fig, ax = plt.subplots(figsize=(5.0, 8.4), constrained_layout=True)
    collection = field_collection(
        polygons,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors=edgecolors,
        linewidths=linewidths,
        norm=norm,
    )
    ax.add_collection(collection)
    configure_axis(ax, bounds, title)
    colorbar = fig.colorbar(collection, ax=ax, label=label, pad=0.025, shrink=0.92)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_density_leaf_mesh(
    *,
    subcell_polygons: list[np.ndarray],
    density: np.ndarray,
    leaf_polygons: list[np.ndarray],
    output: Path,
    bounds: tuple[float, float, float, float],
    time: float,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 8.4), constrained_layout=True)
    colored = field_collection(
        subcell_polygons,
        density,
        cmap="magma",
        vmin=float(np.min(density)),
        vmax=float(np.max(density)),
    )
    ax.add_collection(colored)
    ax.add_collection(
        PolyCollection(
            leaf_polygons,
            facecolors="none",
            edgecolors=(0.05, 0.05, 0.05, 0.68),
            linewidths=0.18,
        )
    )
    configure_axis(ax, bounds, f"Density and AMR leaf mesh at t={time:g}")
    fig.colorbar(colored, ax=ax, label="density", pad=0.025, shrink=0.92)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_refinement_check(
    *,
    leaf_polygons: list[np.ndarray],
    level: np.ndarray,
    density_variation: np.ndarray,
    output: Path,
    bounds: tuple[float, float, float, float],
    time: float,
    dpi: int,
) -> None:
    minimum_level = int(np.min(level))
    maximum_level = int(np.max(level))
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)
    variation_scale = max(
        float(np.percentile(density_variation, 99.5)), 1.0e-14
    )
    normalized = np.clip(density_variation / variation_scale, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 8.0), constrained_layout=True)
    mesh = field_collection(
        leaf_polygons,
        level,
        cmap=level_cmap,
        vmin=minimum_level,
        vmax=maximum_level,
        edgecolors=(0.08, 0.08, 0.08, 0.58),
        linewidths=0.12,
        norm=level_norm,
    )
    axes[0].add_collection(mesh)
    configure_axis(axes[0], bounds, f"AMR level at t={time:g}")
    mesh_bar = fig.colorbar(mesh, ax=axes[0], label="level", shrink=0.9)
    mesh_bar.set_ticks(np.arange(minimum_level, maximum_level + 1))

    variation = field_collection(
        leaf_polygons,
        normalized,
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
        edgecolors=(0.08, 0.08, 0.08, 0.20),
        linewidths=0.06,
    )
    axes[1].add_collection(variation)
    configure_axis(axes[1], bounds, r"Normalized leaf density variation $\Delta\rho$")
    fig.colorbar(
        variation,
        ax=axes[1],
        label=r"normalized $\Delta\rho$",
        shrink=0.9,
    )
    fig.suptitle("Rayleigh-Taylor AMR refinement check")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overview(
    *,
    subcell_polygons: list[np.ndarray],
    density: np.ndarray,
    vorticity: np.ndarray,
    leaf_polygons: list[np.ndarray],
    alpha: np.ndarray,
    level: np.ndarray,
    output: Path,
    bounds: tuple[float, float, float, float],
    time: float,
    dpi: int,
) -> None:
    minimum_level = int(np.min(level))
    maximum_level = int(np.max(level))
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)
    omega_limit = symmetric_limit(vorticity)

    fig, axes = plt.subplots(1, 4, figsize=(11.4, 7.6), constrained_layout=True)
    specs = (
        (subcell_polygons, density, "magma", float(np.min(density)), float(np.max(density)), None, "density", "density"),
        (subcell_polygons, vorticity, "coolwarm", -omega_limit, omega_limit, None, "vorticity", r"$\omega_z$"),
        (leaf_polygons, alpha, "plasma", 0.0, max(0.5, float(np.max(alpha))), None, r"blending $\alpha$", r"$\alpha$"),
        (leaf_polygons, level, level_cmap, minimum_level, maximum_level, level_norm, "AMR level", "level"),
    )
    for ax, (polygons, values, cmap, vmin, vmax, norm, title, label) in zip(axes, specs):
        artist = field_collection(
            polygons,
            values,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors=(0.08, 0.08, 0.08, 0.50) if title == "AMR level" else "none",
            linewidths=0.10 if title == "AMR level" else 0.0,
            norm=norm,
        )
        ax.add_collection(artist)
        configure_axis(ax, bounds, title)
        colorbar = fig.colorbar(artist, ax=ax, label=label, shrink=0.9)
        if title == "AMR level":
            colorbar.set_ticks(np.arange(minimum_level, maximum_level + 1))
    fig.suptitle(f"Rayleigh-Taylor AMR MPI at t={time:g}")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def refinement_summary(
    leaf_values: dict[str, np.ndarray],
) -> dict[str, object]:
    levels = leaf_values["level"].astype(int)
    alpha = leaf_values["alpha"]
    variation = leaf_values["density_variation"]
    unique, counts = np.unique(levels, return_counts=True)
    threshold = float(np.percentile(variation, 90.0))
    high_feature = variation >= threshold
    maximum_level = int(np.max(levels))
    near_maximum = levels >= maximum_level - 1
    x = leaf_values["center_x"][high_feature]
    y = leaf_values["center_y"][high_feature]
    return {
        "level_counts_by_leaf": {
            str(int(level)): int(count) for level, count in zip(unique, counts)
        },
        "max_level": maximum_level,
        "leaf_density_variation_p90": threshold,
        "high_variation_leaf_count": int(np.count_nonzero(high_feature)),
        "high_variation_near_max_level_overlap_fraction": float(
            np.mean(near_maximum[high_feature])
        ),
        "high_variation_nonzero_alpha_overlap_fraction": float(
            np.mean(alpha[high_feature] > 0.0)
        ),
        "nonzero_alpha_leaf_count": int(np.count_nonzero(alpha > 0.0)),
        "high_variation_center_bbox": [
            float(np.min(x)),
            float(np.max(x)),
            float(np.min(y)),
            float(np.max(y)),
        ],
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
    tag = infer_output_tag(input_dir, args.output_tag)
    configure_style()

    data, metadata = load_rank_shards(input_dir)
    (
        subcell_polygons,
        subcell_values,
        leaf_polygons,
        leaf_values,
    ) = build_plot_data(data, int(metadata["degree"]))
    bounds = (
        float(data["x"].min()),
        float(data["x"].max()),
        float(data["y"].min()),
        float(data["y"].max()),
    )
    time = float(metadata["time"])
    level = leaf_values["level"]
    minimum_level = int(np.min(level))
    maximum_level = int(np.max(level))
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    level_boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_norm = mcolors.BoundaryNorm(level_boundaries, level_cmap.N)
    velocity_y_limit = symmetric_limit(subcell_values["velocity_y"])
    vorticity_limit = symmetric_limit(subcell_values["vorticity"])

    outputs = {
        name: output_dir / output_name(tag, name)
        for name in (
            "density",
            "pressure",
            "velocity_magnitude",
            "vertical_velocity",
            "vorticity",
            "blending_factor_alpha",
            "amr_level_leaf_mesh",
            "density_leaf_mesh",
            "refinement_check",
            "overview",
        )
    }
    outputs["summary"] = output_dir / output_name(tag, "summary", ".json")

    field_specs = (
        ("density", "density", "density", "magma", float(np.min(subcell_values["density"])), float(np.max(subcell_values["density"]))),
        ("pressure", "pressure", "pressure", "viridis", float(np.min(subcell_values["pressure"])), float(np.max(subcell_values["pressure"]))),
        ("velocity_magnitude", "speed", "velocity magnitude", "turbo", 0.0, upper_limit(subcell_values["speed"])),
        ("vertical_velocity", "velocity_y", "vertical velocity", "coolwarm", -velocity_y_limit, velocity_y_limit),
        ("vorticity", "vorticity", r"vorticity $\omega_z$", "coolwarm", -vorticity_limit, vorticity_limit),
    )
    for output_key, value_key, label, cmap, vmin, vmax in field_specs:
        plot_field(
            polygons=subcell_polygons,
            values=subcell_values[value_key],
            output=outputs[output_key],
            bounds=bounds,
            title=f"Rayleigh-Taylor {label}, t={time:g}",
            label=label,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            dpi=args.dpi,
        )

    plot_field(
        polygons=leaf_polygons,
        values=leaf_values["alpha"],
        output=outputs["blending_factor_alpha"],
        bounds=bounds,
        title=rf"DG-FV blending factor $\alpha$, t={time:g}",
        label=r"$\alpha$",
        cmap="plasma",
        vmin=0.0,
        vmax=max(0.5, float(np.max(leaf_values["alpha"]))),
        dpi=args.dpi,
    )
    plot_field(
        polygons=leaf_polygons,
        values=level,
        output=outputs["amr_level_leaf_mesh"],
        bounds=bounds,
        title=f"AMR level and leaf mesh, t={time:g}",
        label="level",
        cmap=level_cmap,
        vmin=minimum_level,
        vmax=maximum_level,
        dpi=args.dpi,
        edgecolors=(0.08, 0.08, 0.08, 0.66),
        linewidths=0.13,
        norm=level_norm,
        ticks=np.arange(minimum_level, maximum_level + 1),
    )
    plot_density_leaf_mesh(
        subcell_polygons=subcell_polygons,
        density=subcell_values["density"],
        leaf_polygons=leaf_polygons,
        output=outputs["density_leaf_mesh"],
        bounds=bounds,
        time=time,
        dpi=args.dpi,
    )
    plot_refinement_check(
        leaf_polygons=leaf_polygons,
        level=level,
        density_variation=leaf_values["density_variation"],
        output=outputs["refinement_check"],
        bounds=bounds,
        time=time,
        dpi=args.dpi,
    )
    plot_overview(
        subcell_polygons=subcell_polygons,
        density=subcell_values["density"],
        vorticity=subcell_values["vorticity"],
        leaf_polygons=leaf_polygons,
        alpha=leaf_values["alpha"],
        level=level,
        output=outputs["overview"],
        bounds=bounds,
        time=time,
        dpi=args.dpi,
    )

    refinement = refinement_summary(leaf_values)
    speed_nodal = np.hypot(data["velocity_x"], data["velocity_y"])
    summary = {
        "case_label": args.case_label,
        "output_tag": tag,
        **metadata,
        "num_solution_nodes": int(len(data)),
        "num_solution_subcells": int(len(subcell_polygons)),
        "domain_bounds": list(bounds),
        "ranges": {
            "density": [float(data["density"].min()), float(data["density"].max())],
            "pressure": [float(data["pressure"].min()), float(data["pressure"].max())],
            "velocity_x": [float(data["velocity_x"].min()), float(data["velocity_x"].max())],
            "velocity_y": [float(data["velocity_y"].min()), float(data["velocity_y"].max())],
            "velocity_magnitude": [float(speed_nodal.min()), float(speed_nodal.max())],
            "vorticity_subcell": [float(np.min(subcell_values["vorticity"])), float(np.max(subcell_values["vorticity"]))],
            "alpha": [float(np.min(leaf_values["alpha"])), float(np.max(leaf_values["alpha"]))],
            "level": [minimum_level, maximum_level],
        },
        "refinement_check": refinement,
        "generated": [str(path) for key, path in outputs.items() if key != "summary"],
    }
    outputs["summary"].write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(
        f"Loaded {metadata['num_ranks']} ranks, "
        f"{metadata['num_global_leaves']} leaves, {len(data)} nodes at t={time:g}; "
        f"subcell FV order={metadata['subcell_fv_order']}."
    )
    print(
        f"rho=[{data['density'].min():.8g}, {data['density'].max():.8g}], "
        f"p=[{data['pressure'].min():.8g}, {data['pressure'].max():.8g}], "
        f"levels=[{minimum_level}, {maximum_level}]."
    )
    print(f"Wrote {len(outputs)} files to {output_dir}.")


if __name__ == "__main__":
    main()
