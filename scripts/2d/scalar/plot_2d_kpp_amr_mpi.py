#!/usr/bin/env python3
"""Plot rank-sharded 2D KPP AMR MPI output."""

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


PREFIX = "kpp_amr_mpi"
MANIFEST = "kpp_amr_solution_manifest.csv"
REQUIRED_COLUMNS = {
    "rank",
    "global_leaf_index",
    "forest_level",
    "trixi_level",
    "node",
    "x",
    "y",
    "u",
    "alpha",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <input-dir>/plots.",
    )
    parser.add_argument(
        "--output-tag",
        help="Filename tag; defaults to batchNNN inferred from input directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional legacy path override for the three-panel overview.",
    )
    parser.add_argument("--case-label", default="2D KPP AMR MPI")
    parser.add_argument("--u-min", type=float, default=-1.0)
    parser.add_argument("--u-max", type=float, default=14.0)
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
) -> tuple[pd.DataFrame, int, dict[str, int | float]]:
    manifest_path = input_dir / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    first = manifest.iloc[0]
    expected_ranks = int(first["num_ranks"])
    if len(manifest) != expected_ranks:
        raise RuntimeError(
            f"Manifest lists {len(manifest)} ranks; expected {expected_ranks}."
        )

    frames: list[pd.DataFrame] = []
    owned_leaves = 0
    for _, entry in manifest.sort_values("rank").iterrows():
        file_name = str(entry["file"])
        path = input_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"Missing rank shard: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path} is missing columns: {', '.join(sorted(missing))}"
            )
        expected_owned = int(entry["owned_leaves"])
        actual_owned = int(frame["global_leaf_index"].nunique())
        if actual_owned != expected_owned:
            raise RuntimeError(
                f"{path.name} contains {actual_owned} leaves; "
                f"manifest declares {expected_owned}."
            )
        owned_leaves += actual_owned
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise RuntimeError("All KPP MPI rank shards are empty.")
    data = pd.concat(frames, ignore_index=True)
    duplicate = data.duplicated(["global_leaf_index", "node"], keep=False)
    if duplicate.any():
        preview = data.loc[duplicate, ["rank", "global_leaf_index", "node"]]
        raise RuntimeError(
            "Duplicate leaf/node rows found:\n"
            + preview.head(12).to_string(index=False)
        )

    expected_leaves = int(first["num_global_leaves"])
    if owned_leaves != expected_leaves:
        raise RuntimeError(
            f"Loaded {owned_leaves} leaves; manifest declares {expected_leaves}."
        )
    degree = int(first["degree"])
    metadata: dict[str, int | float] = {
        "format_version": int(first["format_version"]),
        "time": float(first["time"]),
        "mesh_revision": int(first["mesh_revision"]),
        "num_ranks": expected_ranks,
        "num_global_leaves": expected_leaves,
        "degree": degree,
        "root_nx": int(first["root_nx"]),
        "root_ny": int(first["root_ny"]),
        "max_forest_level": int(first["max_forest_level"]),
    }
    return data, degree, metadata


def build_collections(
    data: pd.DataFrame,
    degree: int,
) -> tuple[
    list[np.ndarray],
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    nodes_1d = degree + 1
    nodes_per_leaf = nodes_1d * nodes_1d
    solution_polygons: list[np.ndarray] = []
    solution_values: list[float] = []
    leaf_polygons: list[np.ndarray] = []
    alpha_values: list[float] = []
    level_values: list[float] = []
    variation_values: list[float] = []

    for leaf_id, leaf in data.groupby("global_leaf_index", sort=True):
        leaf = leaf.sort_values("node")
        if len(leaf) != nodes_per_leaf:
            raise RuntimeError(
                f"Leaf {leaf_id} has {len(leaf)} nodes; expected {nodes_per_leaf}."
            )
        expected_nodes = np.arange(nodes_per_leaf)
        if not np.array_equal(leaf["node"].to_numpy(dtype=int), expected_nodes):
            raise RuntimeError(f"Leaf {leaf_id} has incomplete node numbering.")
        x = leaf["x"].to_numpy(dtype=float).reshape(nodes_1d, nodes_1d)
        y = leaf["y"].to_numpy(dtype=float).reshape(nodes_1d, nodes_1d)
        u = leaf["u"].to_numpy(dtype=float).reshape(nodes_1d, nodes_1d)

        for j in range(degree):
            for i in range(degree):
                solution_polygons.append(
                    np.array(
                        [
                            [x[j, i], y[j, i]],
                            [x[j, i + 1], y[j, i + 1]],
                            [x[j + 1, i + 1], y[j + 1, i + 1]],
                            [x[j + 1, i], y[j + 1, i]],
                        ]
                    )
                )
                solution_values.append(
                    0.25
                    * (
                        u[j, i]
                        + u[j, i + 1]
                        + u[j + 1, i + 1]
                        + u[j + 1, i]
                    )
                )

        leaf_polygons.append(
            np.array(
                [
                    [x[0, 0], y[0, 0]],
                    [x[0, -1], y[0, -1]],
                    [x[-1, -1], y[-1, -1]],
                    [x[-1, 0], y[-1, 0]],
                ]
            )
        )
        alpha_values.append(float(leaf.iloc[0]["alpha"]))
        level_values.append(float(leaf.iloc[0]["trixi_level"]))
        variation_values.append(float(np.max(u) - np.min(u)))

    return (
        solution_polygons,
        np.asarray(solution_values),
        leaf_polygons,
        np.asarray(alpha_values),
        np.asarray(level_values),
        np.asarray(variation_values),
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


def configure_axis(axis: plt.Axes, title: str) -> None:
    axis.set_title(title)
    axis.set_aspect("equal")
    axis.set_xlim(-2.0, 2.0)
    axis.set_ylim(-2.0, 2.0)
    axis.set_xlabel("x")
    axis.set_ylabel("y")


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


def plot_single_field(
    *,
    polygons: list[np.ndarray],
    values: np.ndarray,
    output: Path,
    title: str,
    colorbar_label: str,
    cmap: str | mcolors.Colormap,
    vmin: float,
    vmax: float,
    dpi: int,
    edgecolors: str | tuple[float, float, float, float] = "none",
    linewidths: float = 0.0,
    norm: mcolors.Normalize | None = None,
    ticks: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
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
    configure_axis(ax, title)
    colorbar = fig.colorbar(collection, ax=ax, label=colorbar_label, pad=0.02)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_solution_leaf_mesh(
    *,
    solution_polygons: list[np.ndarray],
    solution_values: np.ndarray,
    leaf_polygons: list[np.ndarray],
    output: Path,
    title: str,
    u_min: float,
    u_max: float,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.0), constrained_layout=True)
    solution = field_collection(
        solution_polygons,
        solution_values,
        cmap="turbo",
        vmin=u_min,
        vmax=u_max,
    )
    ax.add_collection(solution)
    ax.add_collection(
        PolyCollection(
            leaf_polygons,
            facecolors="none",
            edgecolors=(0.08, 0.08, 0.08, 0.68),
            linewidths=0.22,
        )
    )
    configure_axis(ax, title)
    fig.colorbar(solution, ax=ax, label="u", pad=0.02)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overview(
    *,
    solution_polygons: list[np.ndarray],
    solution_values: np.ndarray,
    leaf_polygons: list[np.ndarray],
    alpha_values: np.ndarray,
    level_values: np.ndarray,
    output: Path,
    time: float,
    u_min: float,
    u_max: float,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    solution = field_collection(
        solution_polygons,
        solution_values,
        cmap="turbo",
        vmin=u_min,
        vmax=u_max,
    )
    axes[0].add_collection(solution)
    configure_axis(axes[0], rf"KPP solution $u$ at $t={time:g}$")
    figure.colorbar(solution, ax=axes[0], label="u", shrink=0.86)

    alpha = field_collection(
        leaf_polygons,
        alpha_values,
        cmap="plasma",
        vmin=0.0,
        vmax=max(0.6, float(np.max(alpha_values))),
    )
    axes[1].add_collection(alpha)
    configure_axis(axes[1], r"DG-FV blending factor $\alpha$")
    figure.colorbar(alpha, ax=axes[1], label=r"$\alpha$", shrink=0.86)

    minimum_level = int(np.min(level_values))
    maximum_level = int(np.max(level_values))
    boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)
    mesh = field_collection(
        leaf_polygons,
        level_values,
        cmap=level_cmap,
        vmin=minimum_level,
        vmax=maximum_level,
        edgecolors=(0.1, 0.1, 0.1, 0.72),
        linewidths=0.12,
        norm=level_norm,
    )
    axes[2].add_collection(mesh)
    configure_axis(axes[2], "AMR level and leaf mesh")
    colorbar = figure.colorbar(mesh, ax=axes[2], label="level", shrink=0.86)
    colorbar.set_ticks(np.arange(minimum_level, maximum_level + 1))

    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_refinement_check(
    *,
    leaf_polygons: list[np.ndarray],
    level_values: np.ndarray,
    variation_values: np.ndarray,
    output: Path,
    time: float,
    dpi: int,
) -> None:
    minimum_level = int(np.min(level_values))
    maximum_level = int(np.max(level_values))
    boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)
    variation_scale = max(float(np.percentile(variation_values, 99.5)), 1.0e-14)
    normalized_variation = np.clip(variation_values / variation_scale, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), constrained_layout=True)
    level = field_collection(
        leaf_polygons,
        level_values,
        cmap=level_cmap,
        vmin=minimum_level,
        vmax=maximum_level,
        edgecolors=(0.1, 0.1, 0.1, 0.58),
        linewidths=0.12,
        norm=level_norm,
    )
    axes[0].add_collection(level)
    configure_axis(axes[0], f"AMR level at t={time:g}")
    level_colorbar = fig.colorbar(level, ax=axes[0], label="level", shrink=0.88)
    level_colorbar.set_ticks(np.arange(minimum_level, maximum_level + 1))

    variation = field_collection(
        leaf_polygons,
        normalized_variation,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        edgecolors=(0.08, 0.08, 0.08, 0.28),
        linewidths=0.08,
    )
    axes[1].add_collection(variation)
    configure_axis(axes[1], r"Normalized leaf variation $\Delta u$")
    fig.colorbar(
        variation,
        ax=axes[1],
        label=r"normalized $\Delta u$",
        shrink=0.88,
    )
    fig.suptitle("KPP AMR refinement check")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def refinement_summary(
    level_values: np.ndarray,
    alpha_values: np.ndarray,
    variation_values: np.ndarray,
) -> dict[str, object]:
    levels = level_values.astype(int)
    unique, counts = np.unique(levels, return_counts=True)
    threshold = float(np.percentile(variation_values, 90.0))
    high_feature = variation_values >= threshold
    maximum_level = int(np.max(levels))
    near_maximum = levels >= maximum_level - 1
    overlap = float(np.mean(near_maximum[high_feature]))
    limiter_overlap = float(np.mean(alpha_values[high_feature] > 0.0))
    return {
        "level_counts_by_leaf": {
            str(int(level)): int(count) for level, count in zip(unique, counts)
        },
        "max_trixi_level": maximum_level,
        "leaf_u_variation_p90": threshold,
        "high_variation_leaf_count": int(np.count_nonzero(high_feature)),
        "high_variation_near_max_level_overlap_fraction": overlap,
        "high_variation_nonzero_alpha_overlap_fraction": limiter_overlap,
        "nonzero_alpha_leaf_count": int(np.count_nonzero(alpha_values > 0.0)),
    }


def main() -> None:
    args = parse_args()
    if not args.u_min < args.u_max:
        raise ValueError("--u-min must be smaller than --u-max")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_dir / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = infer_output_tag(input_dir, args.output_tag)

    configure_style()
    data, degree, metadata = load_rank_shards(input_dir)
    (
        solution_polygons,
        solution_values,
        leaf_polygons,
        alpha_values,
        level_values,
        variation_values,
    ) = build_collections(data, degree)
    time = float(metadata["time"])
    minimum_level = int(np.min(level_values))
    maximum_level = int(np.max(level_values))
    boundaries = np.arange(minimum_level - 0.5, maximum_level + 1.5)
    level_cmap = plt.get_cmap("viridis", maximum_level - minimum_level + 1)
    level_norm = mcolors.BoundaryNorm(boundaries, level_cmap.N)

    outputs = {
        "solution_u": output_dir / output_name(tag, "solution_u"),
        "blending_factor_alpha": output_dir
        / output_name(tag, "blending_factor_alpha"),
        "amr_level_leaf_mesh": output_dir
        / output_name(tag, "amr_level_leaf_mesh"),
        "solution_leaf_mesh": output_dir
        / output_name(tag, "solution_leaf_mesh"),
        "refinement_check": output_dir
        / output_name(tag, "refinement_check"),
        "overview": (
            args.output.expanduser().resolve()
            if args.output is not None
            else output_dir / output_name(tag, "overview")
        ),
        "summary": output_dir / output_name(tag, "summary", ".json"),
    }

    plot_single_field(
        polygons=solution_polygons,
        values=solution_values,
        output=outputs["solution_u"],
        title=rf"KPP solution $u$ at $t={time:g}$",
        colorbar_label="u",
        cmap="turbo",
        vmin=args.u_min,
        vmax=args.u_max,
        dpi=args.dpi,
    )
    plot_single_field(
        polygons=leaf_polygons,
        values=alpha_values,
        output=outputs["blending_factor_alpha"],
        title=rf"DG-FV blending factor $\alpha$ at $t={time:g}$",
        colorbar_label=r"$\alpha$",
        cmap="plasma",
        vmin=0.0,
        vmax=max(0.6, float(np.max(alpha_values))),
        dpi=args.dpi,
    )
    plot_single_field(
        polygons=leaf_polygons,
        values=level_values,
        output=outputs["amr_level_leaf_mesh"],
        title=f"AMR level and leaf mesh at t={time:g}",
        colorbar_label="Trixi-equivalent level",
        cmap=level_cmap,
        vmin=minimum_level,
        vmax=maximum_level,
        dpi=args.dpi,
        edgecolors=(0.1, 0.1, 0.1, 0.72),
        linewidths=0.16,
        norm=level_norm,
        ticks=np.arange(minimum_level, maximum_level + 1),
    )
    plot_solution_leaf_mesh(
        solution_polygons=solution_polygons,
        solution_values=solution_values,
        leaf_polygons=leaf_polygons,
        output=outputs["solution_leaf_mesh"],
        title=rf"KPP solution $u$ and AMR leaf mesh at $t={time:g}$",
        u_min=args.u_min,
        u_max=args.u_max,
        dpi=args.dpi,
    )
    plot_refinement_check(
        leaf_polygons=leaf_polygons,
        level_values=level_values,
        variation_values=variation_values,
        output=outputs["refinement_check"],
        time=time,
        dpi=args.dpi,
    )
    plot_overview(
        solution_polygons=solution_polygons,
        solution_values=solution_values,
        leaf_polygons=leaf_polygons,
        alpha_values=alpha_values,
        level_values=level_values,
        output=outputs["overview"],
        time=time,
        u_min=args.u_min,
        u_max=args.u_max,
        dpi=args.dpi,
    )

    refinement = refinement_summary(
        level_values,
        alpha_values,
        variation_values,
    )
    summary = {
        "case_label": args.case_label,
        "output_tag": tag,
        **metadata,
        "num_solution_nodes": int(len(data)),
        "num_solution_subcells": int(len(solution_polygons)),
        "ranges": {
            "x": [float(data["x"].min()), float(data["x"].max())],
            "y": [float(data["y"].min()), float(data["y"].max())],
            "u_nodal": [float(data["u"].min()), float(data["u"].max())],
            "u_subcell_average": [
                float(np.min(solution_values)),
                float(np.max(solution_values)),
            ],
            "alpha": [float(np.min(alpha_values)), float(np.max(alpha_values))],
            "trixi_level": [minimum_level, maximum_level],
            "leaf_u_variation": [
                float(np.min(variation_values)),
                float(np.max(variation_values)),
            ],
        },
        "refinement_check": refinement,
        "generated": [str(path) for key, path in outputs.items() if key != "summary"],
    }
    outputs["summary"].write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(
        f"Loaded {metadata['num_ranks']} ranks, "
        f"{metadata['num_global_leaves']} leaves, {len(data)} nodes at t={time:g}."
    )
    print(
        f"u=[{data['u'].min():.8g}, {data['u'].max():.8g}], "
        f"alpha=[{alpha_values.min():.8g}, {alpha_values.max():.8g}], "
        f"levels=[{minimum_level}, {maximum_level}]."
    )
    print(f"Wrote {len(outputs)} files to {output_dir}.")


if __name__ == "__main__":
    main()
