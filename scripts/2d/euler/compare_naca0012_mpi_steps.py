#!/usr/bin/env python3
"""Compare two rank-partitioned NACA0012 MPI solution snapshots."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


NODES_PER_DIRECTION = 4
FACE_NODES = {
    1: np.array([0, 1, 2, 3]),
    2: np.array([3, 7, 11, 15]),
    3: np.array([12, 13, 14, 15]),
    4: np.array([0, 4, 8, 12]),
}


@dataclass(frozen=True)
class SnapshotSpec:
    quantity: str
    label: str
    slug: str
    step: int | None


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--step-a", type=int, default=190000)
    parser.add_argument("--step-b", type=int, default=200000)
    parser.add_argument(
        "--snapshot-a",
        help="Snapshot selector such as step1100000, 1100000, or solution_final.",
    )
    parser.add_argument(
        "--snapshot-b",
        help="Snapshot selector such as step1100000, 1100000, or solution_final.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_snapshot_spec(selector: str | None, fallback_step: int) -> SnapshotSpec:
    token = str(fallback_step) if selector is None else selector.strip().lower()
    if token in {"final", "solution_final"}:
        return SnapshotSpec("solution_final", "solution final", "final", None)
    token = token.removeprefix("solution_").removeprefix("step")
    if not token.isdigit():
        raise ValueError(f"Unsupported snapshot selector: {selector}")
    step = int(token)
    return SnapshotSpec(
        f"solution_step{step:08d}",
        f"step {step}",
        f"step{step:08d}",
        step,
    )


def load_snapshot(input_dir: Path, spec: SnapshotSpec) -> pd.DataFrame:
    pattern = f"*{spec.quantity}_rank*.csv"
    paths = sorted(input_dir.glob(pattern))
    if len(paths) != 64:
        raise RuntimeError(
            f"Expected 64 rank files for {spec.label}, found {len(paths)}."
        )
    frame = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    expected_rows = 2912 * NODES_PER_DIRECTION**2
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows for {spec.label}, found {len(frame)}."
        )
    if frame.duplicated(["global_element", "node"]).any():
        raise RuntimeError(
            f"Duplicate global element/node keys for {spec.label}."
        )
    if frame["time"].nunique() != 1:
        raise RuntimeError(f"Rank files disagree on time for {spec.label}.")
    return frame.sort_values(["global_element", "node"]).reset_index(drop=True)


def parse_airfoil_faces(mesh_path: Path) -> list[tuple[int, int, str]]:
    tokens = iter(mesh_path.read_text(encoding="ascii").split())
    if next(tokens) != "ISM-V2":
        raise RuntimeError("Unsupported mesh header.")
    num_corners = int(next(tokens))
    num_surfaces = int(next(tokens))
    num_elements = int(next(tokens))
    geometry_degree = int(next(tokens))

    for _ in range(3 * num_corners):
        next(tokens)
    for _ in range(6 * num_surfaces):
        next(tokens)

    airfoil_faces: list[tuple[int, int, str]] = []
    for element in range(num_elements):
        for _ in range(4):
            next(tokens)
        curved = [int(next(tokens)) for _ in range(4)]
        for flag in curved:
            if flag:
                for _ in range(3 * (geometry_degree + 1)):
                    next(tokens)
        labels = [next(tokens) for _ in range(4)]
        for side, label in enumerate(labels, start=1):
            if label in {"AirfoilTop", "AirfoilBottom"}:
                airfoil_faces.append((element, side, label))
    return airfoil_faces


def extract_surface(
    snapshot: pd.DataFrame, faces: list[tuple[int, int, str]], label: str
) -> pd.DataFrame:
    indexed = snapshot.set_index(["global_element", "node"])
    records = []
    for element, side, face_label in faces:
        if face_label != label:
            continue
        for node in FACE_NODES[side]:
            row = indexed.loc[(element, int(node))]
            records.append(
                {
                    "x": row.x,
                    "y": row.y,
                    "p": row.p,
                    "mach": row.mach,
                }
            )
    surface = pd.DataFrame.from_records(records)
    surface["x_key"] = surface.x.round(13)
    surface["y_key"] = surface.y.round(13)
    surface = (
        surface.groupby(["x_key", "y_key"], as_index=False)
        .agg(x=("x", "mean"), y=("y", "mean"), p=("p", "mean"), mach=("mach", "mean"))
        .sort_values("x")
        .reset_index(drop=True)
    )
    return surface


def normalized_l2(delta: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(delta) / np.linalg.norm(reference))


def field_metrics(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, dict[str, float]]:
    keys_match = np.array_equal(
        a[["global_element", "node"]].to_numpy(),
        b[["global_element", "node"]].to_numpy(),
    )
    coordinates_match = np.allclose(
        a[["x", "y"]].to_numpy(), b[["x", "y"]].to_numpy(), rtol=0.0, atol=1.0e-13
    )
    if not keys_match or not coordinates_match:
        raise RuntimeError("Snapshots do not share identical element/node coordinates.")

    masks = {
        "whole_domain": np.ones(len(a), dtype=bool),
        "near_airfoil":
            (a.x.to_numpy() >= -0.15)
            & (a.x.to_numpy() <= 1.25)
            & (np.abs(a.y.to_numpy()) <= 0.5),
    }
    metrics: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        item: dict[str, float] = {"nodes": int(mask.sum())}
        for variable in ("p", "mach"):
            av = a.loc[mask, variable].to_numpy()
            bv = b.loc[mask, variable].to_numpy()
            delta = bv - av
            maximum_index = int(np.argmax(np.abs(delta)))
            selected_indices = np.flatnonzero(mask)
            global_index = int(selected_indices[maximum_index])
            item[f"{variable}_linf"] = float(np.max(np.abs(delta)))
            item[f"{variable}_rms"] = float(np.sqrt(np.mean(delta**2)))
            item[f"{variable}_relative_l2"] = normalized_l2(delta, bv)
            item[f"{variable}_linf_x"] = float(a.x.iloc[global_index])
            item[f"{variable}_linf_y"] = float(a.y.iloc[global_index])
            item[f"{variable}_linf_signed_change"] = float(delta[maximum_index])
        metrics[name] = item
    return metrics


def surface_pair(
    a: pd.DataFrame, b: pd.DataFrame, p_inf: float = 1.0, gamma: float = 1.4, mach_inf: float = 0.85
) -> pd.DataFrame:
    merged = a.merge(b, on=["x_key", "y_key"], suffixes=("_a", "_b"), validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        raise RuntimeError("Surface node sets do not match between snapshots.")
    q_inf = 0.5 * gamma * p_inf * mach_inf**2
    merged["cp_a"] = (merged.p_a - p_inf) / q_inf
    merged["cp_b"] = (merged.p_b - p_inf) / q_inf
    merged["delta_p"] = merged.p_b - merged.p_a
    merged["delta_cp"] = merged.cp_b - merged.cp_a
    merged["delta_mach"] = merged.mach_b - merged.mach_a
    return merged.sort_values("x_a").reset_index(drop=True)


def pressure_force_coefficients(
    top: pd.DataFrame,
    bottom: pd.DataFrame,
    suffix: str,
    angle_of_attack_degrees: float = 1.0,
    p_inf: float = 1.0,
    gamma: float = 1.4,
    mach_inf: float = 0.85,
) -> dict[str, float]:
    # Traverse the airfoil counterclockwise: upper TE to LE, then lower LE to TE.
    x = np.concatenate(
        [top[f"x_{suffix}"].to_numpy()[::-1], bottom[f"x_{suffix}"].to_numpy()[1:]]
    )
    y = np.concatenate(
        [top[f"y_{suffix}"].to_numpy()[::-1], bottom[f"y_{suffix}"].to_numpy()[1:]]
    )
    pressure = np.concatenate(
        [top[f"p_{suffix}"].to_numpy()[::-1], bottom[f"p_{suffix}"].to_numpy()[1:]]
    ) - p_inf
    if abs(x[-1] - x[0]) + abs(y[-1] - y[0]) > 1.0e-13:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
        pressure = np.append(pressure, pressure[0])

    segment_pressure = 0.5 * (pressure[:-1] + pressure[1:])
    dx = np.diff(x)
    dy = np.diff(y)
    force_x = float(np.sum(-segment_pressure * dy))
    force_y = float(np.sum(segment_pressure * dx))
    angle = np.deg2rad(angle_of_attack_degrees)
    dynamic_pressure = 0.5 * gamma * p_inf * mach_inf**2
    drag = (force_x * np.cos(angle) + force_y * np.sin(angle)) / dynamic_pressure
    lift = (-force_x * np.sin(angle) + force_y * np.cos(angle)) / dynamic_pressure
    return {
        "pressure_drag_coefficient": float(drag),
        "pressure_lift_coefficient": float(lift),
        "force_x": force_x,
        "force_y": force_y,
    }


def shock_estimate(surface: pd.DataFrame, suffix: str) -> dict[str, float | None]:
    x = surface[f"x_{suffix}"].to_numpy()
    pressure = surface[f"p_{suffix}"].to_numpy()
    mach = surface[f"mach_{suffix}"].to_numpy()
    candidate = (x >= 0.15) & (x <= 0.95)
    x_candidate = x[candidate]
    p_candidate = pressure[candidate]
    m_candidate = mach[candidate]
    if len(x_candidate) < 8:
        raise RuntimeError("Too few surface nodes in shock search interval.")

    dense_x = np.linspace(x_candidate.min(), x_candidate.max(), 4001)
    dense_p = PchipInterpolator(x_candidate, p_candidate)(dense_x)
    dense_p = gaussian_filter1d(dense_p, sigma=5.0)
    pressure_gradient = np.gradient(dense_p, dense_x)
    pressure_index = int(np.argmax(pressure_gradient))
    pressure_location = float(dense_x[pressure_index])

    crossings = []
    for index in range(len(x_candidate) - 1):
        left_mach = m_candidate[index]
        right_mach = m_candidate[index + 1]
        if left_mach >= 1.0 and right_mach < 1.0:
            fraction = (1.0 - left_mach) / (right_mach - left_mach)
            crossing = x_candidate[index] + fraction * (
                x_candidate[index + 1] - x_candidate[index]
            )
            crossings.append(float(crossing))
    mach_location = (
        min(crossings, key=lambda value: abs(value - pressure_location))
        if crossings
        else None
    )
    return {
        "pressure_gradient_x": pressure_location,
        "pressure_gradient_max": float(pressure_gradient[pressure_index]),
        "mach_one_downcrossing_x": mach_location,
        "surface_mach_max": float(np.max(m_candidate)),
    }


def deduplicate_for_plot(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[
        (frame.x >= -0.2) & (frame.x <= 1.3) & (frame.y >= -0.5) & (frame.y <= 0.5),
        ["x", "y", "p", "mach"],
    ].copy()
    selected["x_key"] = selected.x.round(11)
    selected["y_key"] = selected.y.round(11)
    return (
        selected.groupby(["x_key", "y_key"], as_index=False)
        .agg(x=("x", "mean"), y=("y", "mean"), p=("p", "mean"), mach=("mach", "mean"))
    )


def triangulation(frame: pd.DataFrame) -> mtri.Triangulation:
    tri = mtri.Triangulation(frame.x.to_numpy(), frame.y.to_numpy())
    points_x = frame.x.to_numpy()[tri.triangles]
    points_y = frame.y.to_numpy()[tri.triangles]
    edge_lengths = np.sqrt(
        np.maximum.reduce(
            [
                (points_x[:, 0] - points_x[:, 1]) ** 2 + (points_y[:, 0] - points_y[:, 1]) ** 2,
                (points_x[:, 1] - points_x[:, 2]) ** 2 + (points_y[:, 1] - points_y[:, 2]) ** 2,
                (points_x[:, 2] - points_x[:, 0]) ** 2 + (points_y[:, 2] - points_y[:, 0]) ** 2,
            ]
        )
    )
    tri.set_mask(edge_lengths > 0.08)
    return tri


def downcrossing_on_line(
    tri: mtri.Triangulation,
    values: np.ndarray,
    y: float,
    expected_x: float,
) -> float | None:
    x = np.linspace(0.15, 1.05, 6001)
    interpolated = mtri.LinearTriInterpolator(tri, values)(x, np.full_like(x, y))
    mach = np.ma.filled(interpolated, np.nan)
    crossings = []
    for index in range(len(x) - 1):
        if not np.isfinite(mach[index]) or not np.isfinite(mach[index + 1]):
            continue
        if mach[index] >= 1.0 and mach[index + 1] < 1.0:
            fraction = (1.0 - mach[index]) / (mach[index + 1] - mach[index])
            crossings.append(float(x[index] + fraction * (x[index + 1] - x[index])))
    return min(crossings, key=lambda value: abs(value - expected_x)) if crossings else None


def sample_shock_lines(
    a: pd.DataFrame,
    b: pd.DataFrame,
    shocks: dict[str, dict[str, dict[str, float | None]]],
) -> dict[str, list[dict[str, float | None]]]:
    plot_a = deduplicate_for_plot(a)
    plot_b = deduplicate_for_plot(b)
    tri = triangulation(plot_a)
    samples: dict[str, list[dict[str, float | None]]] = {"top": [], "bottom": []}
    for name, y_values in (("top", [0.10, 0.20, 0.30]), ("bottom", [-0.10, -0.20, -0.30])):
        expected_a = float(shocks[name]["a"]["mach_one_downcrossing_x"])
        expected_b = float(shocks[name]["b"]["mach_one_downcrossing_x"])
        for y in y_values:
            x_a = downcrossing_on_line(tri, plot_a.mach.to_numpy(), y, expected_a)
            x_b = downcrossing_on_line(tri, plot_b.mach.to_numpy(), y, expected_b)
            samples[name].append(
                {
                    "y": y,
                    "x_a": x_a,
                    "x_b": x_b,
                    "shift": None if x_a is None or x_b is None else x_b - x_a,
                }
            )
    return samples


def draw_airfoil(axis: plt.Axes, top: pd.DataFrame, bottom: pd.DataFrame) -> None:
    x = np.concatenate([top.x_a.to_numpy(), bottom.x_a.to_numpy()[::-1]])
    y = np.concatenate([top.y_a.to_numpy(), bottom.y_a.to_numpy()[::-1]])
    axis.fill(x, y, color="white", zorder=20)
    axis.plot(top.x_a, top.y_a, color="black", linewidth=0.7, zorder=21)
    axis.plot(bottom.x_a, bottom.y_a, color="black", linewidth=0.7, zorder=21)


def plot_near_field(
    a: pd.DataFrame,
    b: pd.DataFrame,
    top: pd.DataFrame,
    bottom: pd.DataFrame,
    output_path: Path,
    label_a: str,
    label_b: str,
) -> None:
    plot_a = deduplicate_for_plot(a)
    plot_b = deduplicate_for_plot(b)
    merged = plot_a.merge(plot_b, on=["x_key", "y_key"], suffixes=("_a", "_b"), validate="one_to_one")
    tri = triangulation(plot_a)
    pressure_limits = (min(plot_a.p.min(), plot_b.p.min()), max(plot_a.p.max(), plot_b.p.max()))
    mach_limits = (min(plot_a.mach.min(), plot_b.mach.min()), max(plot_a.mach.max(), plot_b.mach.max()))
    dp = merged.p_b.to_numpy() - merged.p_a.to_numpy()
    dm = merged.mach_b.to_numpy() - merged.mach_a.to_numpy()
    dp_limit = max(float(np.quantile(np.abs(dp), 0.995)), 1.0e-8)
    dm_limit = max(float(np.quantile(np.abs(dm), 0.995)), 1.0e-8)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 6.3), constrained_layout=True)
    fields = [
        (plot_a.p.to_numpy(), pressure_limits, "viridis", f"Pressure, {label_a}"),
        (plot_b.p.to_numpy(), pressure_limits, "viridis", f"Pressure, {label_b}"),
        (dp, (-dp_limit, dp_limit), "coolwarm", "Pressure change"),
        (plot_a.mach.to_numpy(), mach_limits, "turbo", f"Mach, {label_a}"),
        (plot_b.mach.to_numpy(), mach_limits, "turbo", f"Mach, {label_b}"),
        (dm, (-dm_limit, dm_limit), "coolwarm", "Mach change"),
    ]
    for axis, (values, limits, cmap, title) in zip(axes.flat, fields):
        levels = np.linspace(limits[0], limits[1], 81)
        artist = axis.tricontourf(tri, values, levels=levels, cmap=cmap, extend="both")
        if title.startswith("Mach,"):
            axis.tricontour(tri, values, levels=[1.0], colors="white", linewidths=0.8)
        draw_airfoil(axis, top, bottom)
        axis.set_title(title, fontsize=10)
        axis.set_xlim(-0.1, 1.2)
        axis.set_ylim(-0.35, 0.35)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x/c")
        axis.set_ylabel("y/c")
        fig.colorbar(artist, ax=axis, shrink=0.86, pad=0.02)
    axes[1, 2].tricontour(
        tri, plot_a.mach.to_numpy(), levels=[1.0], colors="#1f77b4",
        linewidths=1.0, linestyles="--",
    )
    axes[1, 2].tricontour(
        tri, plot_b.mach.to_numpy(), levels=[1.0], colors="#d62728",
        linewidths=1.0,
    )
    axes[1, 2].plot([], [], "--", color="#1f77b4", label=f"M=1, {label_a}")
    axes[1, 2].plot([], [], "-", color="#d62728", label=f"M=1, {label_b}")
    axes[1, 2].legend(loc="upper left", fontsize=7)
    fig.suptitle("NACA0012 near-field comparison", fontsize=13)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_surfaces(
    top: pd.DataFrame,
    bottom: pd.DataFrame,
    shocks: dict[str, dict[str, dict[str, float | None]]],
    output_path: Path,
    label_a: str,
    label_b: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), constrained_layout=True)
    colors = {"a": "#1f77b4", "b": "#d62728"}
    labels = {"a": label_a, "b": label_b}
    for surface_name, surface, line_style in (
        ("top", top, "-"),
        ("bottom", bottom, "--"),
    ):
        for suffix in ("a", "b"):
            axes[0, 0].plot(
                surface[f"x_{suffix}"], surface[f"p_{suffix}"],
                line_style, color=colors[suffix], linewidth=1.3,
                label=f"{surface_name}, {labels[suffix]}",
            )
            axes[1, 0].plot(
                surface[f"x_{suffix}"], surface[f"mach_{suffix}"],
                line_style, color=colors[suffix], linewidth=1.3,
                label=f"{surface_name}, {labels[suffix]}",
            )
            shock_x = shocks[surface_name][suffix]["mach_one_downcrossing_x"]
            if shock_x is not None:
                axes[0, 0].axvline(shock_x, color=colors[suffix], alpha=0.45, linewidth=0.9)
                axes[1, 0].axvline(shock_x, color=colors[suffix], alpha=0.45, linewidth=0.9)
        axes[0, 1].plot(surface.x_a, surface.delta_p, line_style, linewidth=1.3, label=surface_name)
        axes[1, 1].plot(surface.x_a, surface.delta_mach, line_style, linewidth=1.3, label=surface_name)

    axes[0, 0].set_title("Surface pressure")
    axes[0, 1].set_title(f"Pressure change: {label_b} - {label_a}")
    axes[1, 0].set_title("Surface Mach number")
    axes[1, 1].set_title(f"Mach change: {label_b} - {label_a}")
    axes[1, 0].axhline(1.0, color="black", linewidth=0.7, alpha=0.6)
    axes[0, 1].axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    axes[1, 1].axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    for axis in axes.flat:
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("x/c")
        axis.grid(True, color="#d9d9d9", linewidth=0.5)
        axis.legend(fontsize=8, ncol=2)
    axes[0, 0].set_ylabel("p")
    axes[0, 1].set_ylabel("delta p")
    axes[1, 0].set_ylabel("Mach")
    axes[1, 1].set_ylabel("delta Mach")
    fig.suptitle("NACA0012 surface comparison", fontsize=13)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec_a = parse_snapshot_spec(args.snapshot_a, args.step_a)
    spec_b = parse_snapshot_spec(args.snapshot_b, args.step_b)
    snapshot_a = load_snapshot(args.input_dir, spec_a)
    snapshot_b = load_snapshot(args.input_dir, spec_b)
    faces = parse_airfoil_faces(args.mesh)

    surfaces = {}
    shocks: dict[str, dict[str, dict[str, float | None]]] = {}
    for name, label in (("top", "AirfoilTop"), ("bottom", "AirfoilBottom")):
        surface_a = extract_surface(snapshot_a, faces, label)
        surface_b = extract_surface(snapshot_b, faces, label)
        paired = surface_pair(surface_a, surface_b)
        surfaces[name] = paired
        shocks[name] = {
            "a": shock_estimate(paired, "a"),
            "b": shock_estimate(paired, "b"),
        }

    metrics = field_metrics(snapshot_a, snapshot_b)
    for name, surface in surfaces.items():
        p_index = int(np.argmax(np.abs(surface.delta_p.to_numpy())))
        mach_index = int(np.argmax(np.abs(surface.delta_mach.to_numpy())))
        metrics[f"surface_{name}"] = {
            "nodes": int(len(surface)),
            "p_linf": float(np.max(np.abs(surface.delta_p))),
            "p_rms": float(np.sqrt(np.mean(surface.delta_p**2))),
            "mach_linf": float(np.max(np.abs(surface.delta_mach))),
            "mach_rms": float(np.sqrt(np.mean(surface.delta_mach**2))),
            "p_linf_x": float(surface.x_a.iloc[p_index]),
            "p_linf_signed_change": float(surface.delta_p.iloc[p_index]),
            "mach_linf_x": float(surface.x_a.iloc[mach_index]),
            "mach_linf_signed_change": float(surface.delta_mach.iloc[mach_index]),
        }

    summary = {
        "snapshot_a": spec_a.quantity,
        "snapshot_b": spec_b.quantity,
        "step_a": spec_a.step,
        "step_b": spec_b.step,
        "time_a": float(snapshot_a.time.iloc[0]),
        "time_b": float(snapshot_b.time.iloc[0]),
        "rank_files_per_step": 64,
        "rows_per_step": int(len(snapshot_a)),
        "airfoil_faces": len(faces),
        "metrics": metrics,
        "shock_estimates": shocks,
        "shock_line_samples": sample_shock_lines(snapshot_a, snapshot_b, shocks),
        "pressure_force_coefficients": {
            "a": pressure_force_coefficients(surfaces["top"], surfaces["bottom"], "a"),
            "b": pressure_force_coefficients(surfaces["top"], surfaces["bottom"], "b"),
        },
    }
    for coefficient in ("pressure_drag_coefficient", "pressure_lift_coefficient"):
        a_value = summary["pressure_force_coefficients"]["a"][coefficient]
        b_value = summary["pressure_force_coefficients"]["b"][coefficient]
        summary["pressure_force_coefficients"][f"{coefficient}_change"] = b_value - a_value
    for name in ("top", "bottom"):
        for criterion in ("pressure_gradient_x", "mach_one_downcrossing_x"):
            a_value = shocks[name]["a"][criterion]
            b_value = shocks[name]["b"][criterion]
            summary["shock_estimates"][name][f"{criterion}_shift"] = (
                None if a_value is None or b_value is None else b_value - a_value
            )

    comparison_stem = f"naca0012_{spec_a.slug}_vs_{spec_b.slug}"
    summary_path = args.output_dir / f"{comparison_stem}_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="ascii")
    for name, surface in surfaces.items():
        surface.to_csv(
            args.output_dir / f"{comparison_stem}_{name}_surface.csv",
            index=False,
        )

    plot_near_field(
        snapshot_a,
        snapshot_b,
        surfaces["top"],
        surfaces["bottom"],
        args.output_dir / f"{comparison_stem}_near_field.png",
        spec_a.label,
        spec_b.label,
    )
    plot_surfaces(
        surfaces["top"],
        surfaces["bottom"],
        shocks,
        args.output_dir / f"{comparison_stem}_surfaces.png",
        spec_a.label,
        spec_b.label,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
