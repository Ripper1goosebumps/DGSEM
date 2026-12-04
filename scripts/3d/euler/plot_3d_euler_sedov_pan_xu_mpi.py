#!/usr/bin/env python3

"""Plot the fixed-grid DGSEM realization of Pan and Xu's 3D Sedov test.

The figure selection follows Pan and Xu, JSC 88:8 (2021), Section 4.4:
three-dimensional density/pressure views, all available samples versus radius,
and density/pressure profiles on y=z=0 at t=1. Additional figures diagnose the
Sedov shock-radius law, spherical symmetry, shock capturing, and conservation.

The appended-raw VTU reader is shared with the spherical-Riemann postprocessor.
No planar Riemann solution or unavailable Sedov profile is labeled as exact.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
import numpy as np

import plot_3d_euler_spherical_riemann_mpi as common


DOMAIN_MAXIMUM = 1.2
THEORY_SHOCK_RADIUS = 1.0
GAMMA = 1.4
SIMILARITY_SHOCK_SPEED = 0.4
STRONG_SHOCK_DENSITY = 6.0
STRONG_SHOCK_PRESSURE = (
    2.0 / (GAMMA + 1.0) * SIMILARITY_SHOCK_SPEED**2
)
STRONG_SHOCK_RADIAL_VELOCITY = (
    2.0 / (GAMMA + 1.0) * SIMILARITY_SHOCK_SPEED
)
REFERENCE_URL = "https://www.math.hkust.edu.hk/~makxu/PAPER/ALE-GKS-3D.pdf"


def discover_job(input_dir: Path) -> tuple[Path, Path, Path, Path]:
    snapshots = sorted(
        input_dir.rglob("sedov_pan_xu_3d_step_*.pvtu"),
        key=common.step_from_path,
    )
    if not snapshots:
        raise FileNotFoundError(f"No sedov_pan_xu_3d_step_*.pvtu below {input_dir}")
    parents = {path.parent for path in snapshots}
    if len(parents) != 1:
        locations = "\n".join(f"  - {path}" for path in sorted(parents))
        raise ValueError(
            "More than one Pan-Xu Sedov job was found; pass one job directory:\n"
            f"{locations}"
        )
    snapshot = snapshots[-1]
    job_dir = snapshot.parent
    history = common.discover_single(job_dir, "sedov_pan_xu_3d_mpi_history.csv")
    final_radial = common.discover_single(
        job_dir,
        f"sedov_pan_xu_3d_radial_step_{common.step_from_path(snapshot):08d}.csv",
    )
    initial_radial = common.discover_single(
        job_dir, "sedov_pan_xu_3d_radial_step_00000000.csv"
    )
    return snapshot, history, initial_radial, final_radial


def load_radial_scatter(pvtu_path: Path) -> dict[str, np.ndarray]:
    root = ET.parse(pvtu_path).getroot()
    sources = [node.get("Source") for node in root.findall(".//Piece")]
    if not sources or any(source is None for source in sources):
        raise ValueError(f"No valid pieces in {pvtu_path}")
    chunks = {name: [] for name in ("radius", "density", "pressure")}
    for source in sources:
        shard = pvtu_path.parent / str(source)
        _, fields, _, _ = common.read_vtu_shard(shard, set(chunks))
        for name in chunks:
            chunks[name].append(fields[name].copy())
    return {name: np.concatenate(values) for name, values in chunks.items()}


def shell_mask(radial: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(radial["r_weighted_mean"])
        & (radial["r_weighted_mean"] >= 0.0)
        & (radial["r_weighted_mean"] <= DOMAIN_MAXIMUM)
        & (radial["shell_quadrature_volume"] > 0.0)
    )


def load_similarity_reference(path: Path) -> dict[str, np.ndarray | str | float]:
    table = common.load_table(path)
    required = {
        "time",
        "r_weighted_mean",
        "density_exact",
        "pressure_exact",
        "radial_velocity_exact",
    }
    missing = sorted(required.difference(table.dtype.names or ()))
    if missing:
        raise ValueError(
            f"Similarity reference {path} is missing columns: {', '.join(missing)}"
        )

    finite = np.isfinite(table["r_weighted_mean"])
    order = np.argsort(table["r_weighted_mean"][finite])
    radius = np.asarray(table["r_weighted_mean"][finite][order], dtype=float)
    if not radius.size:
        raise ValueError(f"Similarity reference {path} contains no finite radii")
    times = np.asarray(table["time"][finite][order], dtype=float)
    time = float(np.nanmedian(times))
    if not np.isclose(time, 1.0, rtol=0.0, atol=5.0e-8):
        raise ValueError(
            f"Similarity reference is for t={time:.12g}; this plot expects t=1"
        )

    reference: dict[str, np.ndarray | str | float] = {
        "source_path": str(path.resolve()),
        "time": time,
        "radius": radius,
    }
    for name in ("density_exact", "pressure_exact", "radial_velocity_exact"):
        reference[name] = np.asarray(table[name][finite][order], dtype=float)
    return reference


def similarity_reference_on_radii(
    reference: dict[str, np.ndarray | str | float], radius: np.ndarray
) -> dict[str, np.ndarray]:
    source_radius = np.asarray(reference["radius"], dtype=float)
    inner = source_radius < THEORY_SHOCK_RADIUS
    inner_radius = np.concatenate(
        (source_radius[inner], np.array([THEORY_SHOCK_RADIUS]))
    )
    target = np.asarray(radius, dtype=float)
    result = {"radius": target.copy()}
    shock_and_outer = {
        "density_exact": (STRONG_SHOCK_DENSITY, 1.0),
        "pressure_exact": (STRONG_SHOCK_PRESSURE, 0.0),
        "radial_velocity_exact": (STRONG_SHOCK_RADIAL_VELOCITY, 0.0),
    }
    for name, (shock_value, outer_value) in shock_and_outer.items():
        source_values = np.asarray(reference[name], dtype=float)
        inner_values = np.concatenate(
            (source_values[inner], np.array([shock_value]))
        )
        values = np.interp(
            np.minimum(target, THEORY_SHOCK_RADIUS), inner_radius, inner_values
        )
        values[target > THEORY_SHOCK_RADIUS] = outer_value
        result[name] = values
    return result


def similarity_reference_curve(
    reference: dict[str, np.ndarray | str | float], points: int = 900
) -> dict[str, np.ndarray]:
    inner_radius = np.linspace(0.0, THEORY_SHOCK_RADIUS, points)
    inner = similarity_reference_on_radii(reference, inner_radius)
    outer_radius = np.linspace(THEORY_SHOCK_RADIUS, DOMAIN_MAXIMUM, 120)
    curve = {
        "radius": np.concatenate((inner_radius, outer_radius)),
        "density_exact": np.concatenate(
            (inner["density_exact"], np.ones_like(outer_radius))
        ),
        "pressure_exact": np.concatenate(
            (inner["pressure_exact"], np.zeros_like(outer_radius))
        ),
        "radial_velocity_exact": np.concatenate(
            (inner["radial_velocity_exact"], np.zeros_like(outer_radius))
        ),
    }
    return curve


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def finite_norm(values: np.ndarray, lower_quantile=0.0, upper_quantile=1.0):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return Normalize(0.0, 1.0)
    lower = float(np.quantile(finite, lower_quantile))
    upper = float(np.quantile(finite, upper_quantile))
    if np.isclose(lower, upper):
        upper = lower + max(abs(lower) * 1.0e-8, 1.0e-12)
    return Normalize(lower, upper)


def draw_plane(
    figure: plt.Figure,
    axis: plt.Axes,
    plane: common.PlaneGrid,
    field: str,
    label: str,
    color_map: str,
    norm=None,
    contours: bool = False,
) -> None:
    values = plane.fields[field]
    image = axis.pcolormesh(
        plane.horizontal,
        plane.vertical,
        values,
        shading="auto",
        cmap=color_map,
        norm=norm if norm is not None else finite_norm(values),
        rasterized=True,
    )
    if contours:
        axis.contour(
            plane.horizontal,
            plane.vertical,
            values,
            levels=20,
            colors="#202020",
            linewidths=0.25,
            alpha=0.38,
        )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.84)
    colorbar.set_label(label)
    axis.set_xlabel(plane.horizontal_label)
    axis.set_ylabel(plane.vertical_label)
    axis.set_xlim(0.0, DOMAIN_MAXIMUM)
    axis.set_ylim(0.0, DOMAIN_MAXIMUM)
    axis.set_aspect("equal")


def draw_reference_radii(axis: plt.Axes, shock_proxy: float) -> None:
    axis.axvline(
        THEORY_SHOCK_RADIUS,
        color="#7A5195",
        linestyle=":",
        linewidth=1.3,
        label=r"Sedov similarity $R(1)=1$",
    )
    axis.axvline(
        shock_proxy,
        color="#D55E00",
        linestyle="--",
        linewidth=1.1,
        label="numerical shock-radius proxy",
    )


def draw_axis_and_shell(
    axis: plt.Axes,
    profiles: dict[str, dict[str, np.ndarray]],
    radial: np.ndarray,
    field: str,
    shell_mean: str,
    shell_std: str,
    ylabel: str,
    shock_proxy: float,
) -> None:
    colors = ("#0072B2", "#D55E00", "#009E73")
    markers = ("o", "s", "^")
    for color, marker, (name, profile) in zip(colors, markers, profiles.items()):
        axis.plot(
            profile["radius"],
            profile[field],
            color=color,
            linewidth=0.9,
            marker=marker,
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.65,
            markevery=2,
            label=name,
            zorder=3,
        )
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    mean = radial[shell_mean][selected]
    standard_deviation = radial[shell_std][selected]
    axis.fill_between(
        radius,
        mean - standard_deviation,
        mean + standard_deviation,
        color="#9E9E9E",
        alpha=0.3,
        linewidth=0.0,
        label=r"shell mean $\pm1\sigma$",
        zorder=1,
    )
    axis.plot(
        radius,
        mean,
        color="#111111",
        linewidth=1.6,
        label="spherical-shell mean (not exact)",
        zorder=4,
    )
    draw_reference_radii(axis, shock_proxy)
    axis.set_xlim(0.0, DOMAIN_MAXIMUM)
    axis.set_xlabel("Radius r")
    axis.set_ylabel(ylabel)


def plot_paper_axis_profiles(
    snapshot: common.Snapshot,
    profiles: dict[str, dict[str, np.ndarray]],
    radial: np.ndarray,
    shock_proxy: float,
    path: Path,
    dpi: int,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    draw_axis_and_shell(
        axes[0], profiles, radial, "density", "density_mean", "density_std",
        r"Density $\rho$", shock_proxy,
    )
    draw_axis_and_shell(
        axes[1], profiles, radial, "pressure", "pressure_mean", "pressure_std",
        r"Pressure $p$", shock_proxy,
    )
    axes[0].axhline(
        STRONG_SHOCK_DENSITY,
        color="#666666",
        linestyle="-.",
        linewidth=0.9,
        label=r"ideal strong-shock ratio $\rho_2/\rho_1=6$",
    )
    axes[0].set_ylim(bottom=0.0, top=max(6.25, axes[0].get_ylim()[1]))
    axes[0].legend(frameon=False, fontsize=7.2, ncol=2)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2)
    axes[0].set_title("Density")
    axes[1].set_title("Pressure")
    figure.suptitle(
        "Pan-Xu Section 4.4-style coordinate-axis profiles\n"
        f"t={snapshot.time:g}; no exact density/pressure profile in run files",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_all_samples(
    scatter: dict[str, np.ndarray],
    radial: np.ndarray,
    shock_proxy: float,
    path: Path,
    dpi: int,
) -> None:
    selected = shell_mask(radial)
    shell_radius = radial["r_weighted_mean"][selected]
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)
    for axis, field, shell_field, ylabel, color in (
        (axes[0], "density", "density_mean", r"Density $\rho$", "#0072B2"),
        (axes[1], "pressure", "pressure_mean", r"Pressure $p$", "#D55E00"),
    ):
        axis.scatter(
            scatter["radius"],
            scatter[field],
            s=2.0,
            alpha=0.12,
            linewidths=0.0,
            color=color,
            rasterized=True,
            label="VTK corner samples",
        )
        axis.plot(
            shell_radius,
            radial[shell_field][selected],
            color="#111111",
            linewidth=1.55,
            label="spherical-shell mean (not exact)",
        )
        draw_reference_radii(axis, shock_proxy)
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(ylabel)
        axis.legend(frameon=False, fontsize=7.7)
    axes[0].axhline(
        STRONG_SHOCK_DENSITY,
        color="#666666",
        linestyle="-.",
        linewidth=0.9,
        label=r"ideal strong-shock ratio $6$",
    )
    axes[0].set_ylim(0.0, max(6.25, float(np.max(scatter["density"])) * 1.04))
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_ylim(bottom=0.0)
    figure.suptitle(
        "Pan-Xu Figure 10-style radial sample distributions at t=1\n"
        "Fixed-grid DGSEM corner samples and quadrature-weighted shell means",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_center_overview(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xy"]
    panels = (
        ("density", r"Density $\rho$", "viridis", None),
        ("pressure", r"Pressure $p$", "magma", None),
        ("mach", "Mach number", "turbo", None),
        ("radial_velocity", r"Radial velocity $u_r$", "RdBu_r", "symmetric"),
        ("tangential_speed", r"Tangential speed $|u_t|$", "cividis", None),
        ("shock_indicator_alpha", r"Shock indicator $\alpha$", "inferno", None),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.7), constrained_layout=True)
    for axis, (field, label, color_map, mode) in zip(axes.flat, panels):
        norm = None
        if mode == "symmetric":
            values = plane.fields[field]
            limit = max(float(np.quantile(np.abs(values), 0.995)), 1.0e-14)
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        draw_plane(figure, axis, plane, field, label, color_map, norm=norm)
        axis.set_title(label)
    figure.suptitle(
        f"Pan-Xu Sedov center-plane diagnostics (z=0), t={snapshot.time:g}",
        fontsize=15,
    )
    save_figure(figure, path, dpi)


def plot_single_plane_field(
    snapshot: common.Snapshot,
    field: str,
    label: str,
    color_map: str,
    path: Path,
    dpi: int,
) -> None:
    plane = snapshot.planes["xy"]
    figure, axis = plt.subplots(figsize=(7.8, 6.8), constrained_layout=True)
    draw_plane(
        figure, axis, plane, field, label, color_map, contours=True
    )
    axis.set_title(
        f"Pan-Xu Sedov {label.lower()} on z=0\n"
        f"t={snapshot.time:g}, fixed-grid DGSEM, {snapshot.mpi_ranks} MPI ranks"
    )
    save_figure(figure, path, dpi)


def plot_orthogonal_density(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    arrays = [snapshot.planes[name].fields["density"] for name in ("xy", "xz", "yz")]
    norm = finite_norm(np.concatenate([values.ravel() for values in arrays]))
    figure, axes = plt.subplots(1, 3, figsize=(15.3, 5.1), constrained_layout=True)
    image = None
    for axis, name, values in zip(axes, ("xy", "xz", "yz"), arrays):
        plane = snapshot.planes[name]
        image = axis.pcolormesh(
            plane.horizontal, plane.vertical, values, shading="auto",
            cmap="viridis", norm=norm, rasterized=True,
        )
        axis.contour(
            plane.horizontal, plane.vertical, values, levels=18,
            colors="#202020", linewidths=0.25, alpha=0.35,
        )
        axis.set_title(f"{name.upper()} symmetry plane")
        axis.set_xlabel(plane.horizontal_label)
        axis.set_ylabel(plane.vertical_label)
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_ylim(0.0, DOMAIN_MAXIMUM)
        axis.set_aspect("equal")
    if image is not None:
        colorbar = figure.colorbar(image, ax=axes, shrink=0.84)
        colorbar.set_label(r"Density $\rho$")
    figure.suptitle(f"Orthogonal density slices at t={snapshot.time:g}", fontsize=15)
    save_figure(figure, path, dpi)


def plot_three_dimensional_fields(
    snapshot: common.Snapshot, path: Path, dpi: int
) -> None:
    figure = plt.figure(figsize=(15.0, 7.2), constrained_layout=True)
    for panel, (field, label, color_map) in enumerate(
        (("density", r"Density $\rho$", "viridis"),
         ("pressure", r"Pressure $p$", "magma")),
        start=1,
    ):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        values = np.concatenate(
            [snapshot.planes[name].fields[field].ravel() for name in ("xy", "xz", "yz")]
        )
        norm = finite_norm(values)
        color_table = matplotlib.colormaps[color_map]
        for name in ("xy", "xz", "yz"):
            plane = snapshot.planes[name]
            horizontal, vertical = np.meshgrid(plane.horizontal, plane.vertical)
            if name == "xy":
                x, y, z = horizontal, vertical, np.zeros_like(horizontal)
            elif name == "xz":
                x, y, z = horizontal, np.zeros_like(horizontal), vertical
            else:
                x, y, z = np.zeros_like(horizontal), horizontal, vertical
            axis.plot_surface(
                x, y, z,
                facecolors=color_table(norm(plane.fields[field])),
                rstride=1, cstride=1, linewidth=0.0,
                antialiased=False, shade=False,
            )
        scalar_map = cm.ScalarMappable(norm=norm, cmap=color_table)
        scalar_map.set_array(values)
        colorbar = figure.colorbar(scalar_map, ax=axis, shrink=0.68, pad=0.08)
        colorbar.set_label(label)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_ylim(0.0, DOMAIN_MAXIMUM)
        axis.set_zlim(0.0, DOMAIN_MAXIMUM)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.view_init(elev=25.0, azim=38.0)
        axis.set_title(label)
    figure.suptitle(
        f"Pan-Xu Figure 9-style density and pressure on symmetry planes, t={snapshot.time:g}",
        fontsize=15,
    )
    save_figure(figure, path, dpi)


def plot_schlieren(snapshot: common.Snapshot, path: Path, dpi: int) -> None:
    plane = snapshot.planes["xy"]
    density = plane.fields["density"]
    gradient_y, gradient_x = np.gradient(
        density, plane.vertical, plane.horizontal, edge_order=2
    )
    magnitude = np.hypot(gradient_x, gradient_y)
    scale = max(float(np.quantile(magnitude, 0.995)), np.finfo(float).eps)
    values = np.clip(magnitude / scale, 0.0, 1.0)
    figure, axis = plt.subplots(figsize=(7.8, 6.8), constrained_layout=True)
    image = axis.pcolormesh(
        plane.horizontal, plane.vertical, values, shading="auto",
        cmap="gray_r", vmin=0.0, vmax=1.0, rasterized=True,
    )
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, shrink=0.86)
    colorbar.set_label(r"normalized $|\nabla\rho|$")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_xlim(0.0, DOMAIN_MAXIMUM)
    axis.set_ylim(0.0, DOMAIN_MAXIMUM)
    axis.set_aspect("equal")
    axis.set_title(f"Density-gradient numerical schlieren on z=0, t={snapshot.time:g}")
    save_figure(figure, path, dpi)


def plot_shell_diagnostics(
    radial: np.ndarray, shock_proxy: float, path: Path, dpi: int
) -> None:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    panels = (
        (axes[0, 0], "density_mean", "density_std", r"Density $\rho$", "#0072B2"),
        (axes[0, 1], "pressure_mean", "pressure_std", r"Pressure $p$", "#D55E00"),
        (axes[1, 0], "radial_velocity_mean", "radial_velocity_std", r"Radial velocity $u_r$", "#009E73"),
    )
    for axis, mean_name, std_name, label, color in panels:
        mean = radial[mean_name][selected]
        std = radial[std_name][selected]
        axis.fill_between(
            radius, mean - std, mean + std,
            color=color, alpha=0.22, linewidth=0.0,
            label=r"shell mean $\pm1\sigma$",
        )
        axis.plot(radius, mean, color=color, linewidth=1.5)
        draw_reference_radii(axis, shock_proxy)
        axis.set_ylabel(label)
        axis.legend(frameon=False, fontsize=7.5)
    axes[1, 1].plot(
        radius, radial["alpha_mean"][selected], color="#7A5195",
        linewidth=1.5, label=r"mean $\alpha$",
    )
    second = axes[1, 1].twinx()
    second.semilogy(
        radius,
        np.maximum(radial["tangential_velocity_rms"][selected], 1.0e-14),
        color="#CA6702", linewidth=1.2, label=r"RMS $|u_t|$",
    )
    axes[1, 1].set_ylabel(r"Mean shock indicator $\alpha$")
    second.set_ylabel(r"Tangential-speed RMS $|u_t|$")
    draw_reference_radii(axes[1, 1], shock_proxy)
    for axis in axes.flat:
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_xlabel("Radius r")
    figure.suptitle(
        "Quadrature-weighted radial-shell diagnostics\n"
        "Finite-bin standard deviations include within-bin radial variation",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def plot_initial_final(
    initial: np.ndarray, final: np.ndarray, path: Path, dpi: int
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 4.6), constrained_layout=True)
    for axis, field, label in (
        (axes[0], "density_mean", r"Density $\rho$"),
        (axes[1], "pressure_mean", r"Pressure $p$"),
    ):
        for table, line_label, color, line_style in (
            (initial, "t=0", "#7A5195", ":"),
            (final, "t=1", "#0072B2", "-"),
        ):
            selected = shell_mask(table)
            axis.plot(
                table["r_weighted_mean"][selected], table[field][selected],
                color=color, linestyle=line_style, linewidth=1.55,
                label=line_label,
            )
        axis.axvline(THEORY_SHOCK_RADIUS, color="#555555", linestyle="--", linewidth=0.9)
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
        axis.legend(frameon=False)
    figure.suptitle("Pan-Xu Sedov spherical-shell evolution", fontsize=14)
    save_figure(figure, path, dpi)


def plot_flow_history(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    positive = history["similarity_radius_defined"] > 0.5
    axes[0, 0].plot(time, history["shock_radius_proxy"], label="shock proxy")
    axes[0, 0].plot(
        time[positive], history["sedov_similarity_radius"][positive], "--",
        label=r"$R=t^{2/5}$",
    )
    axes[0, 0].set_ylabel("Shock radius")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(
        time[positive],
        100.0 * history["shock_radius_proxy_relative_error"][positive],
        color="#D55E00",
    )
    axes[0, 1].set_ylabel("Shock-radius proxy error (%)")
    axes[1, 0].plot(time, history["minimum_density"], label=r"$\rho_{min}$")
    axes[1, 0].plot(time, history["maximum_density"], label=r"$\rho_{max}$")
    axes[1, 0].set_ylabel("Density extrema")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].plot(time, history["maximum_mach"], label=r"$M_{max}$")
    axes[1, 1].plot(time, history["maximum_velocity"], label=r"$|u|_{max}$")
    axes[1, 1].set_ylabel("Maximum flow scale")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Pan-Xu Sedov flow and similarity-law history", fontsize=15)
    save_figure(figure, path, dpi)


def plot_run_diagnostics(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    axes[0, 0].plot(time, history["alpha_mean"], label=r"mean $\alpha$")
    axes[0, 0].plot(time, history["alpha_max"], label=r"max $\alpha$")
    axes[0, 0].set_ylabel("Shock indicator")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].plot(time, 100.0 * history["troubled_fraction"], color="#CA6702")
    axes[0, 1].set_ylabel("Troubled elements (%)")
    axes[1, 0].plot(time, history["limited_elements"], label="limited")
    axes[1, 0].plot(time, history["pressure_limited_elements"], "--", label="pressure limited")
    axes[1, 0].plot(time, history["positivity_failed_elements"], ":", label="positivity failed")
    axes[1, 0].set_ylabel("Elements per reported stage")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].semilogy(
        time, np.maximum(history["tangential_velocity_rms"], 1.0e-16),
        label=r"RMS $|u_t|$",
    )
    axes[1, 1].semilogy(
        time, np.maximum(history["tangential_velocity_max"], 1.0e-16),
        label=r"max $|u_t|$",
    )
    axes[1, 1].set_ylabel("Tangential velocity")
    axes[1, 1].legend(frameon=False)
    for axis in axes.flat:
        axis.set_xlabel("Time")
    figure.suptitle("Shock-capturing and spherical-flow diagnostics", fontsize=15)
    save_figure(figure, path, dpi)


def plot_conservation(history: np.ndarray, path: Path, dpi: int) -> None:
    time = history["time"]
    mass_change = np.abs(history["mass_change"])
    energy_change = np.abs(history["energy_change"])
    floor = np.finfo(np.float64).eps
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)
    axes[0].semilogy(time, np.maximum(mass_change, floor), label="mass")
    axes[0].semilogy(time, np.maximum(energy_change, floor), label="energy")
    axes[0].set_ylabel("Absolute global-integral change")
    axes[0].legend(frameon=False)
    for field, label, color, style in (
        ("momentum_x_change", r"$\Delta P_x$", "#0072B2", "-"),
        ("momentum_y_change", r"$\Delta P_y$", "#D55E00", "--"),
        ("momentum_z_change", r"$\Delta P_z$", "#009E73", ":"),
    ):
        axes[1].plot(time, history[field], color=color, linestyle=style, label=label)
    axes[1].set_ylabel("Octant momentum change")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set_xlabel("Time")
    figure.suptitle(
        "Conservation and octant-symmetry history\n"
        "Momentum changes reflect pressure force on the three symmetry planes",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def axis_spread_metrics(
    profiles: dict[str, dict[str, np.ndarray]], field: str
) -> dict[str, float]:
    values = np.vstack([profile[field] for profile in profiles.values()])
    spread = np.max(values, axis=0) - np.min(values, axis=0)
    return {
        "maximum_three_axis_spread": float(np.max(np.abs(spread))),
        "rms_three_axis_spread": float(np.sqrt(np.mean(spread**2))),
    }


def plot_axis_symmetry(
    profiles: dict[str, dict[str, np.ndarray]], path: Path, dpi: int
) -> None:
    radius = next(iter(profiles.values()))["radius"]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
    for axis, field, label in (
        (axes[0], "density", r"Density-axis spread $\Delta\rho$"),
        (axes[1], "pressure", r"Pressure-axis spread $\Delta p$"),
    ):
        values = np.vstack([profile[field] for profile in profiles.values()])
        spread = np.max(values, axis=0) - np.min(values, axis=0)
        axis.semilogy(radius, np.maximum(np.abs(spread), 1.0e-16))
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(label)
    figure.suptitle("Coordinate-axis spherical-symmetry check", fontsize=14)
    save_figure(figure, path, dpi)


def plot_similarity_reference_comparison(
    radial: np.ndarray,
    reference: dict[str, np.ndarray | str | float],
    path: Path,
    dpi: int,
) -> None:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    curve = similarity_reference_curve(reference)
    figure, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), constrained_layout=True)
    panels = (
        ("density_mean", "density_exact", r"Density $\rho$", (0.0, 6.3)),
        ("pressure_mean", "pressure_exact", r"Pressure $p$", (0.0, 0.14)),
        (
            "radial_velocity_mean",
            "radial_velocity_exact",
            r"Radial velocity $u_r$",
            (0.0, 0.35),
        ),
    )
    for index, (numerical, exact, ylabel, limits) in enumerate(panels):
        axis = axes[index]
        axis.plot(
            curve["radius"],
            curve[exact],
            color="#111111",
            linewidth=1.7,
            label="Sedov similarity reference",
            zorder=3,
        )
        axis.plot(
            radius,
            radial[numerical][selected],
            color="#0072B2",
            linewidth=1.15,
            marker="o",
            markersize=2.3,
            markeredgewidth=0.0,
            label="DGSEM quadrature-weighted shell mean",
            zorder=4,
        )
        axis.axvline(
            THEORY_SHOCK_RADIUS,
            color="#777777",
            linestyle=":",
            linewidth=1.0,
            zorder=1,
        )
        axis.set_xlim(0.0, DOMAIN_MAXIMUM)
        axis.set_ylim(*limits)
        axis.set_xlabel("Radius r")
        axis.set_ylabel(ylabel)
        axis.grid(True, linewidth=0.45, alpha=0.28)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=False)
    figure.suptitle(
        "Pan-Xu Sedov comparison, t=1\n"
        "Ideal cold point-blast reference; numerical data use a finite hot cell",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def write_similarity_reference_csv(
    path: Path, reference_on_grid: dict[str, np.ndarray]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "radius",
        "density_exact",
        "pressure_exact",
        "radial_velocity_exact",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for values in zip(*(reference_on_grid[name] for name in fields)):
            writer.writerow(values)


def write_profile_csv(
    path: Path,
    radial: np.ndarray,
    profiles: dict[str, dict[str, np.ndarray]],
    reference_on_grid: dict[str, np.ndarray] | None = None,
) -> None:
    selected = shell_mask(radial)
    radius = radial["r_weighted_mean"][selected]
    names = list(profiles)
    header = [
        "radius", "density_shell_mean", "density_shell_std",
        "pressure_shell_mean", "pressure_shell_std",
        "radial_velocity_shell_mean", "radial_velocity_shell_std",
        "tangential_velocity_shell_rms", "alpha_shell_mean",
    ]
    for axis_name in ("x", "y", "z"):
        header.extend(
            [f"density_{axis_name}_axis", f"pressure_{axis_name}_axis",
             f"radial_velocity_{axis_name}_axis"]
        )
    if reference_on_grid is not None:
        header.extend(
            ["density_exact", "pressure_exact", "radial_velocity_exact"]
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, value in enumerate(radius):
            row = [
                value,
                radial["density_mean"][selected][index],
                radial["density_std"][selected][index],
                radial["pressure_mean"][selected][index],
                radial["pressure_std"][selected][index],
                radial["radial_velocity_mean"][selected][index],
                radial["radial_velocity_std"][selected][index],
                radial["tangential_velocity_rms"][selected][index],
                radial["alpha_mean"][selected][index],
            ]
            for name in names:
                profile = profiles[name]
                for field in ("density", "pressure", "radial_velocity"):
                    row.append(
                        float(
                            np.interp(
                                value, profile["radius"], profile[field]
                            )
                        )
                    )
            if reference_on_grid is not None:
                row.extend(
                    reference_on_grid[name][index]
                    for name in (
                        "density_exact",
                        "pressure_exact",
                        "radial_velocity_exact",
                    )
                )
            writer.writerow(row)


def maximum_with_radius(
    radial: np.ndarray, selected: np.ndarray, field: str
) -> dict[str, float]:
    values = radial[field][selected]
    radius = radial["r_weighted_mean"][selected]
    index = int(np.nanargmax(np.abs(values)))
    return {"value": float(values[index]), "radius": float(radius[index])}


def build_summary(
    snapshot: common.Snapshot,
    history_path: Path,
    radial_path: Path,
    history: np.ndarray,
    radial: np.ndarray,
    profiles: dict[str, dict[str, np.ndarray]],
    scatter: dict[str, np.ndarray],
    reference: dict[str, np.ndarray | str | float] | None = None,
    reference_on_grid: dict[str, np.ndarray] | None = None,
) -> dict:
    final = {name: float(history[name][-1]) for name in history.dtype.names or ()}
    selected = shell_mask(radial)
    total_elements = int(round(float(history["total_elements"][-1])))
    cells_per_direction = int(round(total_elements ** (1.0 / 3.0)))
    hot_cell_volume = (DOMAIN_MAXIMUM / cells_per_direction) ** 3
    hot_cell_pressure = (GAMMA - 1.0) * 0.106384 / hot_cell_volume
    comparison_note = (
        "The supplied t=1 ideal cold point-blast similarity data are interpolated "
        "onto this run's quadrature-weighted shell radii. The exact Rankine-Hugoniot "
        "left limit and ambient right state are imposed at r=1 so the discontinuity "
        "is not smoothed by interpolation."
        if reference is not None
        else (
            "No external complete Sedov similarity profile was supplied; only the "
            "theoretical shock radius and strong-shock jump are shown."
        )
    )
    summary = {
        "case": "Pan-Xu Section 4.4 3D Sedov MPI",
        "reference": {
            "article": (
                "Pan and Xu, An Arbitrary-Lagrangian-Eulerian High-Order "
                "Gas-Kinetic Scheme for Three-Dimensional Computations, "
                "Journal of Scientific Computing 88:8 (2021), Section 4.4"
            ),
            "url": REFERENCE_URL,
            "comparison_note": comparison_note,
            "similarity_data_csv": (
                str(reference["source_path"]) if reference is not None else None
            ),
        },
        "method_note": "Fixed-grid DGSEM result; the cited paper uses ALE HGKS.",
        "source_snapshot": str(snapshot.pvtu_path),
        "history_csv": str(history_path),
        "radial_csv": str(radial_path),
        "step": snapshot.step,
        "time": snapshot.time,
        "mpi_ranks": snapshot.mpi_ranks,
        "point_samples": snapshot.point_count,
        "visualization_cells": snapshot.cell_count,
        "scatter_samples": int(scatter["radius"].size),
        "bounds": snapshot.bounds,
        "configuration": {
            "mesh": [cells_per_direction] * 3,
            "polynomial_degree": 3,
            "gamma": GAMMA,
            "ambient_density": 1.0,
            "ambient_pressure": 1.0e-6,
            "octant_deposited_energy": 0.106384,
            "hot_cell_pressure": hot_cell_pressure,
            "domain": [[0.0, 1.2], [0.0, 1.2], [0.0, 1.2]],
        },
        "field_ranges": snapshot.field_ranges,
        "final_history_row": final,
        "theory_comparison": {
            "similarity_shock_radius": THEORY_SHOCK_RADIUS,
            "shock_radius_proxy": float(history["shock_radius_proxy"][-1]),
            "shock_radius_proxy_relative_error": float(
                history["shock_radius_proxy_relative_error"][-1]
            ),
            "ideal_strong_shock_density_ratio": STRONG_SHOCK_DENSITY,
            "numerical_maximum_density": float(history["maximum_density"][-1]),
            "maximum_density_fraction_of_strong_shock_value": float(
                history["maximum_density"][-1] / STRONG_SHOCK_DENSITY
            ),
        },
        "axis_symmetry": {
            field: axis_spread_metrics(profiles, field)
            for field in ("density", "pressure", "radial_velocity", "mach")
        },
        "finite_bin_shell_scatter": {
            "interpretation_note": (
                "Shell standard deviations combine angular anisotropy with radial "
                "variation inside each finite-width bin; they are not pure symmetry "
                "errors."
            ),
            "maximum_density_std": maximum_with_radius(radial, selected, "density_std"),
            "maximum_pressure_std": maximum_with_radius(radial, selected, "pressure_std"),
            "maximum_radial_velocity_std": maximum_with_radius(
                radial, selected, "radial_velocity_std"
            ),
            "maximum_tangential_velocity_rms": maximum_with_radius(
                radial, selected, "tangential_velocity_rms"
            ),
        },
        "conservation_note": (
            "Mass and energy remain effectively conserved. Equal nonzero positive-octant "
            "momentum components are expected from symmetry-plane pressure forces."
        ),
    }
    if reference_on_grid is not None:
        comparison = {}
        inside = reference_on_grid["radius"] < THEORY_SHOCK_RADIUS
        for numerical, exact, label in (
            ("density_mean", "density_exact", "density"),
            ("pressure_mean", "pressure_exact", "pressure"),
            (
                "radial_velocity_mean",
                "radial_velocity_exact",
                "radial_velocity",
            ),
        ):
            difference = (
                np.asarray(radial[numerical][selected], dtype=float)[inside]
                - reference_on_grid[exact][inside]
            )
            comparison[label] = {
                "mean_absolute_error_for_r_below_1": float(
                    np.mean(np.abs(difference))
                ),
                "root_mean_square_error_for_r_below_1": float(
                    np.sqrt(np.mean(difference**2))
                ),
            }
        summary["similarity_profile_comparison"] = comparison
    return summary


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 3D MPI Pan-Xu Sedov output following JSC 88:8 Section 4.4."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--output-tag", default="sedov_pan_xu_mpi_batch001")
    parser.add_argument(
        "--reference-csv",
        type=Path,
        help=(
            "CSV containing r_weighted_mean plus density_exact, pressure_exact, "
            "and radial_velocity_exact at t=1"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    common.configure_plot_style()
    input_dir = args.input_dir.expanduser().resolve()
    pvtu_path, history_path, initial_radial_path, final_radial_path = discover_job(
        input_dir
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else pvtu_path.parent.parent / "plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {pvtu_path}", flush=True)
    snapshot = common.aggregate_snapshot(pvtu_path)
    scatter = load_radial_scatter(pvtu_path)
    history = common.load_table(history_path)
    initial_radial = common.load_table(initial_radial_path)
    radial = common.load_table(final_radial_path)
    profiles = common.axis_profiles(snapshot)
    reference = None
    reference_on_grid = None
    if args.reference_csv is not None:
        reference_path = args.reference_csv.expanduser().resolve()
        reference = load_similarity_reference(reference_path)
        reference_on_grid = similarity_reference_on_radii(
            reference, radial["r_weighted_mean"][shell_mask(radial)]
        )
    shock_proxy = float(history["shock_radius_proxy"][-1])
    tag = args.output_tag
    outputs = {
        "paper_samples": output_dir / f"{tag}_paper_style_all_samples_density_pressure.png",
        "paper_axes": output_dir / f"{tag}_paper_style_axis_density_pressure.png",
        "center_overview": output_dir / f"{tag}_center_plane_overview.png",
        "density_plane": output_dir / f"{tag}_density_center_plane.png",
        "pressure_plane": output_dir / f"{tag}_pressure_center_plane.png",
        "orthogonal_density": output_dir / f"{tag}_orthogonal_density_slices.png",
        "three_dimensional": output_dir / f"{tag}_three_dimensional_density_pressure.png",
        "schlieren": output_dir / f"{tag}_density_gradient_schlieren.png",
        "shell_diagnostics": output_dir / f"{tag}_radial_shell_diagnostics.png",
        "initial_final": output_dir / f"{tag}_initial_final_shell_profiles.png",
        "flow_history": output_dir / f"{tag}_flow_history.png",
        "run_diagnostics": output_dir / f"{tag}_run_diagnostics.png",
        "conservation": output_dir / f"{tag}_conservation_history.png",
        "axis_symmetry": output_dir / f"{tag}_axis_symmetry_diagnostics.png",
        "profile_csv": output_dir / f"{tag}_radial_profile_comparison.csv",
        "summary": output_dir / f"{tag}_summary.json",
    }
    if reference is not None:
        outputs["similarity_comparison"] = (
            output_dir / f"{tag}_similarity_reference_comparison.png"
        )
        outputs["similarity_reference_csv"] = (
            output_dir / f"{tag}_similarity_reference.csv"
        )

    plot_all_samples(scatter, radial, shock_proxy, outputs["paper_samples"], args.dpi)
    plot_paper_axis_profiles(
        snapshot, profiles, radial, shock_proxy, outputs["paper_axes"], args.dpi
    )
    plot_center_overview(snapshot, outputs["center_overview"], args.dpi)
    plot_single_plane_field(
        snapshot, "density", r"Density $\rho$", "viridis",
        outputs["density_plane"], args.dpi,
    )
    plot_single_plane_field(
        snapshot, "pressure", r"Pressure $p$", "magma",
        outputs["pressure_plane"], args.dpi,
    )
    plot_orthogonal_density(snapshot, outputs["orthogonal_density"], args.dpi)
    plot_three_dimensional_fields(snapshot, outputs["three_dimensional"], args.dpi)
    plot_schlieren(snapshot, outputs["schlieren"], args.dpi)
    plot_shell_diagnostics(radial, shock_proxy, outputs["shell_diagnostics"], args.dpi)
    plot_initial_final(initial_radial, radial, outputs["initial_final"], args.dpi)
    plot_flow_history(history, outputs["flow_history"], args.dpi)
    plot_run_diagnostics(history, outputs["run_diagnostics"], args.dpi)
    plot_conservation(history, outputs["conservation"], args.dpi)
    plot_axis_symmetry(profiles, outputs["axis_symmetry"], args.dpi)
    write_profile_csv(
        outputs["profile_csv"], radial, profiles, reference_on_grid
    )
    if reference is not None and reference_on_grid is not None:
        plot_similarity_reference_comparison(
            radial, reference, outputs["similarity_comparison"], args.dpi
        )
        write_similarity_reference_csv(
            outputs["similarity_reference_csv"], reference_on_grid
        )

    summary = build_summary(
        snapshot,
        history_path,
        final_radial_path,
        history,
        radial,
        profiles,
        scatter,
        reference,
        reference_on_grid,
    )
    summary["generated_files"] = [str(path) for path in outputs.values()]
    outputs["summary"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} files to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
