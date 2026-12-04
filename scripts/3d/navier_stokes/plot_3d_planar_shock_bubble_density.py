#!/usr/bin/env python3
"""Density and pressure-front diagnostics for saved 3D shock/bubble slices.

Reuse the established manifest/CSV readers. Only PNG figures are generated.
Pressure-level crossings are observational candidates, not a stability test.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_3d_planar_shock_bubble_mpi import (
    MANIFEST, MM, US, PLANE_NAMES, Plane, Snapshot, configure_plot_style,
    helium_contour, load_metadata, read_plane, save_figure,
)

FIELDS = ("density", "pressure_theta", "X_He")
PLANES = ("xy", "xz", "rotated30")


def pressure_front(plane: Plane, nominal: float, level: float, radius: float):
    """Rightmost high-to-low pressure-level crossing within nominal ±2Rb.

    Linear localization between adjacent supplied slice samples; no spline.
    During refraction this may change wave branches or lie inside helium.
    """
    p = plane.values["pressure_theta"]
    crossing = ((p[:, :-1] >= level) & (p[:, 1:] < level)
                & (plane.x[:-1][None, :] >= nominal - 2 * radius)
                & (plane.x[1:][None, :] <= nominal + 2 * radius))
    index = np.max(np.where(crossing, np.arange(len(plane.x) - 1)[None, :], -1), axis=1)
    valid = index >= 0
    rows = np.flatnonzero(valid); cols = index[valid]
    fraction = (level - p[rows, cols]) / (p[rows, cols + 1] - p[rows, cols])
    front = np.full(len(plane.r), np.nan); composition = front.copy()
    front[valid] = plane.x[cols] + fraction * (plane.x[cols + 1] - plane.x[cols])
    xhe = plane.values["X_He"]
    composition[valid] = xhe[rows, cols] + fraction * (xhe[rows, cols + 1] - xhe[rows, cols])
    return front, composition, crossing.sum(axis=1)


def outer_band(plane: Plane, radius: float):
    mask = (np.abs(plane.r) >= 2.5 * radius) & (np.abs(plane.r) <= 3.5 * radius)
    if not mask.any():
        raise ValueError("Slice does not resolve the requested outer comparison band")
    if np.max(plane.values["X_He"][mask]) >= .01:
        raise ValueError("Outer density comparison band contains appreciable helium")
    return mask


def draw(ax, sample, plane, nominal, quantity, norm, cmap, level, *, moving=False,
         values=None, marker=True):
    offset = nominal if moving else 0.
    x = (plane.x - offset) * MM
    r = plane.r * MM
    image = plane.values[quantity] if values is None else values
    artist = ax.pcolormesh(x, r, image, shading="nearest", norm=norm, cmap=cmap)
    helium_contour(ax, Plane(plane.x - offset, plane.r, plane.values), 1 / MM)
    if marker:
        p = plane.values["pressure_theta"]
        if p.min() < level < p.max():
            ax.contour(x, r, p, [level], colors="#ff3366", linewidths=.9)
        ax.axvline((nominal - offset) * MM, color="#202832", ls="--", lw=.75)
    ax.set(aspect="equal", title=sample.label)
    ax.grid(False)
    return artist


def density_series(samples, mesh, nominal, limits, output, dpi, plane_name):
    rows = (len(samples) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3.25 * rows + .8), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, sample in zip(axes.flat, samples):
        plane = sample.planes[plane_name]
        image = draw(ax, sample, plane, nominal[sample.stem], "density", limits, "viridis", 0, marker=False)
        ax.set(xlim=(mesh.lower[0] * MM, mesh.upper[0] * MM), ylim=(-mesh.radius * 4 * MM, mesh.radius * 4 * MM))
    for ax in axes.flat[len(samples):]: ax.set_visible(False)
    for ax in axes[-1]: ax.set_xlabel("x [mm]")
    for ax in axes[:, 0]: ax.set_ylabel("Transverse coordinate [mm]")
    fig.colorbar(image, ax=axes, label="Density [kg/m³]", shrink=.9)
    fig.suptitle(f"Density evolution · {PLANE_NAMES[plane_name]} · shared colour scale\n"
                 "White outlined contour: XHe = 0.5; actual saved slice samples", fontsize=13)
    save_figure(fig, output / f"01_density_full_{plane_name}.png", dpi)


def closeups(samples, mesh, nominal, level, density_norm, pressure_norm, output, dpi):
    # Keep up to five early snapshots and the final frame, with no repeated final.
    frames = samples[1:-1][:5] + [samples[-1]]
    residuals = {}
    for sample in frames:
        plane = sample.planes["xy"]
        background = plane.values["density"][outer_band(plane, mesh.radius)].mean(axis=0)
        residuals[sample.stem] = np.ma.masked_where(
            plane.values["X_He"] >= .01, plane.values["density"] - background[None, :])
    maximum = max(float(np.max(np.abs(v.compressed()))) for v in residuals.values())
    specs = [
        ("density", density_norm, "viridis", "Density [kg/m³]", "02_density_shock_frame_xy.png", False, "neither"),
        ("pressure_theta", pressure_norm, "magma", "Pressure pθ [Pa]", "03_pressure_shock_frame_xy.png", False, "neither"),
        ("density", Normalize(-maximum, maximum), "RdBu_r", "Air-region density minus outer-band mean [kg/m³]", "04_air_density_difference_xy.png", True, "neither"),
        ("density", Normalize(-.15, .15), "RdBu_r", "Air-region density minus outer-band mean [kg/m³]", "05_air_density_difference_contrast_xy.png", True, "both"),
    ]
    for quantity, norm, cmap, label, filename, residual, extend in specs:
        rows = (len(frames) + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(12.4, 4.0 * rows + .8), sharex=True, sharey=True,
                                 squeeze=False, layout="constrained")
        colourmap = plt.get_cmap(cmap).copy(); colourmap.set_bad("#e4e7e9")
        for ax, sample in zip(axes.flat, frames):
            plane = sample.planes["xy"]
            image = draw(ax, sample, plane, nominal[sample.stem], quantity, norm, colourmap, level,
                         moving=True, values=residuals[sample.stem] if residual else None)
            ax.set(xlim=(-4 * mesh.radius * MM, 2 * mesh.radius * MM), ylim=(-2 * mesh.radius * MM, 2 * mesh.radius * MM))
        for ax in axes.flat[len(frames):]: ax.set_visible(False)
        for ax in axes[-1]: ax.set_xlabel("ξ = x − xincident(t) [mm]")
        for ax in axes[:, 0]: ax.set_ylabel("y [mm]")
        fig.colorbar(image, ax=axes, label=label, extend=extend, shrink=.9)
        fig.legend(handles=[Line2D([], [], color="#ff3366", label=f"pθ = {level / 1000:.1f} kPa"),
                            Line2D([], [], color="#202832", ls="--", label="Undisturbed incident-shock position")],
                   loc="outside lower center", ncol=2, fontsize=9)
        note = ("Outer band: 2.5Rb ≤ |y| ≤ 3.5Rb; XHe ≥ 0.01 masked grey; empirical same-frame reference"
                if residual else "White outlined contour: XHe = 0.5; common incident-shock-frame window")
        fig.suptitle(f"{'Air-region density variation' if residual else label} · center xy plane\n{note}", fontsize=12)
        save_figure(fig, output / filename, dpi)
    return frames


def final_planes(sample, mesh, nominal, level, density_norm, pressure_norm, output, dpi):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True, layout="constrained")
    for col, name in enumerate(PLANES):
        plane = sample.planes[name]
        for row, (quantity, norm, cmap) in enumerate([
                ("density", density_norm, "viridis"), ("pressure_theta", pressure_norm, "magma")]):
            image = draw(axes[row, col], sample, plane, nominal, quantity, norm, cmap, level, moving=True)
            axes[row, col].set(xlim=(-4 * mesh.radius * MM, 2 * mesh.radius * MM), ylim=(-2 * mesh.radius * MM, 2 * mesh.radius * MM))
            if row == 0: axes[row, col].set_title(PLANE_NAMES[name])
            if row == 1: axes[row, col].set_xlabel("ξ = x − xincident(t) [mm]")
        if col == 2:
            for row, (quantity, norm, cmap, label) in enumerate([
                    ("density", density_norm, "viridis", "Density [kg/m³]"),
                    ("pressure_theta", pressure_norm, "magma", "Pressure pθ [Pa]")]):
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[row], label=label, shrink=.8)
    for ax in axes[:, 0]: ax.set_ylabel("Transverse coordinate [mm]")
    fig.suptitle(f"Final density and pressure across three planes · {sample.label}\n"
                 "White: XHe = 0.5; red: pressure level; dashed: undisturbed incident position", fontsize=13)
    save_figure(fig, output / "06_final_density_pressure_three_planes.png", dpi)


def final_density(sample, mesh, nominal, level, norm, output, dpi):
    for zoom, filename in [(False, "09_density_final_xy.png"), (True, "10_density_final_xy_zoom.png")]:
        fig, ax = plt.subplots(figsize=(12.5, 7), layout="constrained")
        image = draw(ax, sample, sample.planes["xy"], nominal, "density", norm, "viridis", level)
        if zoom:
            ax.set(xlim=((nominal - 4 * mesh.radius) * MM, (nominal + 2 * mesh.radius) * MM),
                   ylim=(-2 * mesh.radius * MM, 2 * mesh.radius * MM))
        ax.set(xlabel="x [mm]", ylabel="y [mm]")
        fig.colorbar(image, ax=ax, label="Density [kg/m³]", shrink=.85)
        ax.set_title(f"Final density · center xy plane · {sample.label}" + (" · local view" if zoom else ""), fontsize=13)
        fig.supxlabel(f"White: XHe = 0.5; red: pθ = {level / 1000:.1f} kPa; dashed: nominal undisturbed incident position", fontsize=10)
        save_figure(fig, output / filename, dpi)


def front_plots(samples, frames, mesh, fronts, records, output, dpi):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), sharex=True, sharey=True, layout="constrained")
    colours = plt.get_cmap("viridis")(np.linspace(.05, .95, len(frames)))
    for ax, name in zip(axes, PLANES):
        for sample, colour in zip(frames, colours):
            plane = sample.planes[name]; front, baseline, _ = fronts[(sample.stem, name)]
            ax.plot(plane.r * MM, (front - baseline) * MM, color=colour, label=f"τ={sample.tau:g}")
        dx = np.median(np.diff(plane.x)) * MM
        ax.axhspan(-dx, dx, color="grey", alpha=.13)
        ax.axhline(0, color="black", lw=.6)
        ax.set(xlim=(-2 * mesh.radius * MM, 2 * mesh.radius * MM), xlabel="Transverse coordinate [mm]", title=PLANE_NAMES[name])
    axes[0].set_ylabel("Pressure-level x minus outer-band median [mm]")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Pressure-level front shape · rightmost high-to-low crossing in xincident ±2Rb\n"
                 "Grey band: ±one slice sample spacing, not an error bound; candidate may change branches", fontsize=12)
    save_figure(fig, output / "07_pressure_level_front_shape.png", dpi)

    data = pd.DataFrame(records)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 8), sharex=True, layout="constrained")
    for name in PLANES:
        selected = data[data.plane == name]
        axes[0].plot(selected.time_us, selected.center_minus_outer_mm, ".-", label=name)
        axes[1].plot(selected.time_us, selected.central_range_mm, ".-", label=name)
    axes[0].set_ylabel("Central pressure-level displacement [mm]"); axes[0].axhline(0, color="black", lw=.6)
    axes[1].set_ylabel("Pressure-level range for |r| ≤1.5Rb [mm]")
    axes[1].set_xlabel("Physical time [μs]")
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.suptitle("Pressure-level deformation at saved times\nObservational candidates; deformation alone does not establish instability", fontsize=12)
    save_figure(fig, output / "08_pressure_level_deformation_history.png", dpi)
    data.to_csv(output / "pressure_level_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    if args.dpi <= 0: parser.error("--dpi must be positive")
    manifests = list(args.input_dir.rglob(MANIFEST))
    if len(manifests) != 1: parser.error("Expected exactly one snapshot manifest")
    run = manifests[0].parent; output = args.output_dir or args.input_dir / "plots/density_wave_diagnostics"
    output.mkdir(parents=True, exist_ok=True); configure_plot_style()
    mesh, history, manifest, parameters = load_metadata(run)
    speed = float(re.search(r"speed=([\d.eE+-]+)", parameters["Shock"])[1])
    p0 = float(parameters["Initial p/T"].split()[0])
    p2 = float(re.search(r"p=([\d.eE+-]+)", parameters["Postshock air"])[1]); level = .5 * (p0 + p2)
    samples = []; nominal = {}; fronts = {}; records = []
    for row in manifest.itertuples(index=False):
        sample = Snapshot(row.stem, row.time, row.tau); samples.append(sample)
        nominal[sample.stem] = mesh.shock_x + speed * sample.time
        for name in PLANES:
            plane = read_plane(run / f"{sample.stem}_{name}.csv", sample, FIELDS); sample.planes[name] = plane
            front, composition, count = pressure_front(plane, nominal[sample.stem], level, mesh.radius)
            band = outer_band(plane, mesh.radius); valid = np.isfinite(front)
            if not np.any(band & valid): raise ValueError("No valid outer-band pressure crossings")
            baseline = float(np.nanmedian(front[band])); center = np.argmin(abs(plane.r))
            near = valid & (abs(plane.r) <= 1.5 * mesh.radius)
            fronts[(sample.stem, name)] = (front, baseline, composition)
            records.append(dict(stem=sample.stem, plane=name, time_us=sample.time * US, tau=sample.tau,
                pressure_level_Pa=level, nominal_incident_x_mm=nominal[sample.stem] * MM,
                outer_median_x_mm=baseline * MM, center_x_mm=front[center] * MM,
                center_minus_outer_mm=(front[center] - baseline) * MM,
                central_range_mm=float(np.ptp(front[near]) * MM) if near.any() else np.nan,
                XHe_at_central_crossing=composition[center], missing_rows=int((~valid).sum()),
                rows_with_multiple_crossings=int((count > 1).sum()), slice_dx_mm=float(np.median(np.diff(plane.x)) * MM)))
        print(f"Loaded actual slices: {sample.stem}, tau={sample.tau:g}", flush=True)
    densities = [p.values["density"] for s in samples for p in s.planes.values()]
    pressures = [p.values["pressure_theta"] for s in samples for p in s.planes.values()]
    density_norm = Normalize(min(v.min() for v in densities), max(v.max() for v in densities))
    pressure_norm = Normalize(min(v.min() for v in pressures), max(v.max() for v in pressures))
    for name in PLANES: density_series(samples, mesh, nominal, density_norm, output, args.dpi, name)
    frames = closeups(samples, mesh, nominal, level, density_norm, pressure_norm, output, args.dpi)
    final_planes(samples[-1], mesh, nominal[samples[-1].stem], level, density_norm, pressure_norm, output, args.dpi)
    final_density(samples[-1], mesh, nominal[samples[-1].stem], level, density_norm, output, args.dpi)
    front_plots(samples, frames, mesh, fronts, records, output, args.dpi)
    summary = dict(source=str(run.resolve()), degree=int(history.iloc[0].degree), mesh=mesh.counts.tolist(),
        dg_cell_width_mm=(mesh.width * MM).tolist(), initial_cells_across_bubble=float(2 * mesh.radius / mesh.width[0]),
        actual_times_us=[s.time * US for s in samples], actual_taus=[s.tau for s in samples],
        incident_speed_m_s=speed, initial_incident_x_mm=mesh.shock_x * MM, pressure_level_Pa=level,
        density_colour_limits_kg_m3=[density_norm.vmin, density_norm.vmax],
        transverse_reference_band_Rb=[2.5, 3.5], air_mask_XHe_threshold=.01,
        note="Pressure-level crossings are sampled candidates, not a unique shock tracker or a stability/convergence test.")
    (output / "density_diagnostics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__": main()
