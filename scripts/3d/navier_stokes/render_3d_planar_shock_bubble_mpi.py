#!/usr/bin/env python3
"""Render helium and density-gradient fields together from native MPI VTUs.

Blue encodes helium partial density. Orange encodes the density-gradient
magnitude weighted by (1 - X_He)^2 to reduce overlap with the blue field.
Both channels use the same transfer functions for all saved times. Rays
interpolate within each Cartesian DG element and retain separate face traces.

Use --movie-frames to export one 1080p volume-and-slice frame per saved state.
On macOS, encode these frames with encode_held_png_movie.swift.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from plot_3d_planar_shock_bubble_mpi import (
    MANIFEST, Mesh, Snapshot, draw_figure7_slice, load_metadata, native_shards, read_plane, save_figure,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import map_coordinates


TIMES = (1.4, 5.2, 9.9, 15.0)
BLUE = np.array([0.30, 0.62, 0.98], dtype=np.float32)
ORANGE = np.array([0.98, 0.46, 0.17], dtype=np.float32)
DARK = "#05070b"
LIGHT = "#eef4fe"
MUTED = "#a5b8cf"


@dataclass
class View:
    extent: tuple[float, float, float, float]
    outline: np.ndarray
    edges: list[tuple[int, int]]
    ray_origins: np.ndarray
    direction: np.ndarray
    entry: np.ndarray
    depth: np.ndarray


def read_channels(path: Path, sample: Snapshot, mesh: Mesh, ranks: int) -> tuple[np.ndarray, np.ndarray]:
    nx, ny, nz = mesh.counts
    n = len(mesh.nodes)
    shape = (nz, ny, nx, n, n, n)
    seen = np.zeros(shape[:3], dtype=np.int16)
    helium = np.empty(shape, dtype=np.float32)
    wave = np.empty(shape, dtype=np.float32)
    requested = {"rho_helium", "density_gradient_magnitude", "X_He"}
    for (ex, ey, ez), fields in native_shards(path, sample, mesh, ranks, requested):
        np.add.at(seen, (ez, ey, ex), 1)
        helium[ez, ey, ex] = fields["rho_helium"].reshape(-1, n, n, n)
        air_weight = (1 - np.clip(fields["X_He"], 0, 1)) ** 2
        wave[ez, ey, ex] = (air_weight * fields["density_gradient_magnitude"]).reshape(-1, n, n, n)
    if not (seen == 1).all():
        raise ValueError(f"Missing or duplicate mesh elements: {path}")
    # Interleave each element index with its local node index. Both endpoints
    # remain in this packed array so the sampler can choose either DG trace.
    return tuple(values.transpose(0, 3, 1, 4, 2, 5).reshape(nz * n, ny * n, nx * n)
                 for values in (helium, wave))


def make_view(mesh: Mesh, pixels: int, downstream: float, transverse: float) -> View:
    center = mesh.center / mesh.radius
    lower = np.maximum(mesh.lower / mesh.radius, center - [2.7, transverse, transverse])
    upper = np.minimum(mesh.upper / mesh.radius, center + [downstream, transverse, transverse])
    direction = np.array([0.26, 0.96, -0.13])
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    corners = np.array(list(product(*zip(lower, upper))))
    outline = np.column_stack((corners @ right, corners @ up))
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
             if np.count_nonzero(corners[a] != corners[b]) == 1]
    low, high = outline.min(axis=0), outline.max(axis=0)
    margin = 0.048 * (high - low).max()
    low -= margin
    high += margin
    height = max(1, round(pixels * (high[1] - low[1]) / (high[0] - low[0])))
    u, v = np.meshgrid(np.linspace(low[0], high[0], pixels, dtype=np.float32),
                       np.linspace(low[1], high[1], height, dtype=np.float32))
    origins = u[..., None] * right.astype(np.float32) + v[..., None] * up.astype(np.float32)
    first = (lower - origins) / direction
    second = (upper - origins) / direction
    entry = np.maximum.reduce(np.minimum(first, second), axis=-1).astype(np.float32)
    exit_ = np.minimum.reduce(np.maximum(first, second), axis=-1).astype(np.float32)
    return View((low[0], high[0], low[1], high[1]), outline, edges, origins, direction.astype(np.float32),
                entry, np.maximum(exit_ - entry, 0))


def element_coordinates(positions: np.ndarray, mesh: Mesh) -> np.ndarray:
    scaled = (positions - mesh.lower / mesh.radius) / (mesh.width / mesh.radius)
    cells = np.clip(np.floor(scaled), 0, mesh.counts - 1)
    local = scaled - cells
    n = len(mesh.nodes)
    offsets = [np.interp(local[:, i], mesh.nodes, np.arange(n)) for i in (2, 1, 0)]
    return (n * cells[:, ::-1].T + offsets).astype(np.float32)


def raycast(channels, mesh: Mesh, view: View, samples: int, *, orange_gain: float = 4.4) -> tuple[np.ndarray, np.ndarray]:
    helium, wave = channels
    color = np.zeros((*view.depth.shape, 3), dtype=np.float32)
    transmittance = np.ones(view.depth.shape, dtype=np.float32)
    valid = view.depth > 0
    steps = view.depth / samples
    for i in range(samples):
        active = valid & (transmittance > 0.006)
        if not active.any():
            break
        distance = view.entry[active] + (i + 0.5) * steps[active]
        positions = view.ray_origins[active] + distance[:, None] * view.direction
        coordinates = element_coordinates(positions, mesh)
        he = map_coordinates(helium, coordinates, order=1, prefilter=False)
        grad = map_coordinates(wave, coordinates, order=1, prefilter=False)
        blue = 1.15 * np.clip(he / 0.20, 0, 1) ** 1.20
        orange = orange_gain * np.clip((grad - 48) / 172, 0, 1) ** 1.50
        extinction = blue + orange
        opacity = -np.expm1(-steps[active] * extinction)
        weight = transmittance[active] * opacity / np.maximum(extinction, np.finfo(np.float32).tiny)
        color[active] += (weight * blue)[:, None] * BLUE + (weight * orange)[:, None] * ORANGE
        transmittance[active] *= 1 - opacity
    return color, transmittance


def draw(ax, rendering, view, background, *, frame=False):
    color, transmittance = rendering
    rgb = color + transmittance[..., None] * background
    ax.imshow(np.clip(rgb, 0, 1), origin="lower", extent=view.extent, interpolation="bilinear")
    if frame:
        for a, b in view.edges:
            line = view.outline[[a, b]]
            ax.plot(line[:, 0], line[:, 1], color="#455b73", lw=0.45, alpha=0.24)
    ax.set_axis_off()


def legend(fig, *, dark=False, anchor=(0.5, 0.026)):
    handles = [Patch(color=BLUE, label=r"Helium partial density $\rho_{\mathrm{He}}$"),
               Patch(color=ORANGE, label=r"Weighted density gradient $(1-X_{\mathrm{He}})^2|\nabla\rho|$")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=anchor, ncols=2, frameon=False,
               labelcolor="#e5ebf5" if dark else "#334252", fontsize=10, columnspacing=2.2)


def plot_closeup(rendering, view, sample, output, dpi):
    fig, ax = plt.subplots(figsize=(11.0, 7.0), facecolor="white")
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.09, top=0.88)
    draw(ax, rendering, view, np.ones(3, dtype=np.float32), frame=True)
    fig.text(0.065, 0.942, "PLANAR SHOCK  /  HELIUM BUBBLE", fontsize=16, color="#182f46", weight="semibold")
    fig.text(0.065, 0.905, f"Early interaction   ·   {sample.label}   ·   Shock propagates toward +x",
             fontsize=11, color="#435870")
    legend(fig)
    save_figure(fig, output / "19_shock_bubble_3d_closeup.png", dpi)


def plot_sequence(renderings, view, samples, output, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), facecolor=DARK)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.87, bottom=0.09, wspace=0.055, hspace=0.13)
    background = np.array([5, 7, 11], dtype=np.float32) / 255
    for ax, rendering, sample in zip(axes.flat, renderings, samples):
        draw(ax, rendering, view, background)
        ax.set_title(sample.label, color="#c7d6e9", fontsize=11, pad=1)
    fig.text(0.06, 0.947, "SHOCK–BUBBLE INTERACTION", color="#f0f5fe", fontsize=18, weight="semibold")
    fig.text(0.06, 0.914, "3D volume rendering   ·   Fixed view and transfer functions   ·   Shock propagates toward +x",
             color="#a9bcd4", fontsize=10.5)
    legend(fig, dark=True)
    # The shared figure helper closes the figure and creates the output folder.
    with plt.rc_context({"savefig.facecolor": DARK}):
        save_figure(fig, output / "20_shock_bubble_3d_evolution.png", dpi)


def plot_movie_frame(rendering, view, plane, mesh, sample, center_x, taus, index, output):
    fig = plt.figure(figsize=(16, 9), facecolor=DARK)
    fig.text(0.042, 0.931, "PLANAR SHOCK  /  HELIUM BUBBLE", fontsize=23, weight="semibold", color=LIGHT)
    grid = " × ".join(str(n) for n in mesh.counts)
    fig.text(0.042, 0.890, f"DGSEM  ·  {grid} elements  ·  Shock propagates toward +x", fontsize=11, color=MUTED)
    fig.text(0.957, 0.932, sample.label, ha="right", fontsize=18, color=LIGHT)
    fig.text(0.957, 0.891, f"SAVED STATE  {index + 1:02d} / {len(taus):02d}", ha="right", fontsize=10, color=MUTED)
    fig.add_artist(plt.Line2D([0.042, 0.957], [0.859, 0.859], transform=fig.transFigure, color="#304053", lw=0.8))

    volume_ax = fig.add_axes([0.040, 0.261, 0.502, 0.519])
    draw(volume_ax, rendering, view, np.array(to_rgb(DARK)), frame=True)
    fig.text(0.042, 0.804, "3D VOLUME   /   FIXED CAMERA", fontsize=11, weight="semibold", color=LIGHT)
    legend(fig, dark=True, anchor=(0.287, 0.243))

    cut_ax = fig.add_axes([0.590, 0.310, 0.367, 0.467], facecolor=DARK)
    rho, omega = draw_figure7_slice(cut_ax, plane, mesh, omega_norm=Normalize(-0.5, 0.5))
    domain_start, domain_end = mesh.lower[0] / mesh.radius, mesh.upper[0] / mesh.radius
    width = min(8.6, domain_end - domain_start)
    start = np.clip(center_x / mesh.radius - 3.0, domain_start, domain_end - width)
    radial = min(2.6, plane.r[-1] / mesh.radius, -plane.r[0] / mesh.radius)
    cut_ax.set(xlim=(start, start + width), ylim=(-radial, radial), xlabel=r"$x/R_b$", ylabel=r"$r/R_b$")
    cut_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    cut_ax.set_yticks(np.arange(-int(radial), int(radial) + 1))
    cut_ax.tick_params(colors=MUTED, labelsize=10, length=3)
    cut_ax.xaxis.label.set_color(MUTED)
    cut_ax.yaxis.label.set_color(MUTED)
    for spine in cut_ax.spines.values():
        spine.set_color("#51647a")
    fig.text(0.590, 0.804, "30° AXIAL CUT   /   WINDOW FOLLOWS THE BUBBLE", fontsize=11, weight="semibold", color=LIGHT)
    for mappable, x, ticks, label in (
        (omega, 0.600, (-0.5, 0, 0.5), r"Upper  ·  $\omega_n$ [$10^5$ s$^{-1}$]"),
        (rho, 0.798, (0.17, 1.5, 2.9), r"Lower  ·  $\rho$ [kg/m³]"),
    ):
        cax = fig.add_axes([x, 0.251, 0.147, 0.018])
        bar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", ticks=ticks)
        bar.ax.tick_params(colors=MUTED, labelsize=9, length=2)
        bar.outline.set_edgecolor("#51647a")
        bar.set_label(label, color=LIGHT, fontsize=10, labelpad=3)
    fig.text(0.773, 0.180, r"White outline · $X_{\mathrm{He}}=0.5$", ha="center", color=MUTED, fontsize=9.5)

    time_ax = fig.add_axes([0.047, 0.095, 0.906, 0.044], facecolor=DARK)
    time_ax.plot([taus[0], taus[-1]], [0, 0], color="#3a4e67", lw=1.4)
    time_ax.plot([taus[0], sample.tau], [0, 0], color="#72b9fb", lw=1.5)
    time_ax.scatter(taus, np.zeros(len(taus)), s=16, color="#91a8c3", zorder=3)
    time_ax.scatter([sample.tau], [0], s=58, color="#72b9fb", edgecolor=LIGHT, lw=0.9, zorder=4)
    time_ax.axvline(0, ymin=0.21, ymax=0.79, color="#8196af", lw=0.8, ls="--")
    span = taus[-1] - taus[0]
    time_ax.set(xlim=(taus[0] - 0.003 * span, taus[-1] + 0.003 * span), ylim=(-1, 1))
    time_ax.set_axis_off()
    fig.text(0.042, 0.063, r"SAVED SIMULATION STATES   ·   dashed mark: nominal impact ($\tau=0$)", fontsize=10, color=MUTED)
    fig.text(0.957, 0.063, r"Position along timeline is proportional to $\tau$", ha="right", fontsize=10, color=MUTED)
    with plt.rc_context({"savefig.facecolor": DARK, "savefig.bbox": None}):
        save_figure(fig, output, 120)


def render_movie_frames(directory, output, mesh, history, manifest, pixels, ray_samples):
    saved = manifest.loc[(manifest.vtk_written != 0) & (manifest.slices_written != 0)]
    if len(saved) != len(manifest) or len(saved) < 2:
        raise ValueError("The movie requires both VTK and rotated30 CSV data for every saved state")
    diagnostics = history.loc[history.snapshot_index >= 0].set_index("snapshot_index")
    view = make_view(mesh, pixels, downstream=11.8, transverse=2.65)
    taus = saved.tau.to_numpy()
    for i, row in enumerate(saved.itertuples(index=False)):
        sample = Snapshot(row.stem, row.time, row.tau)
        diagnostic = diagnostics.loc[row.index]
        ranks = int(diagnostic.mpi_ranks)
        channels = read_channels(directory / f"{sample.stem}.pvtu", sample, mesh, ranks)
        plane = read_plane(directory / f"{sample.stem}_rotated30.csv", sample, ("density", "vorticity_normal", "X_He"))
        print(f"Rendering saved state {i + 1}/{len(taus)}, tau={sample.tau:g}, from {ranks} MPI pieces", flush=True)
        rendered = raycast(channels, mesh, view, ray_samples, orange_gain=2.55)
        plot_movie_frame(rendered, view, plane, mesh, sample, diagnostic.helium_center_x, taus, i,
                         output / f"frame_{i:04d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to INPUT_DIR/plots")
    parser.add_argument("--pixels", type=int, default=750, help="Horizontal ray count per panel")
    parser.add_argument("--samples", type=int, default=190, help="Samples per ray")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--movie-frames", action="store_true", help="Render the synchronized movie's 1080p PNG frames")
    args = parser.parse_args()
    if min(args.pixels, args.samples, args.dpi) <= 0:
        parser.error("--pixels, --samples and --dpi must be positive")
    manifests = sorted(args.input_dir.rglob(MANIFEST))
    if len(manifests) != 1:
        parser.error(f"Expected one {MANIFEST} below {args.input_dir}; found {len(manifests)}")
    directory = manifests[0].parent
    mesh, history, manifest, parameters = load_metadata(directory)
    if "compression=none; subcells=0" not in parameters.get("VTK", ""):
        parser.error("Volume rendering requires uncompressed native-LGL VTU data")
    output = args.output_dir or args.input_dir / "plots"
    if args.movie_frames:
        render_movie_frames(directory, output, mesh, history, manifest, args.pixels, args.samples)
        return
    ranks = int(history.iloc[0].mpi_ranks)
    overview = make_view(mesh, args.pixels, downstream=6.05, transverse=2.4)
    closeup = make_view(mesh, round(1.25 * args.pixels), downstream=2.4, transverse=2.0)
    samples, renderings = [], []
    for tau in TIMES:
        selected = manifest.loc[(manifest.vtk_written != 0) & np.isclose(manifest.tau, tau, rtol=0, atol=1e-9)]
        if len(selected) != 1:
            raise ValueError(f"Expected one 3D snapshot at tau={tau:g}")
        row = selected.iloc[0]
        sample = Snapshot(row.stem, row.time, row.tau)
        channels = read_channels(directory / f"{sample.stem}.pvtu", sample, mesh, ranks)
        print(f"Rendering tau={tau:g} from {ranks} native MPI pieces", flush=True)
        if not samples:
            plot_closeup(raycast(channels, mesh, closeup, args.samples), closeup, sample, output, args.dpi)
        renderings.append(raycast(channels, mesh, overview, args.samples))
        samples.append(sample)
    plot_sequence(renderings, overview, samples, output, args.dpi)


if __name__ == "__main__":
    main()
