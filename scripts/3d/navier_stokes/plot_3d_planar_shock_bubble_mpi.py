#!/usr/bin/env python3
"""Plot planar shock / spherical helium bubble MPI results as PNGs.

The manifest supplies the physical and normalized snapshot times. Plane plots
use the solver's sampled CSVs. With native LGL VTU output, axis profiles retain
both axial DG traces and the column mass is integrated over the full 3D mesh.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, Normalize, PowerNorm
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.polynomial.legendre import Legendre

from plot_3d_navier_stokes_air_helium_mixing_layer_mpi import configure_plot_style, save_figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "euler"))
from plot_3d_euler_spherical_riemann_mpi import read_vtu_shard


MM = 1e3
US = 1e6
HISTORY = "planar_shock_bubble_3d_mpi_history.csv"
MANIFEST = "shock_bubble_samples.csv"
AXIS_FIELDS = (
    "density", "velocity_x", "pressure_theta", "temperature", "Y_He", "X_He",
    "pressure_eos", "closure_relative", "alpha",
)
PLANE_FIELDS = (
    "density", "X_He", "density_gradient_magnitude", "vorticity_normal",
    "pressure_theta", "closure_relative", "alpha",
)
PLANE_NAMES = {"xy": r"$xy$ ($\omega_n=\omega_z$)",
               "xz": r"$xz$ ($\omega_n=-\omega_y$)",
               "rotated30": r"$30^\circ$ about $+x$"}
BLUE, ORANGE, GREEN, PURPLE = "#1768ac", "#c75c21", "#238b77", "#7855a6"
FIGURE7_TAUS = (1.4, 2.6, 5.2, 9.9, 15.0, 24.9)
FIGURE7_RHO = Normalize(0.17, 2.9)
FIGURE7_OMEGA = Normalize(-1.5, 1.5)  # Units of 10^5 s^-1.


@dataclass
class Plane:
    x: np.ndarray
    r: np.ndarray
    values: dict[str, np.ndarray]


@dataclass
class Snapshot:
    stem: str
    time: float
    tau: float
    profile: pd.DataFrame | None = None
    native: bool = False
    planes: dict[str, Plane] = field(default_factory=dict)
    column: Plane | None = None

    @property
    def label(self) -> str:
        return rf"$\tau={self.tau:.3g}$ · {self.time * US:.1f} µs"


@dataclass
class Mesh:
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    radius: float
    shock_x: float
    counts: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return (self.upper - self.lower) / self.counts

    def coordinates(self, dimension: int) -> np.ndarray:
        cells = np.arange(self.counts[dimension])[:, None]
        return self.lower[dimension] + self.width[dimension] * (cells + self.nodes)


def run_mesh(parameters: dict[str, str], initial: pd.Series) -> Mesh:
    degree = int(initial.degree)
    legendre = Legendre.basis(degree)
    reference = np.r_[-1.0, legendre.deriv().roots(), 1.0]
    return Mesh(
        lower=np.fromstring(parameters["Box minimum"].removesuffix(" m"), sep=" "),
        upper=np.fromstring(parameters["Box maximum"].removesuffix(" m"), sep=" "),
        center=np.fromstring(parameters["Bubble center"].removesuffix(" m"), sep=" "),
        radius=float(parameters["Bubble radius"].split()[0]),
        shock_x=float(re.search(r"initial x=([\d.eE+-]+)", parameters["Shock"])[1]),
        counts=initial[["num_elements_x", "num_elements_y", "num_elements_z"]].to_numpy(dtype=int),
        nodes=(reference + 1.0) / 2.0,
        weights=1.0 / (degree * (degree + 1) * legendre(reference)**2),
    )


def read_sample(path: Path, sample: Snapshot, fields: tuple[str, ...], coordinates: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, comment="#", usecols=(*fields, *coordinates, "time", "tau"))
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"Empty or nonfinite sample: {path}")
    for quantity in ("time", "tau"):
        if not np.allclose(frame[quantity], getattr(sample, quantity), rtol=1e-12, atol=1e-15):
            raise ValueError(f"{quantity} differs from the manifest: {path}")
    return frame


def read_plane(path: Path, sample: Snapshot, fields: tuple[str, ...] = PLANE_FIELDS) -> Plane:
    frame = read_sample(path, sample, fields, ("i", "j", "x", "r"))
    nx, nr = int(frame.i.max()) + 1, int(frame.j.max()) + 1
    if (len(frame) != nx * nr or not np.array_equal(frame.i, np.tile(np.arange(nx), nr))
            or not np.array_equal(frame.j, np.repeat(np.arange(nr), nx))):
        raise ValueError(f"Invalid plane sample grid: {path}")
    x = frame.x.to_numpy().reshape(nr, nx)
    r = frame.r.to_numpy().reshape(nr, nx)
    if not (np.all(x == x[0, :]) and np.all(r == r[:, :1])
            and np.all(np.diff(x[0, :]) > 0) and np.all(np.diff(r[:, 0]) > 0)):
        raise ValueError(f"Invalid Cartesian sample coordinates: {path}")
    return Plane(x[0, :], r[:, 0], {name: frame[name].to_numpy().reshape(nr, nx) for name in fields})


def axis_location(mesh: Mesh, dim: int) -> tuple[int, np.ndarray]:
    logical = (mesh.center[dim] - mesh.lower[dim]) / mesh.width[dim]
    if np.isclose(logical, round(logical), rtol=0, atol=64 * np.finfo(float).eps * mesh.counts[dim]):
        logical = round(logical)
    element = min(int(np.floor(logical)), mesh.counts[dim] - 1)
    local = logical - element
    low = np.clip(np.searchsorted(mesh.nodes, local, side="right") - 1, 0, len(mesh.nodes) - 2)
    fraction = (local - mesh.nodes[low]) / (mesh.nodes[low + 1] - mesh.nodes[low])
    weights = np.zeros_like(mesh.nodes)
    weights[low:low + 2] = (1.0 - fraction, fraction)
    return element, weights


def native_shards(path: Path, sample: Snapshot, mesh: Mesh, ranks: int, requested: set[str]):
    n = len(mesh.nodes)
    pieces = [item.attrib["Source"] for item in ET.parse(path).findall(".//Piece")]
    if len(pieces) != ranks or len(set(pieces)) != len(pieces):
        raise ValueError(f"Invalid MPI shard inventory: {path}")
    width = mesh.width
    for name in pieces:
        shard = path.with_name(name)
        points, fields, time, cells = read_vtu_shard(shard, requested)
        if time is None or not np.isclose(time, sample.time, rtol=1e-12, atol=1e-15):
            raise ValueError(f"VTU time differs from the manifest: {shard}")
        if set(fields) != requested or not all(np.isfinite(a).all() for a in fields.values()):
            raise ValueError(f"Missing or nonfinite VTU fields: {shard}")
        coordinates = points.reshape(-1, n, n, n, 3)
        element = np.rint((coordinates[:, 0, 0, 0] - mesh.lower) / width).astype(int)
        if np.any(element < 0) or np.any(element >= mesh.counts) or cells != len(element) * (n - 1)**3:
            raise ValueError(f"Invalid element inventory: {shard}")
        for dim, ids in enumerate(element.T):
            shape = [len(element), 1, 1, 1]
            shape[3 - dim] = n
            expected = mesh.lower[dim] + width[dim] * (ids[:, None] + mesh.nodes)
            if not np.allclose(coordinates[..., dim], expected.reshape(shape), rtol=0, atol=1e-12):
                raise ValueError(f"VTU points are not in native tensor LGL order: {shard}")
        yield element.T, fields


def read_native_vtk(path: Path, sample: Snapshot, mesh: Mesh, history_row: pd.Series) -> tuple[pd.DataFrame, Plane]:
    nx, ny, nz = mesh.counts
    n = len(mesh.nodes)
    seen = np.zeros((nz, ny, nx), dtype=int)
    column = np.zeros((ny, nx, n, n))
    axis = {name: np.empty((nx, n)) for name in AXIS_FIELDS}
    axis_y, wy = axis_location(mesh, 1)
    axis_z, wz = axis_location(mesh, 2)
    requested = set(AXIS_FIELDS) | {"rho_helium"}
    width = mesh.width
    ranks = int(history_row.mpi_ranks)
    for (ex, ey, ez), fields in native_shards(path, sample, mesh, ranks, requested):
        np.add.at(seen, (ez, ey, ex), 1)
        helium = fields["rho_helium"].reshape(-1, n, n, n)
        np.add.at(column, (ey, ex), width[2] * np.einsum("ekji,k->eji", helium, mesh.weights))
        on_axis = (ey == axis_y) & (ez == axis_z)
        if on_axis.any():
            for name in axis:
                local = fields[name].reshape(-1, n, n, n)[on_axis]
                axis[name][ex[on_axis]] = np.einsum("ekji,k,j->ei", local, wz, wy)
    if not (seen == 1).all():
        raise ValueError(f"Missing or duplicate mesh elements: {path}")
    total = width[0] * width[1] * np.einsum("yxji,j,i->", column, mesh.weights, mesh.weights)
    if not np.isclose(total, history_row.integral_mass_helium, rtol=5e-10, atol=0):
        raise ValueError(f"Projected helium mass {total:.12g} kg disagrees with history: {path}")
    print(f"Checked {ranks} shards at tau={sample.tau:g}; helium mass {total:.12g} kg", flush=True)

    # Draw the piecewise bilinear column field as subcell means. Coincident
    # x/y traces are integrated separately and never used as a shared value.
    means = 0.25 * (column[:, :, :-1, :-1] + column[:, :, 1:, :-1]
                    + column[:, :, :-1, 1:] + column[:, :, 1:, 1:])
    means = means.transpose(0, 2, 1, 3).reshape(ny * (n - 1), nx * (n - 1))
    x, y = (mesh.coordinates(dim) for dim in (0, 1))
    x_edges = np.r_[x[:, :-1].ravel(), x[-1, -1]]
    y_edges = np.r_[y[:, :-1].ravel(), y[-1, -1]]
    profile = pd.DataFrame({"x": x.ravel(), "global_element": np.repeat(np.arange(nx), n),
                            **{name: value.ravel() for name, value in axis.items()}})
    return profile, Plane(x_edges, y_edges, {"column_mass": means})


def load_metadata(directory: Path):
    history = pd.read_csv(directory / HISTORY, float_precision="round_trip")
    manifest = pd.read_csv(directory / MANIFEST, float_precision="round_trip")
    if (len(history) < 2 or history.iloc[0]["sample"] != "Initial" or history.iloc[-1]["sample"] != "Final"
            or not (np.diff(history.time) > 0).all() or not (np.diff(manifest.time) > 0).all()
            or not np.isfinite(history.select_dtypes("number").to_numpy()).all()):
        raise ValueError("Expected a completed run and strictly ordered history and snapshot times")
    snapshot_rows = history.loc[history.snapshot_index >= 0].set_index("snapshot_index", verify_integrity=True)
    if not np.array_equal(manifest["index"], snapshot_rows.index) or not np.allclose(
        manifest[["time", "tau"]], snapshot_rows[["time", "tau"]], rtol=1e-12, atol=1e-15
    ):
        raise ValueError("History and snapshot manifest do not agree")
    parameters = {key.strip(): value.strip() for key, value in (line.split(":", 1)
                  for line in (directory / "run_parameters.txt").read_text().splitlines() if ":" in line)}
    return run_mesh(parameters, history.iloc[0]), history, manifest, parameters


def load_run(directory: Path) -> tuple[Mesh, pd.DataFrame, list[Snapshot]]:
    mesh, history, manifest, parameters = load_metadata(directory)
    snapshot_rows = history.loc[history.snapshot_index >= 0].set_index("snapshot_index")
    native = "compression=none; subcells=0" in parameters.get("VTK", "")
    samples = []
    for row in manifest.itertuples(index=False):
        sample = Snapshot(row.stem, row.time, row.tau)
        if row.vtk_written and native:
            path = directory / f"{row.stem}.pvtu"
            sample.profile, sample.column = read_native_vtk(path, sample, mesh, snapshot_rows.loc[row.index])
            sample.native = True
        elif row.profile_written:
            path = directory / f"{row.stem}_axis.csv"
            sample.profile = read_sample(path, sample, AXIS_FIELDS, ("x", "global_element"))
        if row.slices_written:
            names = PLANE_NAMES if row.sample == "Final" else ("xy",)
            for name in names:
                sample.planes[name] = read_plane(directory / f"{row.stem}_{name}.csv", sample)
        samples.append(sample)
    return mesh, history, samples


def draw_plane(ax, plane, quantity, norm, cmap, *, contour=False, scale=1.0, edges=False):
    x, r = plane.x * MM, plane.r * MM
    values = plane.values[quantity] * scale
    artist = ax.pcolormesh(x, r, values, shading="flat" if edges else "nearest", cmap=cmap, norm=norm)
    if contour and plane.values["X_He"].min() < 0.5 < plane.values["X_He"].max():
        ax.contour(x, r, plane.values["X_He"], levels=[0.5], colors="white", linewidths=0.7)
    ax.set(xlim=(x[0], x[-1]), ylim=(r[0], r[-1]), aspect="equal")
    ax.grid(False)
    return artist


def plane_series(pairs, quantity, title, label, norm, cmap, out, dpi, *, extend="neither",
                 contour=False, edges=False, columns=4):
    columns = min(columns, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.0 * columns + 0.6, 2.7 * rows + 0.55),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for k, (ax, (sample, plane)) in enumerate(zip(axes.flat, pairs)):
        im = draw_plane(ax, plane, quantity, norm, cmap, contour=contour, edges=edges)
        ax.set_title(sample.label, fontsize=10)
        if k + columns >= len(pairs):
            ax.set_xlabel(r"$x$ [mm]")
            ax.tick_params(labelbottom=True)
        if k % columns == 0:
            ax.set_ylabel(r"$y$ [mm]")
    for ax in axes.flat[len(pairs):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=list(axes.flat[:len(pairs)]), label=label, extend=extend, shrink=0.86, pad=0.025)
    fig.suptitle(title, fontsize=13)
    save_figure(fig, out, dpi)


def plot_planes(samples, output, dpi):
    pairs = [(sample, sample.planes["xy"]) for sample in samples if "xy" in sample.planes]
    if not pairs:
        return
    final, xy = pairs[-1]
    planes = list(final.planes.values())
    omega = np.concatenate([np.abs(plane.values["vorticity_normal"]).ravel()
                            for plane in [*(plane for _, plane in pairs), *planes[1:]]])
    omega_limit = max(np.quantile(omega, 0.997), np.finfo(float).eps)
    omega_norm = Normalize(-omega_limit, omega_limit)
    grad = np.concatenate([plane.values["density_gradient_magnitude"].ravel() for _, plane in pairs])
    grad_limit = max(np.quantile(grad, 0.997), np.finfo(float).eps)
    grad_norm = PowerNorm(0.55, 0, grad_limit)
    density = [plane.values["density"] for _, plane in pairs]
    rho_norm = Normalize(min(v.min() for v in density), max(v.max() for v in density))
    plane_series(pairs, "density", "Density evolution · center $xy$ plane", r"$\rho$ [kg/m³]",
                 rho_norm, "viridis", output / "01_density_xy.png", dpi)
    plane_series(pairs, "X_He", r"Helium mole fraction · center $xy$ plane · white contour: $X_{\mathrm{He}}=0.5$",
                 r"$X_{\mathrm{He}}$", Normalize(0, 1), "magma", output / "02_helium_xy.png", dpi, contour=True)
    plane_series(pairs, "density_gradient_magnitude", "Density gradient (numerical schlieren) · center $xy$ plane",
                 r"$|\nabla\rho|$ [kg/m⁴]", grad_norm, "gray_r", output / "03_schlieren_xy.png", dpi,
                 extend="max" if grad.max() > grad_limit else "neither")
    plane_series(pairs, "vorticity_normal", "Signed normal vorticity · center $xy$ plane",
                 r"$\omega_n=\omega_z$ [s$^{-1}$]", omega_norm, "RdBu_r", output / "04_vorticity_xy.png", dpi,
                 extend="both" if omega.max() > omega_limit else "neither")

    if len(planes) > 1:
        fig, axes = plt.subplots(2, len(planes), figsize=(13.2, 5.9), layout="constrained")
        for col, (name, plane) in enumerate(final.planes.items()):
            he = draw_plane(axes[0, col], plane, "X_He", Normalize(0, 1), "magma", contour=True)
            vor = draw_plane(axes[1, col], plane, "vorticity_normal", omega_norm, "RdBu_r")
            axes[0, col].set_title(PLANE_NAMES[name])
            axes[1, col].set_xlabel(r"$x$ [mm]")
        for ax in axes[:, 0]:
            ax.set_ylabel("Signed radial coordinate [mm]")
        fig.colorbar(he, ax=axes[0, :], label=r"$X_{\mathrm{He}}$", shrink=0.9)
        fig.colorbar(vor, ax=axes[1, :], label=r"$\omega_n$ [s$^{-1}$]", shrink=0.9,
                     extend="both" if omega.max() > omega_limit else "neither")
        fig.suptitle(f"Helium and signed vorticity across three center planes · {final.label}\n"
                     r"White contour: $X_{\mathrm{He}}=0.5$", fontsize=13)
        save_figure(fig, output / "06_three_plane_comparison.png", dpi)

    closure_limit = max(100 * np.abs(xy.values["closure_relative"]).max(), np.finfo(float).eps)
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 10.0), sharex=True, layout="constrained")
    for ax, (name, scale, norm, cmap, label) in zip(axes, (
        ("pressure_theta", 1e-3, Normalize(), "viridis", r"$p_\theta$ [kPa]"),
        ("closure_relative", 100, Normalize(-closure_limit, closure_limit), "RdBu_r", r"$100(p_{\rm EOS}-p_\theta)/p_\theta$ [%]"),
        ("alpha", 1, Normalize(0, 1), "cividis", r"HG $\alpha$"),
    )):
        im = draw_plane(ax, xy, name, norm, cmap, contour=True, scale=scale)
        fig.colorbar(im, ax=ax, label=label)
        ax.set_ylabel(r"$y$ [mm]")
    axes[-1].set_xlabel(r"$x$ [mm]")
    fig.suptitle(f"Pressure, signed closure error and HG blending · {final.label}\n"
                 r"Center $xy$ plane · white contour: $X_{\mathrm{He}}=0.5$", fontsize=13)
    save_figure(fig, output / "07_pressure_closure_hg_xy.png", dpi)


def plot_column(samples, output, dpi):
    pairs = [(sample, sample.column) for sample in samples if sample.column is not None]
    if pairs:
        maximum = max(plane.values["column_mass"].max() for _, plane in pairs)
        plane_series(pairs, "column_mass", "Helium column mass · full 3D LGL quadrature along $z$",
                     r"$\int \rho_{\mathrm{He}}\,dz$ [kg/m²]", PowerNorm(0.65, 0, maximum), "magma",
                     output / "05_helium_column_mass_xy.png", dpi, edges=True)


def plot_trace(ax, sample, name, color, *, scale=1.0, style="-", label=None, x_scale=MM):
    frame = sample.profile
    # Insert gaps at element boundaries, keeping the coordinate of each trace.
    segments = frame.trace_segment if "trace_segment" in frame else frame.global_element
    gaps = np.flatnonzero(np.diff(segments.to_numpy())) + 1
    x = np.insert(frame.x.to_numpy() * x_scale, gaps, np.nan)
    y = np.insert(frame[name].to_numpy() * scale, gaps, np.nan)
    ax.plot(x, y, color=color, lw=1.35, ls=style, label=label or sample.label,
            marker="." if sample.native and style == "-" else None, ms=2.5)


def spatial_markers(ax, mesh):
    ax.axvline(mesh.shock_x * MM, color="#585e65", ls=":", lw=0.9)
    ax.axvspan((mesh.center[0] - mesh.radius) * MM, (mesh.center[0] + mesh.radius) * MM,
               color=ORANGE, alpha=0.10, lw=0)
    ax.set_xlim(mesh.lower[0] * MM, mesh.upper[0] * MM)


def plot_profiles(mesh, samples, output, dpi):
    profiles = [sample for sample in samples if sample.profile is not None]
    if not profiles:
        return
    first, final = profiles[0], profiles[-1]
    note = "Native LGL nodes · separate DG traces" if all(s.native for s in profiles) else "Cellwise profiles · CSV samples use positive-side face traces"
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, layout="constrained")
    for ax, (name, label, scale) in zip(axes.flat, (
        ("density", r"$\rho$ [kg/m³]", 1), ("velocity_x", r"$u_x$ [m/s]", 1),
        ("pressure_theta", r"$p_\theta$ [kPa]", 1e-3), ("temperature", r"$T$ [K]", 1),
    )):
        plot_trace(ax, first, name, "#676f77", scale=scale, style="--")
        if final is not first:
            plot_trace(ax, final, name, BLUE, scale=scale)
        ax.set_ylabel(label)
        spatial_markers(ax, mesh)
    axes[0, 0].legend(loc="best")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x$ [mm]")
    fig.suptitle(f"Flow along the initial bubble axis · {note}\n"
                 "Dotted line: initial shock · shaded band: initial bubble extent", fontsize=13)
    save_figure(fig, output / "08_axis_flow_initial_final.png", dpi)

    split = (len(profiles) + 1) // 2
    groups = [group for group in (profiles[:split], profiles[split:]) if group]
    fig, axes = plt.subplots(2, len(groups), figsize=(12, 7.2), sharex=True, sharey="row", squeeze=False,
                             layout="constrained")
    for column, group in enumerate(groups):
        for i, sample in enumerate(group):
            for ax, name in zip(axes[:, column], ("Y_He", "X_He")):
                plot_trace(ax, sample, name, (BLUE, ORANGE, GREEN, PURPLE)[i % 4])
        for ax in axes[:, column]:
            spatial_markers(ax, mesh)
        axes[0, column].legend(loc="upper right")
        axes[1, column].set_xlabel(r"$x$ [mm]")
    axes[0, 0].set_ylabel(r"Mass fraction $Y_{\mathrm{He}}$")
    axes[1, 0].set_ylabel(r"Mole fraction $X_{\mathrm{He}}$")
    fig.suptitle(f"Helium along the initial bubble axis · {note}\n"
                 "Dotted line: initial shock · shaded band: initial bubble extent", fontsize=13)
    save_figure(fig, output / "09_axis_helium_evolution.png", dpi)

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True, layout="constrained")
    plot_trace(axes[0], final, "pressure_theta", BLUE, scale=1e-3, label=r"$p_\theta$")
    plot_trace(axes[0], final, "pressure_eos", ORANGE, scale=1e-3, style="--", label=r"$p_{\rm EOS}$")
    plot_trace(axes[1], final, "closure_relative", PURPLE, scale=100)
    axes[1].axhline(0, color="#585e65", lw=0.65)
    plot_trace(axes[2], final, "alpha", BLUE, label=r"HG $\alpha$")
    plot_trace(axes[2], final, "X_He", ORANGE, style="--", label=r"$X_{\mathrm{He}}$")
    axes[0].legend(loc="best")
    axes[2].legend(loc="best")
    for ax, ylabel in zip(axes, ("Pressure [kPa]", r"$100(p_{\rm EOS}-p_\theta)/p_\theta$ [%]", "Fraction")):
        ax.set_ylabel(ylabel)
        spatial_markers(ax, mesh)
    axes[-1].set_xlabel(r"$x$ [mm]")
    fig.suptitle(f"Pressure closure and shock capturing on the bubble axis · {final.label}", fontsize=13)
    save_figure(fig, output / "10_axis_pressure_closure_hg.png", dpi)


def plot_histories(history, output, dpi):
    tau = history.tau.to_numpy()
    # History stores enough precision to infer the affine conversion from tau
    # to elapsed time even for batches with different reference speeds.
    slope = (history.time.iloc[-1] - history.time.iloc[0]) * US / (tau[-1] - tau[0])
    offset = history.time.iloc[0] * US - slope * tau[0]

    def panels(title):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.7), sharex=True, layout="constrained")
        for ax in axes.flat:
            ax.axvline(0, ls="--", lw=0.85, color="#626b75", alpha=0.8)
            ax.set_xlim(tau[0], tau[-1])
        for ax in axes[0]:
            secondary = ax.secondary_xaxis("top", functions=(lambda t: slope * t + offset, lambda t: (t - offset) / slope))
            secondary.set_xlabel("Elapsed time [µs]")
        for ax in axes[-1]:
            ax.set_xlabel(r"Normalized time $\tau$")
        fig.suptitle(f"{title} · dashed line: nominal impact ({offset:.2f} µs)", fontsize=13)
        return fig, axes.flat

    fig, axes = panels("Helium mass, position and compression")
    axes[0].plot(tau, history.helium_center_x * MM, color=BLUE)
    axes[0].set_ylabel("Axial He mass center [mm]")
    for name, color in (("y", BLUE), ("z", ORANGE)):
        axes[1].plot(tau, history[f"helium_center_{name}"] * MM, color=color, label=f"${name}$")
    axes[1].set_ylabel("Transverse He mass center [mm]")
    axes[1].legend()
    axes[2].plot(tau, history.weighted_species_volume_ratio, color=GREEN)
    axes[2].set_ylabel(r"$\int X_{\mathrm{He}}\,dV$ / initial value")
    mass_change = 100 * history.change_mass_helium / history.integral_mass_helium.iloc[0]
    axes[3].plot(tau, mass_change, color=PURPLE)
    axes[3].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    axes[3].set_ylabel("Relative He mass change [%]")
    save_figure(fig, output / "11_helium_history.png", dpi)

    fig, axes = panels("Global flow and numerical diagnostics")
    for name, color, label in (("linf", BLUE, r"$L_\infty$"), ("rms", ORANGE, "RMS")):
        axes[0].plot(tau, 100 * history[f"closure_relative_{name}"], color=color, label=label)
    axes[0].set_ylabel("Relative pressure closure [%]")
    axes[0].legend()
    for name, color, label in (("alpha_max", BLUE, r"$\alpha_{\max}$"), ("alpha_mean", ORANGE, r"$\bar\alpha$"),
                                ("active_fraction", GREEN, "Active fraction")):
        axes[1].plot(tau, history[name], color=color, label=label)
    axes[1].set_ylabel("HG blending and activation")
    axes[1].legend()
    axes[2].plot(tau, history.vorticity_magnitude_max, color=PURPLE)
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    axes[2].set_ylabel(r"Maximum $|\omega|$ [s$^{-1}$]")
    for name, label in (("momentum_x", r"$\rho u_x$"), ("momentum_y", r"$\rho u_y$"), ("momentum_z", r"$\rho u_z$"),
                        ("energy", r"$\rho E$"), ("mass_air", "Air mass"), ("mass_helium", "He mass")):
        value = history[f"relative_rate_balance_{name}"].abs()
        axes[3].semilogy(tau, value.where(value > 0), label=label, lw=1.0)
    axes[3].set_ylabel("Instantaneous relative balance |residual|")
    axes[3].legend(ncol=2, fontsize=8, loc="lower right")
    save_figure(fig, output / "12_diagnostic_history.png", dpi)


def sample_edges(coordinates):
    return np.r_[coordinates[0], (coordinates[:-1] + coordinates[1:]) / 2, coordinates[-1]]


def helium_contour(ax, plane, length, *, lower_half=False):
    radial = plane.r <= 0 if lower_half else slice(None)
    xhe = plane.values["X_He"][radial]
    if xhe.min() < 0.5 < xhe.max():
        lines = ax.contour(plane.x / length, plane.r[radial] / length, xhe,
                           levels=[0.5], colors="white", linewidths=0.85)
        lines.set_path_effects([path_effects.withStroke(linewidth=1.8, foreground="#22303a")])


def draw_figure7_slice(ax, plane, mesh, *, omega_norm=FIGURE7_OMEGA):
    x = sample_edges(plane.x) / mesh.radius
    r = sample_edges(plane.r) / mesh.radius
    bottom_end = np.searchsorted(r, 0, side="left")
    top_start = np.searchsorted(r, 0, side="right") - 1
    rho = ax.pcolormesh(x, np.r_[r[:bottom_end], 0], plane.values["density"][:bottom_end],
                        shading="flat", norm=FIGURE7_RHO, cmap="viridis")
    omega = ax.pcolormesh(x, np.r_[0, r[top_start + 1:]], plane.values["vorticity_normal"][top_start:] * 1e-5,
                          shading="flat", norm=omega_norm, cmap="RdBu_r")
    helium_contour(ax, plane, mesh.radius, lower_half=True)
    ax.axhline(0, color="#38424c", lw=0.65)
    ax.set(xlim=(x[0], x[-1]), ylim=(r[0], r[-1]), aspect="equal")
    ax.grid(False)
    return rho, omega


def plot_figure7(samples, mesh, output, dpi):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.2), sharex=True, sharey=True, layout="constrained")
    for k, (ax, sample) in enumerate(zip(axes.flat, samples)):
        rho, omega = draw_figure7_slice(ax, sample.planes["rotated30"], mesh)
        ax.set_title(f"({chr(97 + k)})  {sample.label}")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$r/R_b$")
    for ax in axes[1, :]:
        ax.set_xlabel(r"$x/R_b$")
    fig.colorbar(omega, ax=axes[0, :], location="top",
                 shrink=0.48, pad=0.05, extend="both", label=r"Upper half · signed $\omega_n$ [$10^5$ s$^{-1}$]")
    fig.colorbar(rho, ax=axes[1, :], location="bottom",
                 shrink=0.48, pad=0.06, extend="both", ticks=(0.17, 0.75, 1.5, 2.25, 2.9),
                 label=r"Lower half · density $\rho$ [kg/m³]")
    same_times = np.allclose([sample.tau for sample in samples], FIGURE7_TAUS, rtol=0, atol=1e-9)
    timing = "Figure 7 times and scales" if same_times else "Saved snapshot times · Figure 7 color scales"
    fig.suptitle(r"Air–He shock–bubble interaction · $30^\circ$ cut · " + timing + "\n"
                 r"Niederhaus et al., JFM 594 (2008) · white outline: $X_{\mathrm{He}}=0.5$ · shock travels toward $+x$",
                 fontsize=13)
    save_figure(fig, output / "13_figure7_rotated30_six_frames.png", dpi)


def plot_early_axis(samples, mesh, output, dpi):
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.3), sharex=True, layout="constrained")
    for ax, (name, scale, label) in zip(axes, (
        ("density", 1, r"$\rho$ [kg/m³]"), ("pressure_theta", 1e-3, r"$p_\theta$ [kPa]"),
        ("X_He", 1, r"$X_{\mathrm{He}}$"),
    )):
        for sample, color in zip(samples, ("#676f77", BLUE, ORANGE, GREEN)):
            plot_trace(ax, sample, name, color, scale=scale, x_scale=1 / mesh.radius,
                       style="--" if sample is samples[0] else "-")
        ax.axvline(mesh.shock_x / mesh.radius, color="#585e65", ls=":", lw=0.9)
        center = mesh.center[0] / mesh.radius
        ax.axvspan(center - 1, center + 1, color=ORANGE, alpha=0.10, lw=0)
        ax.set_ylabel(label)
    axes[0].legend(ncol=2, loc="upper right")
    axes[-1].axhline(0.5, color="#585e65", ls=":", lw=0.8)
    axes[-1].set(xlabel=r"$x/R_b$", xlim=(max(mesh.lower[0] / mesh.radius, min(mesh.shock_x / mesh.radius - 0.5, center - 2)),
                                         min(mesh.upper[0] / mesh.radius, center + 3.5)))
    note = "native LGL nodes and separate DG traces" if all(s.native for s in samples) else "cellwise CSV profiles"
    fig.suptitle(f"Early flow along the initial bubble axis · {note}\n"
                 "Dotted vertical line: initial shock · shaded band: initial bubble extent", fontsize=13)
    save_figure(fig, output / "14_early_axis_profiles.png", dpi)


def plot_compression(history, mesh, output, dpi):
    tau = history.tau.to_numpy()
    volume = history.weighted_species_volume_ratio.to_numpy()
    # The solver starts before impact; x_He(0) refers to tau=0.
    center_at_impact = np.interp(0, tau, history.helium_center_x)
    displacement = (history.helium_center_x - center_at_impact) / mesh.radius
    minimum = int(np.argmin(volume))
    saved = history.snapshot_index >= 0
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.7), sharex=True, layout="constrained")
    for ax, y, color in zip(axes, (volume, displacement), (GREEN, BLUE)):
        ax.plot(tau, y, color=color)
        ax.scatter(tau[saved], y[saved], s=19, facecolor="white", edgecolor=color, zorder=3)
        ax.axvline(0, color="#585e65", ls="--", lw=0.9)
        ax.axvline(tau[minimum], color=ORANGE, ls=":", lw=0.9)
        ax.set_xlim(tau[0], tau[-1])
    axes[0].set_ylabel(r"Volume proxy $V_X/V_{X,\mathrm{initial}}$")
    axes[0].scatter(tau[minimum], volume[minimum], color=ORANGE, zorder=4)
    axes[0].annotate(f"Lowest recorded {volume[minimum]:.3f}\nat $\\tau={tau[minimum]:.2f}$",
                     (tau[minimum], volume[minimum]), xytext=(-18, 25), textcoords="offset points",
                     ha="right", color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE})
    if minimum != len(volume) - 1:
        axes[0].annotate(f"Final {volume[-1]:.3f}", (tau[-1], volume[-1]), xytext=(-10, 14),
                         textcoords="offset points", ha="right", color=GREEN)
    axes[1].set(xlabel=r"Normalized time $\tau$", ylabel=r"$[x_{\mathrm{He}}(\tau)-x_{\mathrm{He}}(0)]/R_b$")
    axes[1].annotate(f"Final {displacement.iloc[-1]:.2f} $R_b$", (tau[-1], displacement.iloc[-1]),
                     xytext=(-10, -29), textcoords="offset points", ha="right", color=BLUE,
                     bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
    fig.suptitle(r"Bubble compression and translation · $V_X=\int X_{\mathrm{He}}\,\mathrm{d}V$" "\n"
                 r"Open markers: saved snapshots · dashed line: nominal impact · $x_{\mathrm{He}}(0)$ interpolated at impact",
                 fontsize=13)
    save_figure(fig, output / "15_compression_translation.png", dpi)


def plot_peak_history(history, output, dpi):
    tau = history.tau
    saved = history.snapshot_index >= 0
    mass_change = 100 * history.change_mass_helium / history.integral_mass_helium.iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0), sharex=True, layout="constrained")
    for ax, y, label, color in zip(axes.flat, (
        mass_change, 100 * history.closure_relative_linf, 100 * history.closure_relative_rms, history.temperature_max,
    ), ("Relative He mass change [%]", r"Closure $L_\infty$ [%]", "Closure RMS [%]", "Global maximum temperature [K]"),
            (PURPLE, BLUE, GREEN, ORANGE)):
        ax.plot(tau, y, color=color)
        ax.scatter(tau[saved], y[saved], s=20, facecolor="white", edgecolor=color, zorder=3)
        ax.axvline(0, color="#585e65", ls="--", lw=0.9)
        ax.set(xlim=(tau.iloc[0], tau.iloc[-1]), ylabel=label)
    axes[0, 0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    if history.temperature_max.max() > 5 * history.temperature_max.min():
        axes[1, 1].set_yscale("log")
    for ax, name, multiplier, unit in (
        (axes[0, 1], "closure_relative_linf", 100, "%"),
        (axes[1, 1], "temperature_max", 1, " K"),
    ):
        peak = history.loc[history[name].idxmax()]
        value = peak[name] * multiplier
        ax.scatter(peak.tau, value, s=28, color="#303c46", zorder=4)
        offset = (12, -17) if peak.tau < 10 else (-12, -19)
        ax.annotate(f"{value:.3g}{unit} at $\\tau={peak.tau:.2f}$", (peak.tau, value), xytext=offset,
                    textcoords="offset points", ha="left" if peak.tau < 10 else "right",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2})
    for ax in axes[1, :]:
        ax.set_xlabel(r"Normalized time $\tau$")
    fig.suptitle("Helium conservation, pressure closure and temperature · open markers: saved snapshots", fontsize=13)
    save_figure(fig, output / "16_peak_diagnostic_history.png", dpi)


def plot_peak_slices(rows, mesh, output, dpi):
    planes = [sample.planes["rotated30"] for sample, _ in rows]
    closure_limit = 100 * max(np.abs(plane.values["closure_relative"]).max() for plane in planes)
    temperature_min = min(plane.values["temperature"].min() for plane in planes)
    temperature_max = max(plane.values["temperature"].max() for plane in planes)
    fields = (
        ("closure_relative", 100, Normalize(-closure_limit, closure_limit), "RdBu_r", "Signed pressure closure [%]"),
        ("temperature", 1, Normalize(temperature_min, temperature_max), "inferno", "Temperature [K]"),
        ("alpha", 1, Normalize(0, 1), "cividis", r"HG $\alpha$"),
    )
    fig, axes = plt.subplots(len(rows), 3, figsize=(14.0, 2.85 * len(rows) + 0.75), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for j, (name, scale, norm, cmap, label) in enumerate(fields):
        for i, ((sample, reason), plane) in enumerate(zip(rows, planes)):
            ax = axes[i, j]
            x, r = plane.x / mesh.radius, plane.r / mesh.radius
            values = plane.values[name] * scale
            artist = ax.pcolormesh(x, r, values, shading="nearest", cmap=cmap, norm=norm)
            helium_contour(ax, plane, mesh.radius)
            if name in {"closure_relative", "temperature"}:
                iy, ix = np.unravel_index(np.argmax(np.abs(values) if name == "closure_relative" else values), values.shape)
                marker = ax.plot(x[ix], r[iy], marker="+", color="white", ms=10, mew=1.4, ls="none")[0]
                marker.set_path_effects([path_effects.withStroke(linewidth=2.4, foreground="#22303a")])
            ax.set(xlim=(x[0], x[-1]), ylim=(r[0], r[-1]), aspect="equal")
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(f"{sample.label}\n{reason}\n$r/R_b$", fontsize=9)
        fig.colorbar(artist, ax=axes[:, j], location="bottom", label=label, shrink=0.9)
        axes[-1, j].set_xlabel(r"$x/R_b$")
    fig.suptitle(r"Selected saved $30^\circ$ cuts · white outline: $X_{\mathrm{He}}=0.5$" "\n"
                 "+ marks the peak magnitude of closure or the maximum temperature within each cut", fontsize=13)
    save_figure(fig, output / "17_peak_diagnostic_rotated30.png", dpi)


def plot_final_surface(pvpython, path, sample, mesh, output, dpi):
    helper = Path(__file__).with_name("extract_planar_shock_bubble_isosurface.py")
    with tempfile.TemporaryDirectory(prefix="dgsem-bubble-surface-") as temporary:
        triangles_path = Path(temporary) / "triangles.npy"
        subprocess.run([str(pvpython), "--no-mpi", "--disable-registry", str(helper), str(path), str(triangles_path)], check=True)
        triangles = np.load(triangles_path) / mesh.radius
    if not len(triangles):
        print(f"No X_He=0.5 isosurface at tau={sample.tau:g}", flush=True)
        return
    lower, upper = triangles.min(axis=(0, 1)) - 0.35, triangles.max(axis=(0, 1)) + 0.35
    fig = plt.figure(figsize=(11.5, 5.7), layout="constrained")
    surface = fig.add_subplot(1, 2, 1, projection="3d")
    surface.add_collection3d(Poly3DCollection(triangles, facecolors="#249ab4", linewidths=0,
                                               shade=True, lightsource=LightSource(azdeg=315, altdeg=45)))
    surface.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]),
                xlabel=r"$x/R_b$", ylabel=r"$y/R_b$", zlabel=r"$z/R_b$",
                title=r"$X_{\mathrm{He}}=0.5$ · native VTU subcells")
    surface.set_box_aspect(upper - lower, zoom=0.79)
    surface.view_init(elev=22, azim=-36)
    for axis in (surface.xaxis, surface.yaxis, surface.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    ax = fig.add_subplot(1, 2, 2)
    plane = sample.planes["rotated30"]
    x, r = plane.x / mesh.radius, plane.r / mesh.radius
    transverse = max(np.abs(np.r_[lower[1:], upper[1:]]).max(), 1.5)
    xlim = (lower[0] - 1, upper[0] + 1)
    values = plane.values["vorticity_normal"] * 1e-4
    within_view = values[np.ix_(np.abs(r) <= transverse, (x >= xlim[0]) & (x <= xlim[1]))]
    limit = max(np.abs(within_view).max(), np.finfo(float).eps)
    im = ax.pcolormesh(x, r, values, shading="nearest", cmap="RdBu_r", norm=Normalize(-limit, limit))
    helium_contour(ax, plane, mesh.radius)
    ax.set(xlim=xlim, ylim=(-transverse, transverse), aspect="equal",
           xlabel=r"$x/R_b$", ylabel=r"$r/R_b$", title=r"$30^\circ$ cut · signed vorticity and He contour")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=r"$\omega_n$ [$10^4$ s$^{-1}$]", shrink=0.74)
    fig.suptitle(f"Final helium isosurface and vorticity · {sample.label}\n"
                 "The surface retains separate DG element traces", fontsize=13)
    save_figure(fig, output / "18_final_helium_isosurface.png", dpi)


def plot_supplement(directory, output, dpi, pvpython):
    mesh, history, manifest, _ = load_metadata(directory)
    slice_fields = ("density", "vorticity_normal", "X_He", "temperature", "closure_relative", "alpha")
    spatial_rows = manifest.loc[manifest.slices_written != 0]
    intermediate = spatial_rows.loc[spatial_rows["sample"] == "Snapshot"]
    if len(intermediate) != 6:
        raise ValueError(f"The six-frame supplement requires six intermediate slices; found {len(intermediate)}")
    selected = []
    for row in intermediate.itertuples(index=False):
        sample = Snapshot(row.stem, row.time, row.tau)
        path = directory / f"{sample.stem}_rotated30.csv"
        sample.planes["rotated30"] = read_plane(path, sample, slice_fields)
        selected.append(sample)
    plot_figure7(selected, mesh, output, dpi)

    initial = manifest.iloc[0]
    early = [Snapshot(initial.stem, initial.time, initial.tau), *selected[:3]]
    for sample in early:
        sample.profile = read_sample(directory / f"{sample.stem}_axis.csv", sample,
                                     ("density", "pressure_theta", "X_He"), ("x", "global_element"))
    plot_early_axis(early, mesh, output, dpi)
    plot_compression(history, mesh, output, dpi)
    plot_peak_history(history, output, dpi)

    saved = history.loc[history.snapshot_index.isin(spatial_rows["index"])]
    closure_tau = history.loc[history.closure_relative_linf.idxmax(), "tau"]
    temp_tau = history.loc[history.temperature_max.idxmax(), "tau"]
    saved_hot = saved.loc[saved.temperature_max.idxmax(), "tau"]
    by_stem = {sample.stem: sample for sample in selected}
    rows = {}
    for tau, reason in ((closure_tau, "Nearest closure peak"), (temp_tau, "Nearest temperature peak"),
                        (saved_hot, "Highest saved temperature")):
        row = spatial_rows.loc[(spatial_rows.tau - tau).abs().idxmin()]
        if row.stem not in by_stem:
            sample = Snapshot(row.stem, row.time, row.tau)
            sample.planes["rotated30"] = read_plane(directory / f"{row.stem}_rotated30.csv", sample, slice_fields)
            by_stem[row.stem] = sample
        sample = by_stem[row.stem]
        if np.isclose(sample.tau, temp_tau, rtol=0, atol=1e-9) and tau != closure_tau:
            reason = "Recorded temperature peak"
        previous = rows.get(sample.stem)
        rows[sample.stem] = (sample, f"{previous[1]}\n{reason}" if previous and previous[1] != reason else reason)
    plot_peak_slices(sorted(rows.values(), key=lambda pair: pair[0].tau), mesh, output, dpi)

    if pvpython is not None:
        row = manifest.iloc[-1]
        final = Snapshot(row.stem, row.time, row.tau)
        final.planes["rotated30"] = read_plane(directory / f"{final.stem}_rotated30.csv", final,
                                                  ("vorticity_normal", "X_He"))
        plot_final_surface(pvpython, directory / f"{final.stem}.pvtu", final, mesh, output, dpi)


def plot_mock_schlieren(directory, output, dpi, gain):
    """Use one exponential grayscale mapping for all XY snapshots.

    The BR1 three-dimensional density-gradient magnitude comes directly from
    the sampled solver output. The reference is the pooled 99.9th percentile.
    Image intensities are sampled without smoothing across element faces.
    """
    mesh, history, manifest, _ = load_metadata(directory)
    rows = manifest.loc[manifest["sample"].isin(("Snapshot", "Final")) & (manifest.slices_written != 0)]
    if rows.empty or rows.iloc[-1]["sample"] != "Final":
        raise ValueError("Mock schlieren requires sampled XY slices including the final state")
    samples = []
    planes = []
    for row in rows.itertuples(index=False):
        sample = Snapshot(row.stem, row.time, row.tau)
        plane = read_plane(directory / f"{row.stem}_xy.csv", sample, ("density_gradient_magnitude",))
        samples.append(sample)
        planes.append(plane)
    gradients = np.concatenate([plane.values["density_gradient_magnitude"].ravel() for plane in planes])
    if gradients.min() < 0:
        raise ValueError("Density-gradient magnitude must be nonnegative")
    reference = max(float(np.quantile(gradients, 0.999)), np.finfo(float).eps)
    for plane in planes:
        plane.values["mock_schlieren"] = np.exp(-gain * plane.values["density_gradient_magnitude"] / reference)
    norm = Normalize(0, 1)
    note = rf"$S=\exp(-{gain:g}|\nabla\rho|/G_{{\rm ref}})$ · shared $G_{{\rm ref}}={reference:.1f}$ kg/m$^4$"
    intermediate = [(sample, plane) for sample, plane, row in zip(samples, planes, rows.itertuples(index=False))
                    if row.sample == "Snapshot"]
    if intermediate:
        plane_series(intermediate, "mock_schlieren", "Black-and-white mock schlieren · center $xy$ plane\n" + note,
                     "Mock schlieren $S$", norm, "gray", output / "22_mock_schlieren_xy_six_frames.png", dpi, columns=3)

    final, plane = samples[-1], planes[-1]
    for zoom, filename in ((False, "23_mock_schlieren_xy_final.png"), (True, "24_mock_schlieren_xy_final_zoom.png")):
        fig, ax = plt.subplots(figsize=(12.6, 7.1), layout="constrained")
        artist = draw_plane(ax, plane, "mock_schlieren", norm, "gray")
        if zoom:
            center_x = float(history.iloc[-1].helium_center_x)
            ax.set_xlim(max(mesh.lower[0], center_x - 3 * mesh.radius) * MM,
                        min(mesh.upper[0], center_x + 3 * mesh.radius) * MM)
            ax.set_ylim((mesh.center[1] - 1.6 * mesh.radius) * MM, (mesh.center[1] + 1.6 * mesh.radius) * MM)
        ax.set(xlabel=r"$x$ [mm]", ylabel=r"$y$ [mm]")
        ax.set_title(f"Mock schlieren · $xy$, $z=0$ · {final.label}" + (" · local view" if zoom else ""), fontsize=14)
        fig.colorbar(artist, ax=ax, label="Mock schlieren $S$", ticks=np.linspace(0, 1, 6), shrink=0.88, pad=0.025)
        fig.supxlabel(note, fontsize=10)
        save_figure(fig, output / filename, dpi)
    print(f"Mock-schlieren mapping: gain={gain:g}, G_ref={reference:.9g} kg/m^4; {len(samples)} XY slices", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Run or batch directory containing one manifest")
    parser.add_argument("--output-dir", type=Path, help="Defaults to INPUT_DIR/plots")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--supplement", action="store_true", help="Plot the six saved intermediate slices and targeted diagnostics")
    parser.add_argument("--pvpython", type=Path, help="ParaView Python executable for the optional final isosurface")
    parser.add_argument("--mock-schlieren", action="store_true", help="Plot black-on-white exponential mock schlieren from XY slices")
    parser.add_argument("--schlieren-gain", type=float, default=2.0, help="Positive gain for the exponential mock-schlieren mapping")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if not np.isfinite(args.schlieren_gain) or args.schlieren_gain <= 0:
        parser.error("--schlieren-gain must be finite and positive")
    manifests = sorted(args.input_dir.rglob(MANIFEST))
    if len(manifests) != 1:
        parser.error(f"Expected one {MANIFEST} below {args.input_dir}; found {len(manifests)}")
    output = args.output_dir or args.input_dir / "plots"
    if args.mock_schlieren:
        if args.supplement or args.pvpython is not None:
            parser.error("--mock-schlieren is a separate plotting mode")
        configure_plot_style()
        plot_mock_schlieren(manifests[0].parent, output, args.dpi, args.schlieren_gain)
        return
    if args.supplement:
        plot_supplement(manifests[0].parent, output, args.dpi, args.pvpython)
        return
    if args.pvpython is not None:
        parser.error("--pvpython requires --supplement")
    mesh, history, samples = load_run(manifests[0].parent)
    configure_plot_style()
    plot_planes(samples, output, args.dpi)
    plot_column(samples, output, args.dpi)
    plot_profiles(mesh, samples, output, args.dpi)
    plot_histories(history, output, args.dpi)


if __name__ == "__main__":
    main()
