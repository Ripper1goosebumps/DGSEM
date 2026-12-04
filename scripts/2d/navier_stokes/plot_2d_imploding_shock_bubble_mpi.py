#!/usr/bin/env python3
"""Plot the Cartesian implosion case without joining across DG element faces.

Requires numpy and matplotlib. Reads saved CSV/VTK; no simulation is run.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dgsem-matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import Legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "3d" / "euler"))
from plot_3d_euler_spherical_riemann_mpi import read_vtu_shard


def read_csv(path):
    with path.open() as stream:
        names = stream.readline().strip().split(",")
    return np.loadtxt(path, delimiter=",", skiprows=1,
                      dtype=[(name, np.float64) for name in names], ndmin=1)


def history_plots(run, output, grid):
    h = read_csv(run / "imploding_shock_bubble_2d_mpi_history.csv")
    t = h["time_s"] * 1e6
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(t, h["interface_radius_mean"] * 1e3, label="mean interface")
    ax.fill_between(t, h["interface_radius_min"] * 1e3,
                    h["interface_radius_max"] * 1e3, alpha=.2, label="angular min/max")
    ax.plot(t, h["equivalent_radius"] * 1e3, "--", label="area proxy radius")
    ax.set_ylabel("Radius [mm]")
    ax.legend()
    ax = axes[0, 1]
    ax.plot(t, h["mode_cosine"] * 1e3, label="signed cosine coefficient")
    ax.plot(t, h["mode_amplitude"] * 1e3, "--", label="modal magnitude")
    ax.axhline(0, color="0.5", lw=.7)
    ax.set_ylabel("Mode amplitude [mm]")
    ax.legend()
    ax = axes[1, 0]
    ax.plot(t, h["mode_amplitude_over_radius"], label="|a_m| / mean radius")
    ax.set_ylabel("Relative disturbance")
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.legend()
    ax = axes[1, 1]
    ax.plot(t, h["temperature_min"], label="minimum")
    ax.plot(t, h["temperature_max"], label="maximum")
    ax.set_ylabel("Temperature [K]")
    ax.legend()
    ax = axes[2, 0]
    ax.semilogy(t, np.maximum(np.abs(h["helium_mass_relative_change"]), 1e-17), label="He mass relative change")
    ax.semilogy(t, np.maximum(h["pressure_closure_relative_max"], 1e-17), label="pressure closure discrepancy")
    ax.set_ylabel("Magnitude")
    ax.legend()
    ax = axes[2, 1]
    ax.plot(t, h["abs_vorticity_integral"], label="integral |omega_z| in analysis disk")
    ax.set_ylabel("Absolute vorticity integral [m^2/s]")
    ax.legend()
    for ax in axes.flat:
        ax.set_xlabel("Time [microseconds]")
        ax.grid(alpha=.2)
    initial_shape = "perturbed" if grid["amplitude"] != 0 else "initially circular (a0=0)"
    fig.suptitle(f"Cartesian 2D imploding shock / {initial_shape} air-helium interface")
    fig.savefig(output / "history.png", dpi=180)
    plt.close(fig)
    bad = (h["interface_multiple_crossing_angles"] > 0) | (h["interface_valid_angles"] < h["interface_valid_angles"][0])
    if np.any(bad):
        print("Some interface contours are incomplete or multivalued; modal histories describe only the outer radial envelope.")


def interface_plots(run, output):
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    files = sorted(run.glob("imploding_bubble_*_interface.csv"))
    stride = max(1, (len(files) + 7) // 8)
    selected = list(files[::stride])
    if files and files[-1] not in selected:
        selected.append(files[-1])
    for path in selected:
        d = read_csv(path)
        x, y = d["x_m"] * 1e3, d["y_m"] * 1e3
        ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], label=f'{d["time_s"][0]*1e6:g} us')
    ax.set(xlabel="x [mm]", ylabel="y [mm]", title="Outermost X_He=0.5 radial crossing")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(output / "interface_evolution.png", dpi=180)
    plt.close(fig)


def lagrange(nodes, points):
    result = np.ones((len(points), len(nodes)))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if j != i:
                result[:, i] *= (points - nodes[j]) / (nodes[i] - nodes[j])
    return result


def linear_basis(nodes, points):
    """Convex weights inside adjacent LGL nodes; no new display extrema."""
    indices = np.clip(np.searchsorted(nodes, points, side="right") - 1, 0, len(nodes) - 2)
    fraction = (points - nodes[indices]) / (nodes[indices + 1] - nodes[indices])
    result = np.zeros((len(points), len(nodes)))
    result[np.arange(len(points)), indices] = 1 - fraction
    result[np.arange(len(points)), indices + 1] = fraction
    return result


QUANTITIES = ("rho", "u", "v", "pressure", "temperature", "Y_He", "X_He", "theta",
              "pressure_closure_relative", "radial_velocity", "tangential_velocity",
              "vorticity_z", "density_gradient", "rho_air", "rho_He", "hg_alpha")
PANELS = [("rho", "Density [kg/m³]", "viridis"), ("pressure", "Pressure [Pa]", "magma"),
          ("temperature", "Temperature [K]", "inferno"), ("X_He", "Helium mole fraction", "viridis"),
          ("vorticity_z", "Broken DG vorticity [1/s]", "RdBu_r"), ("hg_alpha", "HG blending", "cividis")]


def metadata(run):
    text = (run / "run_parameters.txt").read_text()
    nx, ny = map(int, re.search(r"Mesh\s*:\s*(\d+) x (\d+)", text).groups())
    degree = int(re.search(r"Degree\s*:\s*(\d+)", text)[1])
    lower, upper = map(float, re.search(r"Domain.*?:\s*\[([^,]+),\s*([^\]]+)\]", text).groups())
    mode, amplitude = re.search(r"Mode / a0\s*:\s*(\d+) / ([\deE.+-]+)", text).groups()
    air_r = float(re.search(r"Air gamma,R\s*:\s*[^,]+,\s*([\deE.+-]+)", text)[1])
    he_r = float(re.search(r"He gamma,R\s*:\s*[^,]+,\s*([\deE.+-]+)", text)[1])
    radius = float(re.search(r"radius <= ([\deE.+-]+)", text)[1])
    poly = Legendre.basis(degree)
    nodes = np.r_[-1., poly.deriv().roots(), 1.]
    weights = 2 / (degree * (degree + 1) * poly(nodes)**2)
    return dict(nx=nx, ny=ny, degree=degree, n=degree + 1, lower=lower, upper=upper,
                hx=(upper - lower) / nx, hy=(upper - lower) / ny, nodes=nodes, weights=weights,
                mode=int(mode), amplitude=float(amplitude), air_R=air_r, he_R=he_r,
                analysis_radius=radius, mpi_ranks=int(re.search(r"MPI ranks\s*:\s*(\d+)", text)[1]))


def load_fields(run, stem, grid, source="auto"):
    """Reassemble whole DG elements; independent face nodes remain independent."""
    nx, ny, n = (grid[k] for k in ("nx", "ny", "n"))
    pvtu = run / (stem + ".pvtu")
    fields = {q: np.empty((nx * ny, n, n)) for q in QUANTITIES}
    if source == "vtk" or (source == "auto" and pvtu.exists()):
        pieces = ET.parse(pvtu).getroot().findall(".//Piece")
        if len(pieces) != grid["mpi_ranks"] or len({p.get("Source") for p in pieces}) != len(pieces):
            raise ValueError(f"Wrong MPI inventory: {pvtu}")
        seen = np.zeros(nx * ny, dtype=int); time = None
        for piece in pieces:
            path = run / piece.get("Source")
            points, values, current, cells = read_vtu_shard(path, set(QUANTITIES))
            if current is None or (time is not None and abs(time - current) > 1e-13):
                raise ValueError(f"VTK time mismatch: {path}")
            time = current
            if len(points) % (n * n) or set(values) != set(QUANTITIES):
                raise ValueError(f"Missing DG points/fields: {path}")
            coordinates = points.reshape(-1, n, n, 3)
            ex = np.rint((coordinates[:, 0, 0, 0] - grid["lower"]) / grid["hx"]).astype(int)
            ey = np.rint((coordinates[:, 0, 0, 1] - grid["lower"]) / grid["hy"]).astype(int)
            if np.any(ex < 0) or np.any(ex >= nx) or np.any(ey < 0) or np.any(ey >= ny):
                raise ValueError(f"Element outside fixed Cartesian mesh: {path}")
            if cells != len(ex) * (n - 1)**2:
                raise ValueError(f"Wrong VTK visualization cell count: {path}")
            for dim, ids, width in [(0, ex, grid["hx"]), (1, ey, grid["hy"])]:
                expected = grid["lower"] + width * (ids[:, None] + (grid["nodes"] + 1) / 2)
                expected = expected[:, None, :] if dim == 0 else expected[:, :, None]
                if not np.allclose(coordinates[..., dim], expected, atol=1e-12, rtol=0):
                    raise ValueError(f"Invalid tensor LGL coordinates: {path}")
            ids = ey * nx + ex; np.add.at(seen, ids, 1)
            for name in QUANTITIES:
                fields[name][ids] = values[name].reshape(-1, n, n)
        if not np.all(seen == 1):
            raise ValueError("Missing or duplicate DG elements in PVTU")
        kind = "PVTU/VTU"
    else:
        with (run / (stem + "_manifest.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        data = np.concatenate([read_csv(run / row["file"]) for row in rows])
        data = data[np.lexsort((data["node"], data["global_element"]))]
        if not (len(data) == nx * ny * n * n
                and np.array_equal(data["global_element"], np.repeat(np.arange(nx * ny), n * n))
                and np.array_equal(data["node"], np.tile(np.arange(n * n), nx * ny))):
            raise ValueError("Snapshot CSV has missing, duplicated or mismatched DG nodes; use complete VTK if available")
        if not np.allclose(data["time_s"], data["time_s"][0], atol=1e-13, rtol=0):
            raise ValueError("CSV time mismatch")
        time = float(data["time_s"][0]); kind = "CSV"
        for name in QUANTITIES: fields[name] = data[name].reshape(nx * ny, n, n)
    if any(not np.isfinite(v).all() for v in fields.values()):
        raise ValueError("Nonfinite full-field values")
    if any(fields[q].min() <= 0 for q in ("rho", "pressure", "temperature", "theta")):
        raise ValueError("Nonpositive saved thermodynamic state")
    fields["pressure_eos"] = fields["temperature"] * (grid["air_R"] * fields["rho_air"] + grid["he_R"] * fields["rho_He"])
    closure_error = float(np.max(abs(fields["pressure_eos"] / fields["pressure"] - 1 - fields["pressure_closure_relative"])))
    if closure_error > 1e-10: raise ValueError("Saved closure disagrees with EOS pressure reconstructed from T and partial densities")
    mass = grid["hx"] * grid["hy"] / 4 * np.einsum("eji,j,i->", fields["rho_He"], grid["weights"], grid["weights"])
    return fields, time, dict(source=kind, nodes=nx * ny * n * n, elements=nx * ny,
                              helium_mass_per_length=float(mass), closure_consistency_max=closure_error)


def render_fields(fields, grid, pixels):
    evaluation = linear_basis(grid["nodes"], -1 + (2 * np.arange(pixels) + 1) / pixels)
    images = {}
    for name in [p[0] for p in PANELS] + ["pressure_eos", "pressure_closure_relative"]:
        image = np.einsum("aj,ejk,bk->eab", evaluation, fields[name], evaluation, optimize=True)
        image = image.reshape(grid["ny"], grid["nx"], pixels, pixels).transpose(0, 2, 1, 3)
        images[name] = image.reshape(grid["ny"] * pixels, grid["nx"] * pixels)
    edges_x = np.linspace(grid["lower"], grid["upper"], grid["nx"] * pixels + 1) * 1e3
    edges_y = np.linspace(grid["lower"], grid["upper"], grid["ny"] * pixels + 1) * 1e3
    return edges_x, edges_y, images


def crop_images(x, y, images, zoom):
    if not zoom: return x, y, images
    a, b = max(0, np.searchsorted(x, -zoom * 1e3) - 1), min(len(x) - 1, np.searchsorted(x, zoom * 1e3))
    c, d = max(0, np.searchsorted(y, -zoom * 1e3) - 1), min(len(y) - 1, np.searchsorted(y, zoom * 1e3))
    return x[a:b + 1], y[c:d + 1], {k: v[c:d, a:b].copy() for k, v in images.items()}


def draw_interface(ax, interface):
    x, y = interface["x_m"] * 1e3, interface["y_m"] * 1e3
    ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color="white", lw=.7)


def limits(name, bounds):
    if name in ("X_He", "hg_alpha"): return 0, 1
    lo, hi = bounds[name]
    if name in ("vorticity_z", "pressure_closure_relative"):
        value = max(abs(lo), abs(hi), 1e-12); return -value, value
    if name in ("pressure", "pressure_eos"):
        lo = min(bounds["pressure"][0], bounds["pressure_eos"][0])
        hi = max(bounds["pressure"][1], bounds["pressure_eos"][1])
    if hi == lo: hi = lo + max(abs(lo) * 1e-12, 1e-12)
    return lo, hi


def field_plot(snapshot, bounds, output, filename=None, full=False):
    x, y, images = snapshot["full" if full else "view"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for ax, (name, label, cmap) in zip(axes.flat, PANELS):
        lo, hi = limits(name, bounds)
        artist = ax.pcolormesh(x, y, images[name], shading="flat", cmap=cmap, vmin=lo, vmax=hi)
        draw_interface(ax, snapshot["interface"])
        ax.set(title=label, xlabel="x [mm]", ylabel="y [mm]", aspect="equal")
        ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1])
        fig.colorbar(artist, ax=ax, shrink=.8)
    fig.suptitle(f'Cartesian 2D implosion · t={snapshot["time"]*1e6:g} μs · fixed colour limits\n'
                 'LGL subcell bilinear display, separate DG traces; white: outermost XHe=0.5 crossing')
    fig.savefig(output / (filename or snapshot["stem"] + "_fields.png"), dpi=180)
    plt.close(fig)


def ray_geometry(grid):
    angles = np.unique([0., np.pi / (2 * grid["mode"]), np.pi / grid["mode"], np.pi / 4, np.pi])
    result = []
    for angle in angles:
        cosine, sine = np.cos(angle), np.sin(angle)
        if abs(cosine) < 1e-13: cosine = 0.
        if abs(sine) < 1e-13: sine = 0.
        crossings = [0., grid["analysis_radius"]]
        for direction, count, width in [(cosine, grid["nx"], grid["hx"]), (sine, grid["ny"], grid["hy"])]:
            if direction:
                r = (grid["lower"] + width * np.arange(count + 1)) / direction
                crossings.extend(r[(r > 1e-13) & (r < grid["analysis_radius"] - 1e-13)])
        crossings = sorted(crossings); breaks = [crossings[0]]
        for radius in crossings[1:]:
            if radius - breaks[-1] > 1e-12: breaks.append(radius)
        segments = []
        for low, high in zip(breaks[:-1], breaks[1:]):
            mid = .5 * (low + high)
            logical = np.array([(mid * cosine - grid["lower"]) / grid["hx"],
                                (mid * sine - grid["lower"]) / grid["hy"]])
            logical = np.where(abs(logical - np.rint(logical)) < 1e-11, np.rint(logical), logical)
            ix, iy = np.floor(logical).astype(int)
            radius = list(np.linspace(low, high, 9))
            for direction, cell, width in [(cosine, ix, grid["hx"]), (sine, iy, grid["hy"])]:
                if direction:
                    nodal_r = (grid["lower"] + width * (cell + (grid["nodes"] + 1) / 2)) / direction
                    radius.extend(nodal_r[(nodal_r > low + 1e-13) & (nodal_r < high - 1e-13)])
            radius = np.unique(radius)
            xi = 2 * (radius * cosine - (grid["lower"] + ix * grid["hx"])) / grid["hx"] - 1
            eta = 2 * (radius * sine - (grid["lower"] + iy * grid["hy"])) / grid["hy"] - 1
            if max(abs(xi).max(), abs(eta).max()) > 1 + 1e-10: raise ValueError("Ray left its Cartesian DG element")
            lx, ly = linear_basis(grid["nodes"], np.clip(xi, -1, 1)), linear_basis(grid["nodes"], np.clip(eta, -1, 1))
            segments.append((iy * grid["nx"] + ix, radius, np.einsum("kj,ki->kji", ly, lx)))
        result.append((angle, cosine, sine, segments))
    return result


def sample_rays(fields, geometry):
    result = []
    for angle, cosine, sine, segments in geometry:
        curves = []
        for element, radius, basis in segments:
            values = {q: np.einsum("kji,ji->k", basis, fields[q][element])
                      for q in ("rho", "pressure", "temperature", "Y_He", "theta", "u", "v")}
            values["ur"] = cosine * values.pop("u") + sine * values.pop("v")
            curves.append((radius, values))
        result.append((angle, curves))
    return result


def ray_plots(snapshots, output, radius):
    specs = [("rho", "Density [kg/m³]", 1), ("ur", "Radial velocity [m/s]", 1),
             ("pressure", "Pressure [bar]", 1e-5), ("temperature", "Temperature [K]", 1),
             ("Y_He", "Helium mass fraction", 1), ("theta", "Independent θ", 1)]
    bounds = {q: (min(v[q].min() for s in snapshots for _, curves in s["rays"] for _, v in curves),
                  max(v[q].max() for s in snapshots for _, curves in s["rays"] for _, v in curves)) for q, _, _ in specs}
    for snapshot in snapshots:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        for ax, (name, label, scale) in zip(axes.flat, specs):
            for k, (angle, curves) in enumerate(snapshot["rays"]):
                for j, (r, values) in enumerate(curves):
                    ax.plot(r * 1e3, values[name] * scale, color=f"C{k}", lw=1,
                            label=f"{angle * 180/np.pi:g}°" if j == 0 else None)
            lo, hi = bounds[name]; pad = max((hi - lo) * .04, abs(hi) * 1e-6, 1e-8)
            ax.set(xlim=(0, radius * 1e3), ylim=((lo - pad) * scale, (hi + pad) * scale),
                   xlabel="Radius [mm]", ylabel=label)
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Saved DG fields · t={snapshot["time"]*1e6:g} μs · common axes\n'
                     'LGL subcell bilinear sampling; both DG endpoint traces retained; grid-aligned rays take the positive transverse trace')
        fig.savefig(output / (snapshot["stem"] + "_rays.png"), dpi=180); plt.close(fig)


def history_details(run, output, grid):
    h = read_csv(run / "imploding_shock_bubble_2d_mpi_history.csv"); t = h["time_s"] * 1e6
    forced = grid["amplitude"] != 0
    # A circular input has no prescribed modal phase or nonzero amplitude scale.
    crossing = np.flatnonzero(h["mode_cosine"][:-1] * h["mode_cosine"][1:] < 0) if forced else []
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    scale = 1 / grid["amplitude"] if forced else 1e3
    normalization = " / prescribed a0" if forced else " coefficient"
    axes[0].plot(t, h["mode_cosine"] * scale, label="cosine" + normalization)
    axes[0].plot(t, h["mode_sine"] * scale, "--", label="sine" + normalization)
    axes[0].axhline(0, color="black", lw=.6)
    axes[0].set_ylabel("Signed coefficients / a0" if forced else "Signed coefficients [mm]")
    axes[1].plot(t, h["mode_amplitude"] * 1e3, label="sqrt(cos²+sin²)")
    axes[1].axhline(grid["amplitude"] * 1e3, color="grey", ls="--", label="prescribed initial amplitude")
    axes[1].set_ylabel("Modal magnitude [mm]")
    axes[2].plot(t, h["mode_amplitude_over_radius"], label="modal magnitude / mean radius")
    axes[2].set_ylabel("Relative amplitude"); axes[2].set_xlabel("Time [μs]")
    for ax in axes:
        for k in crossing: ax.axvspan(t[k], t[k+1], color="gold", alpha=.25)
        ax.legend(); ax.grid(alpha=.2)
    description = "gold: recorded sign-change brackets" if forced else "a0=0; no amplitude normalization or prescribed modal phase"
    fig.suptitle(f'm={grid["mode"]} interface Fourier diagnostic · {description}')
    fig.savefig(output / "mode_history.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    axes[0, 0].plot(t, h["pressure_closure_relative_max"] * 100); axes[0, 0].set_ylabel("Pressure closure maximum [%]")
    axes[0, 1].plot(t, h["helium_mass_relative_change"], label="He mass relative change")
    axes[0, 1].plot(t, h["helium_mean_redistributed_per_length"] / h["helium_mass_per_length"][0], label="cumulative positive mean change / initial He mass")
    axes[0, 1].set_ylabel("Relative mass quantities"); axes[0, 1].legend(fontsize=8)
    axes[1, 0].semilogy(t, h["hg_alpha_mean"], label="HG mean"); axes[1, 0].semilogy(t, h["hg_alpha_max"], label="HG maximum")
    axes[1, 0].set_ylabel("HG blending"); axes[1, 0].legend()
    axes[1, 1].plot(t, h["positivity_changed_elements"]); axes[1, 1].set_ylabel("Cumulative positivity stage-element changes")
    axes[2, 0].plot(t, h["abs_vorticity_integral"]); axes[2, 0].set_ylabel("Integral |ωz| [m²/s]")
    axes[2, 1].plot(t, h["enstrophy"]); axes[2, 1].set_ylabel("0.5 integral ωz² [m²/s²]")
    for ax in axes.flat: ax.set_xlabel("Time [μs]"); ax.grid(alpha=.2)
    fig.suptitle("Numerical diagnostics · vorticity is a broken DG derivative, excluding face-jump distributions")
    fig.savefig(output / "numerical_diagnostics.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, name, unit in zip(axes, ["total_mass_change_per_length", "energy_change_per_length"], ["Mass change [kg/m]", "Energy change [J/m]"]):
        ax.plot(t, h[name]); ax.set(xlabel="Time [μs]", ylabel=unit); ax.grid(alpha=.2)
    fig.suptitle("Open-domain integral changes · these are not conservation residuals")
    fig.savefig(output / "open_domain_changes.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    for ax, prefix, unit, scale in zip(axes, ["rho", "pressure", "temperature"], ["Density [kg/m³]", "Pressure [bar]", "Temperature [K]"], [1, 1e-5, 1]):
        ax.plot(t, h[prefix + "_min"] * scale, label="minimum"); ax.plot(t, h[prefix + "_max"] * scale, label="maximum")
        ax.set_ylabel(unit); ax.legend(); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Time [μs]")
    fig.savefig(output / "state_extrema.png", dpi=180); plt.close(fig)
    return [[float(t[k]), float(t[k+1])] for k in crossing]


def evolution_plots(snapshots, bounds, output, grid):
    for name, label, cmap in PANELS[:5]:
        columns = 3; rows = (len(snapshots) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(13, 4.1 * rows + .6), sharex=True, sharey=True,
                                 squeeze=False, constrained_layout=True)
        lo, hi = limits(name, bounds)
        for ax, snapshot in zip(axes.flat, snapshots):
            x, y, images = snapshot["view"]
            artist = ax.pcolormesh(x, y, images[name], shading="flat", cmap=cmap, vmin=lo, vmax=hi)
            draw_interface(ax, snapshot["interface"])
            ax.set(title=f'{snapshot["time"]*1e6:g} μs', aspect="equal", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        for ax in axes.flat[len(snapshots):]: ax.set_visible(False)
        for ax in axes[-1]: ax.set_xlabel("x [mm]")
        for ax in axes[:, 0]: ax.set_ylabel("y [mm]")
        fig.colorbar(artist, ax=axes, label=label, shrink=.85)
        initial_shape = "perturbed" if grid["amplitude"] != 0 else "initially circular"
        fig.suptitle(f"Cartesian {initial_shape} implosion · shared colour limits · outermost XHe=0.5 envelope")
        fig.savefig(output / (name + "_evolution.png"), dpi=180); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    for snapshot in snapshots:
        d = snapshot["interface"]; phi = np.r_[d["angle_rad"], 2*np.pi] * 180 / np.pi
        r = np.r_[d["radius_m"], d["radius_m"][0]]; mean = np.mean(d["radius_m"])
        for ax, value in zip(axes, [r * 1e3, (r - mean) * 1e3, (r - mean) / mean]):
            ax.plot(phi, value, label=f'{snapshot["time"]*1e6:g} μs')
    for ax, label in zip(axes, ["Interface radius [mm]", "Radius minus mean [mm]", "(Radius − mean) / mean"]):
        ax.set(ylabel=label, xlim=(0, 360)); ax.grid(alpha=.2)
    axes[0].legend(ncol=3, fontsize=8); axes[-1].set_xlabel("Polar angle [degrees]")
    angular_note = ("the imposed m-mode is physical; angular spread is not purely grid error"
                    if grid["amplitude"] != 0 else "a0=0; angular variations include grid and sampling effects")
    fig.suptitle("Angular interface shape · " + angular_note)
    fig.savefig(output / "interface_angular_modes.png", dpi=180); plt.close(fig)


def closure_plot(snapshot, bounds, output):
    x, y, images = snapshot["view"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax, name, title, cmap, scale in zip(axes, ["pressure", "pressure_eos", "pressure_closure_relative"],
            ["pθ [bar]", "pEOS [bar]", "Signed pressure closure [%]"], ["magma", "magma", "RdBu_r"], [1e-5, 1e-5, 100]):
        lo, hi = limits(name, bounds)
        artist = ax.pcolormesh(x, y, images[name] * scale, shading="flat", cmap=cmap, vmin=lo*scale, vmax=hi*scale)
        draw_interface(ax, snapshot["interface"])
        ax.set(title=title, xlabel="x [mm]", ylabel="y [mm]", aspect="equal", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        fig.colorbar(artist, ax=ax, shrink=.8)
    fig.suptitle(f'Final pressure closure · t={snapshot["time"]*1e6:g} μs · pEOS recovered from T and partial densities')
    fig.savefig(output / "pressure_closure_final.png", dpi=180); plt.close(fig)


def final_interface_plot(snapshot, bounds, output):
    x, y, images = snapshot["view"]
    maximum = max(float(np.max(abs(images["vorticity_z"]))), 1e-12)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax, name, title, cmap, scale in zip(axes, ["vorticity_z", "hg_alpha", "pressure_closure_relative"],
            ["Broken DG vorticity [1/s]", "HG blending", "Signed pressure closure [%]"], ["RdBu_r", "cividis", "RdBu_r"], [1, 1, 100]):
        low, high = (-maximum, maximum) if name == "vorticity_z" else limits(name, bounds)
        image = ax.pcolormesh(x, y, images[name] * scale, shading="flat", cmap=cmap, vmin=low*scale, vmax=high*scale)
        draw_interface(ax, snapshot["interface"])
        ax.set(title=title, xlabel="x [mm]", ylabel="y [mm]", aspect="equal", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        fig.colorbar(image, ax=ax, shrink=.8)
    fig.suptitle(f'Interface diagnostics · t={snapshot["time"]*1e6:g} μs\n'
                 'Vorticity colour limit uses this frame; evolution panels use a shared limit across all selected times')
    fig.savefig(output / "final_interface_diagnostics.png", dpi=180); plt.close(fig)
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Solver output or batch directory")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--frames", help="Comma-separated indices or all; default: final snapshot")
    parser.add_argument("--zoom", type=float, default=.065, help="Plot half-width in metres, 0 for full box")
    parser.add_argument("--source", choices=["auto", "vtk", "csv"], default="auto", help="auto prefers complete native PVTU/VTU")
    parser.add_argument("--pixels-per-element", type=int, default=4, help="Elementwise rendering samples, not extra solver resolution")
    parser.add_argument("--evolution-frames", help="Indices for evolution panels and segmented native-DG rays")
    args = parser.parse_args()
    if not np.isfinite(args.zoom) or args.zoom < 0 or args.pixels_per_element < 2: parser.error("Invalid rendering window or samples")
    run = args.run
    if not (run / "imploding_shock_bubble_2d_mpi_history.csv").exists():
        matches = list(run.rglob("imploding_shock_bubble_2d_mpi_history.csv"))
        if len(matches) != 1: parser.error("Expected a unique run history")
        run = matches[0].parent
    output = args.output_dir or args.run / "plots"; output.mkdir(parents=True, exist_ok=True)
    grid = metadata(run); history = read_csv(run / "imploding_shock_bubble_2d_mpi_history.csv")
    history_plots(run, output, grid); interface_plots(run, output)
    brackets = history_details(run, output, grid)
    indices = sorted({int(p.stem.split("_")[2]) for p in run.glob("imploding_bubble_*.pvtu")}
                     | {int(p.name.split("_")[2]) for p in run.glob("imploding_bubble_*_manifest.csv")})
    if not indices:
        print("No full-field snapshots; history and interface plots written.", flush=True)
        return
    selected = set(indices if args.frames == "all" else map(int, args.frames.split(",")) if args.frames else indices[-1:])
    evolution = set(map(int, args.evolution_frames.split(","))) if args.evolution_frames else set()
    if not (selected | evolution).issubset(indices): parser.error("Requested snapshot index is absent")
    geometry = ray_geometry(grid); snapshots = []; validation = []
    bounds = {name: [np.inf, -np.inf] for name in [p[0] for p in PANELS] + ["pressure_eos", "pressure_closure_relative"]}
    for index in sorted(selected | evolution):
        stem = f"imploding_bubble_{index:04d}"
        fields, time, report = load_fields(run, stem, grid, args.source)
        h = history[np.argmin(abs(history["time_s"] - time))]
        if abs(h["time_s"] - time) > 1e-12: raise ValueError("No matching snapshot history row")
        report.update(index=index, time_us=float(time*1e6), helium_mass_relative_disagreement=float(report["helium_mass_per_length"] / h["helium_mass_per_length"] - 1))
        if abs(report["helium_mass_relative_disagreement"]) > 1e-9: raise ValueError("DG quadrature He mass disagrees with history")
        interface = read_csv(run / (stem + "_interface.csv"))
        if not np.allclose(interface["time_s"], time, atol=1e-12, rtol=0): raise ValueError("Interface time mismatch")
        x, y, images = render_fields(fields, grid, max(grid["n"], args.pixels_per_element))
        for name, image in images.items():
            if not np.isfinite(image).all(): raise ValueError("Nonfinite rendered field")
            low, high = float(fields[name].min()), float(fields[name].max())
            tolerance = max(abs(low), abs(high), 1) * 1e-12
            if image.min() < low - tolerance or image.max() > high + tolerance: raise ValueError("Rendering introduced an extremum outside saved LGL values")
            bounds[name][0] = min(bounds[name][0], low); bounds[name][1] = max(bounds[name][1], high)
        snapshot = dict(index=index, stem=stem, time=time, interface=interface,
                        view=crop_images(x, y, images, args.zoom))
        if index in (min(selected | evolution), max(selected | evolution)): snapshot["full"] = (x, y, images)
        if index in evolution: snapshot["rays"] = sample_rays(fields, geometry)
        snapshots.append(snapshot); validation.append(report)
        print(f'Loaded {stem}: {report["source"]}, complete {report["elements"]} DG elements; He mass mismatch {report["helium_mass_relative_disagreement"]:.3g}', flush=True)
    for snapshot in snapshots:
        if snapshot["index"] in selected: field_plot(snapshot, bounds, output)
    field_plot(snapshots[0], bounds, output, "initial_full_domain_fields.png" if snapshots[0]["time"] == 0 else "first_selected_full_domain_fields.png", full=True)
    field_plot(snapshots[-1], bounds, output, "final_full_domain_fields.png" if snapshots[-1]["index"] == indices[-1] else "last_selected_full_domain_fields.png", full=True)
    closure_plot(snapshots[-1], bounds, output)
    final_vorticity_limit = final_interface_plot(snapshots[-1], bounds, output)
    if evolution:
        chosen = [s for s in snapshots if s["index"] in evolution]
        evolution_plots(chosen, bounds, output, grid); ray_plots(chosen, output, grid["analysis_radius"])
    summary = dict(source=str(run.resolve()), mesh=[grid["nx"], grid["ny"]], degree=grid["degree"],
        mpi_ranks=grid["mpi_ranks"], geometry="Cartesian x-y / cylindrical cross-section, not axisymmetric spherical geometry",
        mode=grid["mode"], prescribed_amplitude_m=grid["amplitude"], actual_times_us=[s["time"]*1e6 for s in snapshots],
        perturbation_prescribed=grid["amplitude"] != 0,
        mode_coefficient_display="normalized by a0" if grid["amplitude"] != 0 else "dimensional millimetres; a0=0",
        recorded_mode_sign_change_brackets_us=brackets, rendered_field_limits=bounds, snapshots=validation,
        final_interface_figure_vorticity_colour_limit=final_vorticity_limit,
        rendering="Piecewise bilinear within saved LGL subcells; no display extrema outside saved nodal ranges",
        note="No merging DG face traces or inter-element smoothing; radial segments retain both endpoint traces. "
             + ("Imposed angular differences are physical and not purely grid error." if grid["amplitude"] != 0
                else "No angular perturbation is prescribed; angular variations include grid and sampling effects."))
    (output / "plot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Plots written to {output}", flush=True)


if __name__ == "__main__": main()
