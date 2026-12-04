#!/usr/bin/env python3
"""PNG diagnostics for spherical implosion MPI batches and reference_v2.

Uses the existing raw-VTU reader from the spherical-Riemann plotter. CSV rays
are solver-provided cellwise trilinear samples, NOT duplicate-face LGL data.
They are drawn separately in each owning element; no spline is applied.
VTK centre planes retain native, element-local LGL traces (positive-side
ownership of the centre plane), without averaging across element faces.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from plot_3d_euler_spherical_riemann_mpi import configure_plot_style, read_vtu_shard

COLORS = ["#1670a6", "#ce532c"]
RAY_COLORS = ["#1670a6", "#d58019", "#3d9773"]
FIELDS = ["density", "radial_velocity", "pressure", "temperature"]
LABELS = [r"$\rho$ (kg m$^{-3}$)", r"$u_r$ (m s$^{-1}$)",
          r"$p$ (MPa)", "$T$ (K)"]
SCALES = [1., 1., 1e-6, 1.]
HALF = .1016


def one(root: Path, pattern: str) -> Path:
    paths = sorted(root.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} in {root}, got {len(paths)}")
    return paths[0]


def save(fig, directory: Path, name: str, dpi: int, note: str = ""):
    directory.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(.5, .012, note, ha="center", va="bottom", fontsize=8, color="#4a4a4a")
    fig.tight_layout(rect=(0, .043 if note else 0, 1, .95))
    fig.savefig(directory / (name + ".png"), dpi=dpi)
    plt.close(fig)
    print(f"Saved {directory.name}/{name}.png", flush=True)


def legend(ax, **kwargs):
    ax.legend(frameon=False, fontsize=8, **kwargs)


def time_axes(axes, start=10., end=200.):
    for ax in np.asarray(axes).flat:
        ax.set_xlim(start, end)
        ax.set_xlabel(r"Absolute time ($\mu$s)")


def nonzero(values):
    a = np.asarray(values, dtype=float).copy()
    a[a <= 0] = np.nan
    return a


@dataclass
class Run:
    folder: Path
    history: pd.DataFrame
    rays: dict[float, pd.DataFrame]
    shells: dict[float, pd.DataFrame]
    k: int
    n: int
    color: str
    output: Path

    @property
    def label(self):
        return rf"3D ${self.k}^3$, $N={self.n}$"

    @classmethod
    def load(cls, folder, output, color):
        path = one(folder, "spherical_implosion_3d_mpi_history.csv")
        h = pd.read_csv(path).sort_values("time").reset_index(drop=True)
        if np.any(np.diff(h.time) <= 0):
            raise ValueError(f"Non-increasing absolute times in {path}")
        rays, shells = {}, {}
        for p in sorted(path.parent.glob("implosion_*_rays.csv")):
            d = pd.read_csv(p).sort_values(["direction", "r"])
            t = float(d.time.iloc[0])
            if d.direction.nunique() != 26 or d.groupby("direction").size().nunique() != 1:
                raise ValueError(f"Incomplete direction inventory: {p}")
            r = d[d.direction == 0].r.to_numpy()
            if not np.allclose(d.r.to_numpy().reshape(26, -1), r, rtol=0, atol=1e-15):
                raise ValueError(f"Direction radii do not coincide: {p}")
            rays[t] = d
            shells[t] = pd.read_csv(p.with_name(p.name.replace("_rays", "_shells")))
        return cls(path.parent, h, rays, shells, int(h.num_elements_x.iloc[0]),
                   int(h.degree.iloc[0]), color, output)


class Reference:
    """Read only time slices needed for the figures, in bounded CSV chunks."""
    def __init__(self, directory: Path, times):
        path = one(directory, "reference_1d.csv")
        self.folder = path.parent
        self.h = pd.read_csv(path.with_name("reference_history.csv"))
        self.times = self.h.time.to_numpy()
        self.meta = {}
        with path.open() as f:
            for line in f:
                if not line.startswith("#"):
                    break
                if "=" in line:
                    k, v = line[1:].strip().split("=", 1)
                    try:
                        v = float(v)
                    except ValueError:
                        pass
                    self.meta[k] = v
        wanted = set()
        for t in times:
            i, j, _ = self.bracket(t)
            wanted.update([self.times[i], self.times[j]])
        columns = ["time", "r", *FIELDS, "Y_He", "theta", "coarse_density",
                   "coarse_radial_velocity", "coarse_pressure", "coarse_Y_He", "coarse_theta"]
        self.frames = {}
        for chunk in pd.read_csv(path, comment="#", usecols=columns, chunksize=100_000):
            keep = chunk[chunk.time.isin(wanted)]
            for t, d in keep.groupby("time"):
                self.frames.setdefault(t, []).append(d)
        self.frames = {t: pd.concat(v).sort_values("r") for t, v in self.frames.items()}
        if set(self.frames) != wanted:
            raise ValueError("Missing requested reference time slices")
        self.coarse = int(self.h.coarse_cells.iloc[0])
        self.fine = int(self.h.fine_cells.iloc[0])

    def bracket(self, t):
        if t < self.times[0] - 1e-15 or t > self.times[-1] + 1e-15:
            raise ValueError(f"Reference time out of range: {t}")
        j = np.clip(np.searchsorted(self.times, t, side="right"), 1, len(self.times)-1)
        i = j-1
        return i, j, np.clip((t-self.times[i])/(self.times[j]-self.times[i]), 0., 1.)

    def profile(self, t, radius, coarse=False):
        i, j, a = self.bracket(t)
        prefix = "coarse_" if coarse else ""
        out = {}
        for name in ["density", "radial_velocity", "pressure", "Y_He", "theta"]:
            samples = []
            for idx in [i, j]:
                d = self.frames[self.times[idx]]
                r = d.r.to_numpy()
                v = d[prefix+name].to_numpy()
                value = np.interp(radius, r, v)
                if name == "radial_velocity":
                    value = np.where(radius < r[0], v[0]*radius/r[0], value)
                samples.append(value)
            out[name] = (1-a)*samples[0]+a*samples[1]
        m = self.meta
        cv = ((1-out["Y_He"])*m["gas_constant"]/(m["gamma"]-1)
              +out["Y_He"]*m["gas_constant_helium"]/(m["gamma_helium"]-1))
        out["temperature"] = out["pressure"]*out["theta"]/(out["density"]*cv)
        return out


def ray_segments(ax, run, d, name, scale=1., **style):
    """Connect within the owning Cartesian element only; keep every CSV row."""
    r = d.r.to_numpy()
    direction = d[["dx", "dy", "dz"]].iloc[0].to_numpy()
    logical = (r[:, None]*direction + HALF)/(2*HALF)*run.k
    near = np.isclose(logical, np.rint(logical), rtol=0, atol=64*np.finfo(float).eps*run.k)
    logical = np.where(near, np.rint(logical), logical)
    ids = np.minimum(np.floor(logical).astype(int), run.k-1)
    breaks = np.flatnonzero(np.any(np.diff(ids, axis=0) != 0, axis=1))+1
    values = d[name].to_numpy()*scale
    parts = [np.column_stack((r[s]*1e3, values[s]))
             for s in np.split(np.arange(len(r)), breaks)]
    collection = LineCollection(parts, **style)
    ax.add_collection(collection)
    ax.update_datalim(np.column_stack((r*1e3, values)))
    ax.autoscale_view()


def radii_plot(runs, ref, output, dpi):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7), sharex=True)
    for ax, front in zip(axes, ["inward", "outward"]):
        for run in runs:
            h = run.history
            ax.plot(h.time*1e6, nonzero(h[front+"_radius"])*1e3, ".-", color=run.color,
                    ms=3, lw=1.2, label=run.label)
        ax.plot(ref.h.time*1e6, nonzero(ref.h["coarse_"+front+"_radius"])*1e3,
                "--", color=".5", lw=1.4, label=f"1D {ref.coarse}")
        ax.plot(ref.h.time*1e6, nonzero(ref.h[front+"_radius"])*1e3,
                color="#202328", lw=1.5, label=f"1D {ref.fine}")
        ax.set_ylabel(front.capitalize()+" radius (mm)")
        ax.set_ylim(bottom=0)
    legend(axes[0], ncol=2)
    time_axes(axes)
    fig.suptitle("Reported inward / outward front-radius proxies")
    save(fig, output, "01_front_radii", dpi,
         "Zero means unresolved (curve broken). Nonzero candidates can include secondary features; check the radial profiles.")


def core_plots(runs, ref, output, dpi):
    h1 = ref.h
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for run in runs:
        h = run.history
        resolved = (h.core_nodes > 0)&(h.core_quadrature_volume > 0)
        p = h.core_pressure_mean.where(resolved)
        rp = h.reference_core_pressure_mean.where(resolved)
        axes[0].plot(h.time*1e6, p/1e6, color=run.color, label=run.label)
        axes[0].plot(h.time*1e6, rp/1e6, ":", color=run.color,
                     label=f"1D {ref.fine} at {run.k}$^3$ quadrature")
        peak = p.idxmax()
        axes[0].plot(h.time.iloc[peak]*1e6, p.iloc[peak]/1e6, "o", color=run.color, ms=5)
        axes[1].plot(h.time*1e6, 100*(p-rp)/rp, color=run.color, label=run.label)
    axes[0].plot(h1.time*1e6, h1.core_pressure_mean_coarse/1e6, "--", color=".5",
                 label=f"1D {ref.coarse}: spherical volume")
    axes[0].plot(h1.time*1e6, h1.core_pressure_mean/1e6, color="k", lw=1.5,
                 label=f"1D {ref.fine}: spherical volume")
    peak = h1.core_pressure_mean.idxmax()
    axes[0].plot(h1.time.iloc[peak]*1e6, h1.core_pressure_mean.iloc[peak]/1e6, "o", color="k", ms=5)
    axes[0].set_ylabel("Core mean pressure (MPa)")
    axes[1].set_ylabel("3D minus matched 1D (%)")
    axes[1].axhline(0, color=".6", lw=.8)
    legend(axes[0], ncol=2)
    time_axes(axes)
    fig.suptitle("Fixed core, radius 12.7 mm: mean pressure and matched-quadrature error")
    save(fig, output, "02_core_pressure", dpi,
         "Dots mark sampled maxima. Dotted references use each 3D run's own LGL quadrature, not the exact sphere volume.")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    for run in runs:
        h = run.history
        ok = (h.core_nodes > 0)&(h.core_quadrature_volume > 0)
        for ax, key in [(axes[0, 0], "core_total_energy"), (axes[0, 1], "core_internal_energy")]:
            ax.plot(h.time*1e6, h[key].where(ok), color=run.color, label=run.label)
        axes[0, 0].plot(h.time*1e6, h.reference_core_total_energy.where(ok), ":", color=run.color,
                        label=f"1D at {run.k}$^3$ quadrature")
        axes[1, 0].plot(h.time*1e6, 100*(h.core_total_energy/h.reference_core_total_energy-1),
                        color=run.color, label=run.label)
        axes[1, 1].plot(h.time*1e6, (h.core_total_energy-h.core_internal_energy).where(ok),
                        color=run.color, label=run.label)
    axes[0, 0].plot(h1.time*1e6, h1.core_total_energy_coarse, "--", color=".5", label=f"1D {ref.coarse} spherical")
    axes[0, 0].plot(h1.time*1e6, h1.core_total_energy, color="k", label=f"1D {ref.fine} spherical")
    axes[0, 1].plot(h1.time*1e6, h1.core_internal_energy, color="k", label=f"1D {ref.fine} spherical")
    axes[1, 1].plot(h1.time*1e6, h1.core_total_energy-h1.core_internal_energy, color="k", label=f"1D {ref.fine} spherical")
    for ax, title, ylabel in zip(axes.flat,
            ["Total energy", "Internal energy", "Total-energy error, matched quadrature", "Kinetic energy in core"],
            ["Energy (J)", "Energy (J)", "Relative difference (%)", "Energy (J)"]):
        ax.set_title(title); ax.set_ylabel(ylabel)
    legend(axes[0, 0], loc="upper left"); legend(axes[0, 1]); legend(axes[1, 1])
    axes[1, 0].axhline(0, color=".6", lw=.8)
    time_axes(axes)
    fig.suptitle("Energy concentration and release in the fixed 12.7 mm core")
    save(fig, output, "03_core_energy", dpi,
         "The 1D spherical integral and 3D LGL-truncated sphere have different integration volumes.")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, run in enumerate(runs):
        h = run.history.iloc[0]; exact = 4*np.pi*h.core_radius**3/3
        values = [h.core_quadrature_volume*1e6, 100*(h.core_quadrature_volume/exact-1), h.core_nodes]
        for ax, value in zip(axes, values):
            ax.bar(i, value, color=run.color, width=.55)
            ax.annotate(f"{value:.4g}", (i, value), xytext=(0, 4 if value >= 0 else -12),
                        textcoords="offset points", ha="center", fontsize=9)
    for ax, title in zip(axes, ["LGL core volume (cm³)", "Volume error (%)", "Core LGL node count"]):
        ax.set_title(title)
        ax.set_xticks(range(len(runs)), [f"{r.k}³" for r in runs])
        ax.margins(y=.25)
    axes[0].axhline(float(h1.core_volume.iloc[0])*1e6, color="k", ls="--", label="Exact sphere")
    legend(axes[0]); axes[1].axhline(0, color=".5", lw=.8)
    fig.suptitle("Is the fixed central statistics region resolved?")
    save(fig, output, "04_core_quadrature", dpi,
         "Node counts include independent DG face traces. The volume and node count are constant during each run.")


def profiles(run, ref, times, dpi):
    for t in times:
        data = run.rays[t]
        base = data[data.direction == 0]
        r = base.r.to_numpy()
        coarse = ref.profile(t, r, coarse=True)
        fine = ref.profile(t, r)
        for name in FIELDS:
            if not np.allclose(fine[name], base["reference_"+name], rtol=2e-11, atol=2e-8):
                raise ValueError(f"Reference interpolation mismatch for {name} at {t}")
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for ax, name, scale, ylabel in zip(axes.flat, FIELDS, SCALES, LABELS):
            ax.plot(r*1e3, coarse[name]*scale, "--", color=".5", label=f"1D {ref.coarse}", lw=1.2)
            ax.plot(r*1e3, base["reference_"+name]*scale, color="#202328", label=f"1D {ref.fine}", lw=1.4)
            for direction, label, color in zip([0, 6, 18], ["+x axis", "+xy face diagonal", "+xyz body diagonal"], RAY_COLORS):
                ray_segments(ax, run, data[data.direction == direction], name, scale,
                             colors=color, linewidths=1.25, label=label)
            ax.set_ylabel(ylabel); ax.set_xlabel("Radius (mm)"); ax.set_xlim(0, HALF*1e3)
            ax.axvline(12.7, color=".65", ls=":", lw=.7)
        legend(axes[0, 0], ncol=2)
        fig.suptitle(f"{run.label}: radial structure at {t*1e6:g} μs (absolute)")
        save(fig, run.output, f"profiles_{t*1e6:08.3f}us", dpi,
             "Cellwise CSV ray samples; gaps at element changes, no spline. Dashed vertical line: fixed-core radius.")

    zoom_times = [times[2], times[3], times[-1]]
    fig, axes = plt.subplots(4, len(zoom_times), figsize=(13, 11), sharex=True, squeeze=False)
    for col, t in enumerate(zoom_times):
        d = run.rays[t]; base = d[d.direction == 0]; r = base.r.to_numpy()
        for row, (name, scale, label) in enumerate(zip(FIELDS, SCALES, LABELS)):
            ax = axes[row, col]
            ax.plot(r*1e3, base["reference_"+name]*scale, "k-", label=f"1D {ref.fine}", lw=1.2)
            for direction, color, title in zip([0, 6, 18], RAY_COLORS, ["Axis", "Face diagonal", "Body diagonal"]):
                ray_segments(ax, run, d[d.direction == direction], name, scale,
                             colors=color, linewidths=1.25, label=title)
            ax.set_xlim(0, 25.4)
            # Set y limits from the displayed central region, rather than the full ray.
            values = [d.loc[d.r <= .0254, name].to_numpy()*scale,
                      base.loc[base.r <= .0254, "reference_"+name].to_numpy()*scale]
            lo, hi = min(v.min() for v in values), max(v.max() for v in values)
            pad = max((hi-lo)*.08, abs(hi)*1e-4, 1e-10)
            ax.set_ylim(lo-pad, hi+pad)
            if col == 0: ax.set_ylabel(label)
            if row == 0: ax.set_title(f"{t*1e6:g} μs")
            if row == 3: ax.set_xlabel("Radius (mm)")
    legend(axes[0, 0], ncol=2)
    fig.suptitle(f"{run.label}: central density and temperature structure")
    save(fig, run.output, "profiles_core_zoom", dpi,
         "Actual stored times only. The innermost reference value is extended to r=0; radial velocity is constrained to zero there.")


def symmetry(run, times, dpi):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7), sharex=True)
    for t, color in zip(times, plt.cm.viridis(np.linspace(.08, .9, len(times)))):
        d = run.rays[t]
        r = d[d.direction == 0].r.to_numpy()
        for ax, name in zip(axes, ["pressure", "density"]):
            values = d[name].to_numpy().reshape(26, -1)
            scatter = 100*values.std(axis=0)/np.abs(values.mean(axis=0))
            ax.plot(r*1e3, scatter, color=color, label=f"{t*1e6:g} μs", lw=1.1)
            ax.set_ylabel(f"{name.capitalize()}: angular σ / mean (%)")
            ax.set_xlim(0, HALF*1e3)
    legend(axes[0], ncol=3)
    axes[1].set_xlabel("Radius (mm)")
    fig.suptitle(f"{run.label}: scatter across 26 directions at identical radii")
    save(fig, run.output, "symmetry_26_directions", dpi,
         "Population standard deviation of ray samples, not finite-shell standard deviation.")

    t = min(run.rays, key=lambda q: abs(q-run.history.loc[run.history.core_pressure_mean.idxmax(), "time"]))
    d = run.rays[t]; base = d[d.direction == 0]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for col, (positive, negative, name) in enumerate([(0, 1, "x"), (2, 3, "y"), (4, 5, "z")]):
        for row, (field, scale, label) in enumerate(zip(["density", "pressure"], [1, 1e-6], [LABELS[0], LABELS[2]])):
            ax = axes[row, col]
            ax.plot(base.r*1e3, base["reference_"+field]*scale, "k-", lw=1.1, label="1D fine")
            for dr, color, ls, sign in [(positive, "#1670a6", "solid", "+"), (negative, "#dc6739", "dashed", "−")]:
                ray_segments(ax, run, d[d.direction == dr], field, scale,
                             colors=color, linestyles=ls, linewidths=1.3, label=sign+name)
            ax.set_xlim(0, HALF*1e3)
            if row == 0: ax.set_title(f"±{name} axis")
            if col == 0: ax.set_ylabel(label)
            ax.set_xlabel("Radius (mm)")
            legend(ax)
    fig.suptitle(f"{run.label}: opposite-axis pairing at {t*1e6:g} μs, nearest stored core-pressure maximum")
    save(fig, run.output, "symmetry_opposite_axes", dpi,
         "Solid and dashed axis curves may overlap. This checks reflection symmetry, separately from axis/diagonal anisotropy.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    h = run.history
    for ax, keys, label in [
        (axes[0, 0], ["density_rms_error"], LABELS[0]),
        (axes[0, 1], ["pressure_rms_error"], "Pressure RMS error (Pa)"),
        (axes[1, 0], ["radial_velocity_rms_error", "tangential_rms", "tangential_max"], "Velocity (m/s)"),
        (axes[1, 1], ["temperature_rms_error"], "Temperature RMS error (K)")]:
        for key in keys: ax.plot(h.time*1e6, h[key], label=key)
        ax.set_ylabel(label); legend(ax)
    time_axes(axes)
    fig.suptitle(f"{run.label}: reference errors and tangential velocity")
    save(fig, run.output, "symmetry_error_history", dpi)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for t, color in zip(times, plt.cm.viridis(np.linspace(.08, .9, len(times)))):
        shell = run.shells[t]
        shell = shell[shell.quadrature_volume > 0]
        for ax, key, scale, label in zip(axes.flat,
                ["density_mean", "pressure_mean", "temperature_mean", "tangential_speed_mean"],
                [1, 1e-6, 1, 1], [LABELS[0], LABELS[2], LABELS[3], "Tangential speed (m/s)"]):
            # Scatter avoids connecting across empty shell bins.
            ax.scatter(shell.r_center*1e3, shell[key]*scale, s=9, color=color, label=f"{t*1e6:g} μs")
            ax.set_ylabel(label); ax.set_xlabel("Shell-centre radius (mm)"); ax.set_xlim(0, HALF*1e3)
    legend(axes[0, 0], ncol=3)
    fig.suptitle(f"{run.label}: physical-volume-weighted shell means")
    save(fig, run.output, "shell_means", dpi,
         "Only populated bins are shown. Shell standard deviations mix radial and angular variation; angular errors use ray plots.")


def diagnostics(run, dpi):
    h = run.history; t = h.time*1e6
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, keys, label in [
        (axes[0, 0], ["mass_rate", "outward_mass_flux", "mass_rate_balance"], "Mass rate (kg/s)"),
        (axes[0, 1], ["energy_rate", "outward_energy_flux", "energy_rate_balance"], "Energy rate (W)"),
        (axes[1, 0], ["mass_rate_balance"], "Mass rate balance (kg/s)"),
        (axes[1, 1], ["energy_rate_balance"], "Energy rate balance (W)"),
        (axes[2, 0], ["mass_change", "mass_air_change", "mass_helium_change"], "Mass change (kg)"),
        (axes[2, 1], ["energy_change"], "Energy change (J)")]:
        for key in keys: ax.plot(t, h[key], label=key, lw=1.1)
        ax.set_ylabel(label); legend(ax)
    time_axes(axes)
    fig.suptitle(f"{run.label}: open-boundary instantaneous budgets")
    save(fig, run.output, "diagnostics_budgets", dpi,
         "Balance = instantaneous volume rate + outward boundary flux. Raw mass/energy changes need not vanish.")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, lo, hi, scale, label in [
        (axes[0, 0], "rho_min", "rho_max", 1, LABELS[0]),
        (axes[0, 1], "pressure_min", "pressure_max", 1e-6, LABELS[2]),
        (axes[1, 0], "temperature_min", "temperature_max", 1, LABELS[3])]:
        ax.plot(t, h[lo]*scale, label="Minimum")
        ax.plot(t, h[hi]*scale, label="Maximum")
        ax.set_ylabel(label); legend(ax)
    for key in ["closure_relative_linf", "theta_rms_error", "Y_He_rms_error"]:
        axes[1, 1].plot(t, h[key], label=key)
    axes[1, 1].set_ylabel("Dimensionless consistency diagnostics"); legend(axes[1, 1])
    for key in ["positivity_limited", "positivity_failed", "rejected_attempts", "hllc_fallbacks"]:
        axes[2, 0].plot(t, h[key], label=key)
    axes[2, 0].set_ylabel("Reported counter"); legend(axes[2, 0])
    for key in ["alpha_max", "alpha_mean", "active_fraction"]:
        axes[2, 1].plot(t, h[key], label=key)
    axes[2, 1].set_ylabel("HG / FV activation"); legend(axes[2, 1])
    time_axes(axes)
    fig.suptitle(f"{run.label}: extrema, positivity, closure and shock capture")
    save(fig, run.output, "diagnostics_extrema_positivity", dpi,
         "Y_He = 0: composition diagnostics test pure-air preservation, not species diffusion. Counters retain the CSV convention.")


def centre_planes(run, pvtu, requested=None):
    """Element-local LGL plane extraction; no trace deduplication or smoothing."""
    if requested is None:
        requested = {"density", "pressure", "tangential_speed"}
    requested = set(requested)
    n = run.n+1
    nodes = (np.r_[-1., np.polynomial.legendre.Legendre.basis(run.n).deriv().roots(), 1.]+1)/2
    pieces = [p.attrib["Source"] for p in ET.parse(pvtu).findall(".//Piece")]
    if len(pieces) != int(run.history.mpi_ranks.iloc[0]) or len(set(pieces)) != len(pieces):
        raise ValueError("MPI piece inventory mismatch")
    definitions = [(2, 0, 1, "x", "y"), (1, 0, 2, "x", "z"), (0, 1, 2, "y", "z")]
    buffers = [{"xy": [], **{name: [] for name in requested}} for _ in definitions]
    seen = set(); time = None
    for filename in pieces:
        points, fields, tm, cells = read_vtu_shard(pvtu.with_name(filename), requested)
        if set(fields) != requested or tm is None or not all(np.isfinite(v).all() for v in fields.values()):
            raise ValueError(f"Missing/nonfinite plane data: {filename}")
        if time is not None and not np.isclose(tm, time, rtol=0, atol=1e-15):
            raise ValueError("Inconsistent MPI shard times")
        time = tm
        c = points.reshape(-1, n, n, n, 3)
        count = len(c)
        if cells != count*run.n**3: raise ValueError("Not native LGL tensor output")
        ids = np.rint((c[:, 0, 0, 0]+HALF)/(2*HALF)*run.k).astype(int)
        for dim in range(3):
            shape = [count, 1, 1, 1]; shape[3-dim] = n
            expected = -HALF+(2*HALF/run.k)*(ids[:, dim, None]+nodes)
            if not np.allclose(c[..., dim], expected.reshape(shape), rtol=0, atol=1e-12):
                raise ValueError(f"Non-tensor coordinates: {filename}")
        for ix, iy, iz in ids:
            code = int(ix+run.k*(iy+run.k*iz))
            if code in seen: raise ValueError("Duplicate element in MPI shards")
            seen.add(code)
        for buf, (normal, a, b, _, _) in zip(buffers, definitions):
            selected = ids[:, normal] == run.k//2
            # x is the fastest tensor direction; choose the lower face of
            # the positive-side element (the centre is an element boundary).
            index = [selected, slice(None), slice(None), slice(None)]
            index[3-normal] = 0
            index = tuple(index)
            plane = c[index]
            buf["xy"].append(plane[..., [a, b]].reshape(-1, n*n, 2).copy())
            for name in requested:
                buf[name].append(fields[name].reshape(-1, n, n, n)[index].reshape(-1, n*n).copy())
    if len(seen) != run.k**3: raise ValueError("Missing elements in MPI output")
    # Each native rectangle is triangulated inside its own DG element.
    triangles = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i
            triangles.extend([[a, a+1, a+n], [a+1, a+n+1, a+n]])
    triangles = np.asarray(triangles)
    result = []
    for buf, definition in zip(buffers, definitions):
        xy = np.concatenate(buf["xy"])
        if len(xy) != run.k**2: raise ValueError("Missing centre-plane elements")
        tri = (triangles[None, :, :]+np.arange(len(xy))[:, None, None]*(n*n)).reshape(-1, 3)
        points = xy.reshape(-1, 2)*1e3
        grid = mtri.Triangulation(points[:, 0], points[:, 1], triangles=tri)
        result.append((definition, grid, {k: np.concatenate(buf[k]).ravel() for k in requested}))
    return time, result


def plane_plots(run, dpi):
    paths = sorted(run.folder.glob("implosion_*.pvtu"))
    if not paths: return []
    # Only the available first/last full 3D fields are used; no fabricated
    # middle-time slices from shell/ray samples.
    selected = list(dict.fromkeys([paths[0], paths[-1]]))
    records = []
    for p in selected:
        print(f"Reading native planes: {p}", flush=True)
        t, planes = centre_planes(run, p)
        fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
        ranges = {}
        for row, (field, factor, label, cmap) in enumerate([
                ("pressure", 1e-6, LABELS[2], "magma"),
                ("density", 1., LABELS[0], "viridis"),
                ("tangential_speed", 1., "Tangential speed (m/s)", "inferno")]):
            lo = min(v[field].min() for _, _, v in planes)*factor
            hi = max(v[field].max() for _, _, v in planes)*factor
            if hi-lo < 1e-10: lo, hi = 0., max(hi, 1e-10)
            norm = Normalize(lo, hi); ranges[field] = [lo, hi]
            for col, (definition, grid, values) in enumerate(planes):
                ax = axes[row, col]
                artist = ax.tripcolor(grid, values[field]*factor, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
                ax.set_aspect("equal"); ax.grid(False)
                ax.set_xlim(-HALF*1e3, HALF*1e3); ax.set_ylim(-HALF*1e3, HALF*1e3)
                _, _, _, a, b = definition
                ax.set_xlabel(f"{a} (mm)"); ax.set_ylabel(f"{b} (mm)")
                if row == 0: ax.set_title(f"{a}{b} centre plane")
            fig.colorbar(artist, ax=list(axes[row]), shrink=.85, label=label, pad=.02)
        fig.suptitle(f"{run.label}: native-LGL centre planes at {t*1e6:g} μs (absolute)")
        fig.supxlabel("Shared colour scale across planes in each row; linear colour interpolation inside each element only.", fontsize=9)
        run.output.mkdir(parents=True, exist_ok=True)
        name = f"slices_{t*1e6:08.3f}us.png"
        fig.savefig(run.output/name, dpi=dpi); plt.close(fig)
        records.append({"time_us": t*1e6, "file": name, "color_ranges": ranges})
        print(f"Saved {run.output/name}", flush=True)
    return records


def comparison_profiles(runs, ref, times, output, dpi):
    for t in [times[2], times[3], times[-1]]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        base = runs[0].rays[t]; base = base[base.direction == 0]
        r = base.r.to_numpy(); coarse = ref.profile(t, r, True)
        for ax, field, factor, label in zip(axes.flat, FIELDS, SCALES, LABELS):
            ax.plot(r*1e3, coarse[field]*factor, "--", color=".5", label=f"1D {ref.coarse}")
            ax.plot(r*1e3, base["reference_"+field]*factor, "k-", lw=1.5, label=f"1D {ref.fine}")
            for run in runs:
                d = run.rays[t]
                values = d[field].to_numpy().reshape(26, -1)*factor
                ax.fill_between(r*1e3, values.min(axis=0), values.max(axis=0), color=run.color, alpha=.15)
                ray_segments(ax, run, d[d.direction == 0], field, factor,
                             colors=run.color, linewidths=1.4, label=run.label+" (+x)")
            ax.set_xlabel("Radius (mm)"); ax.set_ylabel(label); ax.set_xlim(0, HALF*1e3)
        legend(axes[0, 0], ncol=2)
        fig.suptitle(f"Grid comparison at the same absolute time: {t*1e6:g} μs")
        save(fig, output, f"comparison_profiles_{t*1e6:08.3f}us", dpi,
             "Shading: min/max across 26 directions at the same radius; coloured lines: cellwise +x samples.")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey="row")
    for col, t in enumerate([times[2], times[3], times[-1]]):
        for row, field in enumerate(["pressure", "density"]):
            ax = axes[row, col]
            for run in runs:
                d = run.rays[t]
                values = d[field].to_numpy().reshape(26, -1)
                scatter = 100*values.std(axis=0)/np.abs(values.mean(axis=0))
                ax.plot(d[d.direction == 0].r*1e3, scatter, color=run.color, label=run.label)
            if col == 0: ax.set_ylabel(field.capitalize()+": angular σ / mean (%)")
            if row == 0: ax.set_title(f"{t*1e6:g} μs")
            ax.set_xlabel("Radius (mm)"); ax.set_xlim(0, HALF*1e3)
    legend(axes[0, 0])
    fig.suptitle("Grid comparison: 26-direction scatter at identical radii")
    save(fig, output, "comparison_angular_scatter", dpi,
         "The y limits are shared within each row. Finite-shell standard deviations are not used as angular errors.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for run in runs:
        h = run.history
        for ax, field, factor, label in zip(axes.flat,
                ["density_rms_error", "pressure_rms_error", "temperature_rms_error", "tangential_rms"],
                [1., 1e-6, 1., 1.], ["Density RMS error (kg/m³)", "Pressure RMS error (MPa)",
                                     "Temperature RMS error (K)", "Tangential velocity RMS (m/s)"]):
            ax.plot(h.time*1e6, h[field]*factor, color=run.color, label=run.label)
            ax.set_ylabel(label)
    legend(axes[0, 0]); time_axes(axes)
    fig.suptitle("Grid comparison: volume-weighted errors and spherical symmetry")
    save(fig, output, "comparison_error_history", dpi,
         "CSV diagnostics on each run's LGL quadrature. These curves do not establish a global smooth-solution convergence order.")


def reference_plots(ref, times, output, dpi):
    h = ref.h
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), sharex=True)
    for key, coarse_key, ax, factor, label in [
        ("core_pressure_mean", "core_pressure_mean_coarse", axes[0], 1e-6, "Core mean pressure (MPa)"),
        ("core_total_energy", "core_total_energy_coarse", axes[1], 1., "Core total energy (J)"),
        ("core_internal_energy", None, axes[2], 1., "Core internal energy (J)")]:
        ax.plot(h.time*1e6, h[key]*factor, "k-", label=f"1D {ref.fine}")
        if coarse_key:
            ax.plot(h.time*1e6, h[coarse_key]*factor, "--", color=".5", label=f"1D {ref.coarse}")
        ax.set_ylabel(label); legend(ax)
    time_axes(axes, 0)
    fig.suptitle("1D reference: fixed-core pressure and energy (12.7 mm radius)")
    save(fig, output, "reference_core_pressure_energy", dpi,
         "Spherical-shell volume integration. Coarse internal energy is not provided in the history file.")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for t, color in zip(times, plt.cm.viridis(np.linspace(.08, .9, len(times)))):
        # Retain the stored reference radial resolution, rather than reducing
        # narrow centre peaks to the coarser 3D ray sampling interval.
        i, _, _ = ref.bracket(t)
        r = np.r_[0., ref.frames[ref.times[i]].r.to_numpy()]
        r = r[r <= HALF]
        fine, coarse = ref.profile(t, r), ref.profile(t, r, True)
        for ax, field, factor, label in zip(axes.flat, FIELDS, SCALES, LABELS):
            ax.plot(r*1e3, fine[field]*factor, color=color, label=f"{t*1e6:g} μs", lw=1.1)
            ax.plot(r*1e3, coarse[field]*factor, "--", color=color, lw=.75)
            ax.set_xlabel("Radius (mm)"); ax.set_ylabel(label); ax.set_xlim(0, HALF*1e3)
    legend(axes[0, 0], ncol=3)
    fig.suptitle(f"Independent 1D reference: {ref.fine} (solid) / {ref.coarse} (dashed)")
    save(fig, output, "reference_radial_evolution", dpi,
         "Coarse states are supplied interpolated onto fine-grid radii. Temperature is recovered from p, rho, Y and independent theta.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for key, ax, label in [
        ("mass_air_balance", axes[0, 0], "Air cumulative balance (kg)"),
        ("mass_helium_balance", axes[0, 1], "Helium cumulative balance (kg)"),
        ("energy_balance", axes[1, 0], "Energy cumulative balance (J)")]:
        ax.plot(h.time*1e6, h[key], color="#202328"); ax.set_ylabel(label)
    for key in ["density_rms_difference", "velocity_rms_difference", "pressure_rms_difference"]:
        values = h[key].to_numpy()
        # These are different units; normalize by each curve's own maximum.
        axes[1, 1].plot(h.time*1e6, values/max(np.abs(values).max(), 1e-30), label=key)
    axes[1, 1].set_ylabel("Coarse/fine RMS difference / its max"); legend(axes[1, 1])
    time_axes(axes, 0)
    fig.suptitle("1D reference: cumulative flux balances and resolution sensitivity")
    save(fig, output, "reference_cumulative_budgets", dpi,
         "1D balances are cumulative (kg, J); 3D balances are instantaneous (kg/s, W) and are plotted separately.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, key, label in [
        (axes[0, 0], "center_pressure", "Innermost-cell pressure (MPa)"),
        (axes[0, 1], "center_temperature", "Innermost-cell temperature (K)"),
        (axes[1, 0], "closure_relative_linf", "Closure relative Linf"),
        (axes[1, 1], "rejected_attempts", "Rejected attempts")]:
        ax.plot(h.time*1e6, h[key]*(1e-6 if key == "center_pressure" else 1), color="k")
        ax.set_ylabel(label)
    time_axes(axes, 0)
    fig.suptitle("1D reference: innermost-cell compression and consistency checks")
    save(fig, output, "reference_center_diagnostics", dpi,
         "Innermost-cell peaks are supplementary; fixed-core means and energies are the primary comparison.")


def report(runs, ref, times, output, slices):
    stats = {"reference": {}, "runs": [], "profile_times_us": [t*1e6 for t in times]}
    def peak(h, key):
        i = h[key].idxmax()
        return {"value": float(h.loc[i, key]), "time_us": float(h.loc[i, "time"]*1e6)}
    stats["reference"] = {"fine_cells": ref.fine, "coarse_cells": ref.coarse,
        "core_pressure_peak": peak(ref.h, "core_pressure_mean"),
        "coarse_core_pressure_peak": peak(ref.h, "core_pressure_mean_coarse"),
        "core_energy_peak": peak(ref.h, "core_total_energy")}
    lines = ["# 球形内爆作图说明", "", "只生成 PNG；空间为 mm，时间为绝对物理时间 μs（time × 10⁶）。", "",
             "## 数据与方法", "",
             f"- 一维参考：{ref.coarse}/{ref.fine} 球壳；三维均为 N=3，从 10 μs 推进至 200 μs。",
             "- 前沿值为 0 时断线，代表未分辨；不据此断言精确到达球心。孤立前沿样本保留点标记。",
             "- 后期 inward_radius 中存在杂散候选值，早期 outward_radius 也有孤立候选；原样保留用于诊断，并非将所有非零值均认定为主激波。主波的方向和位置须与径向剖面对照。",
             "- 中心统计半径 12.7 mm。三维 history 的 reference_core_* 与三维使用同一批 LGL 求积点；一维 history 使用球壳体积积分。",
             "- 剖面取实际保存时刻，按射线所属单元分段连接 CSV 样本，不作样条平滑。这些 CSV 是保守量的逐单元三线性采样，只保留确定的正侧面迹，不能恢复未输出的另一侧迹。",
             "- 一维粗解已插值到细网格半径；作图只按表格规定作线性时空插值。T 由 p、rho、Y、独立 theta 恢复；已与射线内置细参考逐项校验。",
             "- 方向标准差在完全相同半径的 26 射线上计算（总体标准差），没有把有限厚球壳标准差当作角向误差。",
             "- VTK 仅保存初末场；中心三切面取正侧单元面，保持单元局部 LGL 节点和独立迹，颜色仅在单元内部线性插值。同一时刻同一变量三切面共用色标。没有重建中间三维场。",
             "- 三维收支是瞬时变化率余额，1D 是累计通量余额；二者分图、保留各自单位。开放边界下原始质量/能量变化可以非零。",
             "- 现有数据为纯空气 implosion，Y_He=0；未找到 smooth-mixture 结果或三维扩散/导热通量剖面，不能用当前图验证组分扩散/扩散焓。",
             "- 含激波，仅评价波系、中心统计、角向误差及加密趋势，不作整体 N+1 光滑收敛阶验收。", "",
             "## 时刻选择", "", ", ".join(f"{t*1e6:g}" for t in times)+" μs。",
             "细参考中心球平均压力峰值为 111.5 μs，附近实际剖面为 105、116.875 μs，均不等于峰值时刻；没有对三维场作时间插值。", "",
             "## 采样峰值与分辨情况", "",
             "|网格|中心球平均压力峰值 MPa|时刻 μs|中心球总能量峰值 J|球体积误差 %|LGL 节点数|",
             "|---|---:|---:|---:|---:|---:|"]
    for run in runs:
        h = run.history; v = float(h.core_quadrature_volume.iloc[0]); r = float(h.core_radius.iloc[0])
        p = peak(h, "core_pressure_mean"); e = peak(h, "core_total_energy")
        entry = {"batch": run.output.parent.name, "mesh": run.k, "core_pressure_peak": p,
            "core_energy_peak": e, "core_volume_relative_error_percent": 100*(v/(4*np.pi*r**3/3)-1),
            "matched_reference_core_pressure_peak": peak(h, "reference_core_pressure_mean"),
            "matched_reference_core_energy_peak": peak(h, "reference_core_total_energy"),
            "core_pressure_error_at_3d_peak_percent": float(100*(p["value"]/h.loc[h.core_pressure_mean.idxmax(), "reference_core_pressure_mean"]-1)),
            "core_nodes": int(h.core_nodes.iloc[0]), "max_closure_relative_linf": float(h.closure_relative_linf.max()),
            "max_abs_mass_rate_balance_kg_per_s": float(h.mass_rate_balance.abs().max()),
            "max_abs_energy_rate_balance_watt": float(h.energy_rate_balance.abs().max()),
            "positivity_failed_max": int(h.positivity_failed.max()),
            "rejected_attempts_max": int(h.rejected_attempts.max()), "hllc_fallbacks_max": int(h.hllc_fallbacks.max()),
            "slices": slices.get(run.k, [])}
        stats["runs"].append(entry)
        lines.append(f"|{run.k}³|{p['value']/1e6:.5f}|{p['time_us']:.5f}|{e['value']:.5f}|{entry['core_volume_relative_error_percent']:.5f}|{entry['core_nodes']}|")
    for key, cells in [("core_pressure_mean_coarse", ref.coarse), ("core_pressure_mean", ref.fine)]:
        p = peak(ref.h, key)
        en = "core_total_energy_coarse" if cells == ref.coarse else "core_total_energy"
        e = peak(ref.h, en)
        lines.append(f"|1D {cells}|{p['value']/1e6:.5f}|{p['time_us']:.5f}|{e['value']:.5f}|球壳积分|—|")
    lines += ["", "峰值均来自各自报告时刻，不是连续时间最大值。不同积分体积不能仅以原始能量峰值直接评价误差；请优先查看 matched-quadrature 曲线。",
              "", "中心压力随加密更接近参考，但最终中心密度和温度仍有明显差别；需要结合中心放大图、射线及切向速度继续评价，不能据压力接近宣称整体收敛。",
              "另外，原始 inward_radius 在反射后较杂乱，不能将其直接当作继续向内传播的主激波；早期 outward_radius 也出现孤立候选点，须以剖面为准。",
              "", "## 文件组织", "", "- 各 batch 的 plots：单网格历史、方向/球壳分析、六时刻剖面、中心放大和初末三切面。",
              "- 根目录 comparison_plots：双网格与双参考叠加比较。",
              "- reference_v2/plots：一维参考自身的粗细网格、中心统计、累计收支和径向演化。", "",
              "## 复现", "", "```sh", "python scripts/3d/euler/plot_3d_spherical_implosion_mpi.py \\",
              "  --input-dir /Users/goose/Desktop/dgsem_runs/spherical_implosion_mpi", "```", "",
              "可选 --output-dir 指定相同子目录结构的输出根目录；--skip-vtk 仅重画 CSV；--dpi 默认为 180。"]
    output.mkdir(parents=True, exist_ok=True)
    (output/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (output/"plot_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/Users/goose/Desktop/dgsem_runs/spherical_implosion_mpi"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--skip-vtk", action="store_true")
    args = parser.parse_args()
    root = args.input_dir.resolve(); output = (args.output_dir or root).resolve()
    configure_plot_style()
    runs = [Run.load(root/f"batch_{i:03d}", output/f"batch_{i:03d}"/"plots", c)
            for i, c in zip([1, 2], COLORS)]
    if not all(set(r.rays) == set(runs[0].rays) for r in runs):
        raise ValueError("Batch snapshot times differ; choose explicitly aligned samples")
    available = np.array(sorted(runs[0].rays))
    rh = pd.read_csv(one(root/"reference_v2", "reference_history.csv"))
    peak_time = float(rh.loc[rh.core_pressure_mean.idxmax(), "time"])
    before = available[available < peak_time][-1]
    after = available[available >= peak_time][0]
    targets = [peak_time*.5, peak_time*.83, before, after, peak_time*1.26, available[-1]]
    times = sorted(set(float(available[np.argmin(abs(available-t))]) for t in targets))
    if len(times) != 6: raise ValueError("Need six distinct stage samples")
    ref = Reference(root/"reference_v2", [*times, peak_time])
    comparison = output/"comparison_plots"
    radii_plot(runs, ref, comparison, args.dpi)
    core_plots(runs, ref, comparison, args.dpi)
    comparison_profiles(runs, ref, times, comparison, args.dpi)
    reference_plots(ref, times, output/"reference_v2"/"plots", args.dpi)
    radii_plot([], ref, output/"reference_v2"/"plots", args.dpi)
    slices = {}
    for run in runs:
        radii_plot([run], ref, run.output, args.dpi)
        core_plots([run], ref, run.output, args.dpi)
        profiles(run, ref, times, args.dpi)
        symmetry(run, times, args.dpi)
        diagnostics(run, args.dpi)
        if not args.skip_vtk:
            slices[run.k] = plane_plots(run, args.dpi)
    report(runs, ref, times, comparison, slices)
    print(f"Completed PNG plots under {output}", flush=True)


if __name__ == "__main__":
    main()
