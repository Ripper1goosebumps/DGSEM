#!/usr/bin/env python3
"""Postprocess saved Pullin-inspired air/helium CSV and native MPI VTU to PNG.

Reads existing output only. Reuses the spherical-Riemann raw-VTU reader.
No solver execution, reference generation, face averaging or spline smoothing.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/dgsem-postprocess-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "euler"))
from plot_3d_euler_spherical_riemann_mpi import read_vtu_shard, configure_plot_style

FIELDS = ["density", "velocity_x", "velocity_y", "velocity_z", "pressure", "temperature",
          "Y_He", "X_He", "theta", "rho_air", "rho_helium", "closure_relative", "alpha",
          "vorticity_x", "vorticity_y", "vorticity_z", "vorticity_magnitude", "mu", "kappa", "D_He"]
RADIAL = [("density", "Density [kg/m³]", 1), ("radial_velocity", "Radial velocity [m/s]", 1),
          ("pressure", "Pressure [bar]", 1e-5), ("temperature", "Temperature [K]", 1),
          ("Y_He", "Helium mass fraction", 1), ("theta", "Independent θ", 1)]
DIRECTIONS = [(13, "+x", (1., 0., 0.)), (15, "+y", (0., 1., 0.)), (21, "+z", (0., 0., 1.)),
              (16, "+xy diagonal", (1/np.sqrt(2), 1/np.sqrt(2), 0.)),
              (25, "+xyz diagonal", (1/np.sqrt(3),)*3), (12, "−x", (-1., 0., 0.))]
SLICES = [(2, 0, 1, "xy", "vorticity_z", 1), (1, 0, 2, "xz", "vorticity_y", -1),
          (0, 1, 2, "yz", "vorticity_x", 1)]
CSV_TIMES = [0, 6, 10, 20, 26, 40]


def read_csv(path):
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        if stream.read() != b"\n": raise ValueError(f"CSV ends mid-record: {path}")
    return pd.read_csv(path)


def save(fig, run, name, note=""):
    if note: fig.text(.5, .012, note, ha="center", va="bottom", fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, .055 if note else 0, 1, .95))
    fig.savefig(run.output / (name + ".png"), dpi=run.dpi)
    plt.close(fig)
    print(f"Saved {name}.png", flush=True)


def legends(axes):
    for ax in np.asarray(axes, dtype=object).flat:
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8, frameon=False)


def time_axes(axes, run):
    for ax in np.asarray(axes, dtype=object).flat:
        ax.set(xlim=(0, run.h.time.iloc[-1]*1e6), xlabel="Absolute time [μs]")
        ax.axvline(run.meta["nominal_impact"]*1e6, color="0.55", ls=":", lw=.8)
        ax.grid(alpha=.2)


def history_row(run, time):
    i = int(np.argmin(abs(run.h.time.to_numpy()-time)))
    if abs(run.h.time.iloc[i]-time) > 1e-14: raise ValueError("No history at snapshot time")
    return run.h.iloc[i]


@dataclass
class Run:
    folder: Path
    output: Path
    meta: dict
    h: pd.DataFrame
    samples: pd.DataFrame
    surfaces: dict
    rays: dict
    spectra: dict
    dpi: int
    validation: list = field(default_factory=list)

    @classmethod
    def load(cls, root, output, dpi):
        candidates = list(root.rglob("pullin_air_helium_implosion_3d_mpi_history.csv"))
        if len(candidates) != 1: raise ValueError("Pass a batch containing exactly one Pullin run")
        folder = candidates[0].parent
        text = (folder / "run_parameters.txt").read_text()
        mesh = list(map(int, re.search(r"Mesh\s*:\s*(\d+) x (\d+) x (\d+)", text).groups()))
        if len(set(mesh)) != 1: raise ValueError("Expected a Cartesian cube")
        degree = int(re.search(r"Degree\s*:\s*(\d+)", text)[1])
        n = degree+1
        poly = Legendre.basis(degree)
        nodes = np.r_[-1., poly.deriv().roots(), 1.]
        weights = 2/(degree*(degree+1)*poly(nodes)**2)
        gas = re.search(r"Gas gamma/R\s*:\s*air=([\d.eE+-]+)/([\d.eE+-]+), He=([\d.eE+-]+)/([\d.eE+-]+)", text)
        meta = dict(k=mesh[0], degree=degree, n=n, nodes=nodes, weights=weights,
                    half=float(re.search(r"cube \[[-\d.eE+]+,\s*([\d.eE+-]+)\]", text)[1]),
                    radius=float(re.search(r"nominal R0=([\d.eE+-]+)", text)[1]),
                    nominal_impact=float(re.search(r"Nominal impact \[s\]:\s*([\d.eE+-]+)", text)[1]),
                    ranks=int(re.search(r"MPI ranks\s*:\s*(\d+)", text)[1]),
                    polar=int(re.search(r"Angular grid\s*:\s*(\d+)", text)[1]),
                    azimuthal=int(re.search(r"Angular grid\s*:\s*\d+ x (\d+)", text)[1]),
                    air_R=float(gas[2]), helium_R=float(gas[4]))
        meta["h"] = 2*meta["half"]/meta["k"]
        meta["contour"] = "DG polynomial" if "Contour      : element-local tensor-product DG polynomial" in text else "LGL-subcell trilinear"
        meta["normalization"] = "unit-power" if "Normalization: unit-power;" in text else "legacy-integral"
        h = read_csv(candidates[0])
        if np.any(np.diff(h.time) <= 0): raise ValueError("Non-increasing history clock")
        samples = read_csv(folder / "samples.csv")
        if samples["index"].duplicated().any(): raise ValueError("Duplicate snapshot index")
        surfaces, rays, spectra = {}, {}, {}
        for row in samples.itertuples(index=False):
            if row.csv_written:
                s = read_csv(folder / (row.stem+"_interface.csv"))
                r = read_csv(folder / (row.stem+"_rays.csv"))
                if len(s) != meta["polar"]*meta["azimuthal"] or r.ray.nunique() != 26:
                    raise ValueError("Incomplete angular/ray output")
                if r.groupby("ray").size().nunique() != 1: raise ValueError("Unequal ray lengths")
                for d in [s, r]:
                    if not np.allclose(d.time, row.time, atol=1e-15, rtol=0): raise ValueError("CSV snapshot time mismatch")
                surfaces[row.index], rays[row.index] = s, r
            if row.spectrum_written: spectra[row.index] = read_csv(folder / (row.stem+"_spectrum.csv"))
        output.mkdir(parents=True, exist_ok=True)
        result = cls(folder, output, meta, h, samples, surfaces, rays, spectra, dpi)
        for index, s in surfaces.items():
            row = samples.loc[samples["index"] == index].iloc[0]
            hist = history_row(result, row.time)
            good = (s.valid.to_numpy() == 1) & (s.radius.to_numpy() > 0)
            w, r = s.weight.to_numpy()[good], s.radius.to_numpy()[good]
            mean = np.sum(w*r)/np.sum(w)
            rms = np.sqrt(np.sum(w*(r-mean)**2)/np.sum(w))
            if max(abs(mean-hist.interface_mean_radius), abs(rms-hist.interface_rms)) > 1e-12:
                raise ValueError("Angular statistics disagree with history")
        return result


def plot_histories(run):
    h, m = run.h, run.meta
    t = h.time*1e6
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for name, count, label in [("air_compression_radius_proxy", "air_valid_rays", "Air compression candidate"),
                               ("helium_compression_radius_proxy", "helium_valid_rays", "He compression candidate"),
                               ("outward_compression_radius_proxy", "outward_valid_rays", "Outward compression candidate")]:
        radius = h[name].where((h[name] > 0) & (h[count] > 0))
        axes[0].plot(t, radius*1e3, label=label)
        axes[1].plot(t, h[count], label=label)
    axes[0].plot(t, h.background_radius*1e3, "k--", label="Prescribed pure-air background shock")
    axes[0].plot(t, h.interface_mean_radius*1e3, color="0.5", label="Mean YHe=0.5 interface")
    axes[0].set_ylabel("Radius [mm]")
    axes[1].set(ylabel="Valid rays", ylim=(-.5, 26.5))
    axes[2].plot(t, h.measured_air_front_mach_secant, label="Measured proxy secant / upstream sound speed")
    axes[2].plot(t, h.background_mach, "k--", label="Prescribed background Mach")
    axes[2].set_ylabel("Mach diagnostics")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Wave candidates and background driving history")
    save(fig, run, "01_wave_radius_history", "Gaps mean undetected; gradient candidates are not exact fronts. Dotted: nominal background Rs=R0, not measured impact.")

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    axes[0, 0].plot(t, h.interface_mean_radius*1e3, label="Weighted mean")
    axes[0, 0].fill_between(t, h.interface_min*1e3, h.interface_max*1e3, alpha=.2, label="Angular min/max")
    axes[0, 0].set_ylabel("Interface radius [mm]")
    axes[0, 1].plot(t, h.interface_mean_radius/h.interface_mean_radius.iloc[0], label="Mean radius / projected initial mean")
    axes[0, 1].plot(t, h.helium_mole_volume/h.helium_mole_volume.iloc[0], label="∫XHe dV / initial value")
    axes[0, 1].set_ylabel("Compression ratios")
    axes[1, 0].plot(t, h.interface_rms*1e3, label="Weighted radius RMS")
    axes[1, 0].set_ylabel("Angular radius RMS [mm]")
    axes[1, 1].plot(t, 100*h.interface_rms/h.interface_mean_radius)
    axes[1, 1].set_ylabel("Radius RMS / mean [%]")
    for q in "xyz": axes[2, 0].plot(t, h["helium_center_"+q]*1e3, label=q)
    axes[2, 0].set_ylabel("He mass centroid [mm]")
    if "h_min" in h:
        axes[2, 1].plot(t, 2*h.interface_mean_radius/h.h_min, label="2 mean radius / h_min")
        axes[2, 1].plot(t, 2*h.interface_mean_radius/h.h_max, label="2 mean radius / h_max")
    else:
        axes[2, 1].plot(t, 2*h.interface_mean_radius/m["h"], label="2 mean radius / h")
    axes[2, 1].set_ylabel("DG cells across mean diameter")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Interface compression and angular roughness")
    save(fig, run, "02_interface_compression_history", "Interface: outermost YHe=0.5 crossing. ∫XHe dV is a volume proxy, not conserved helium mass.")

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(t, h.core_pressure_mean*1e-5, label="Mean pressure inside r≤R0/4")
    axes[0].plot(t, h.pressure_max*1e-5, label="Global nodal maximum")
    axes[0].set_ylabel("Pressure [bar]")
    axes[1].plot(t, h.temperature_min, label="Global minimum")
    axes[1].plot(t, h.temperature_max, label="Global maximum")
    axes[1].set_ylabel("Temperature [K]")
    radius = np.sqrt(sum(h["hot_"+q]**2 for q in "xyz"))*1e3
    axes[2].plot(t, radius, label="Radius of hottest saved diagnostic node")
    axes[2].fill_between(t, h.interface_min*1e3, h.interface_max*1e3, alpha=.2, label="Interface radius range")
    axes[2].axhline(m["radius"]*.25e3, color="0.5", ls="--", label="Fixed core radius")
    axes[2].set_ylabel("Radius [mm]")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Core compression, temperature peaks and their locations")
    save(fig, run, "03_core_pressure_temperature", "History includes Progress diagnostics between CSV/VTK snapshots; no synthetic peak-time volume is constructed.")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, 100*np.maximum(abs(h.closure_relative_min), abs(h.closure_relative_max)), label="L∞")
    axes[0].plot(t, 100*h.closure_rms, label="Volume-weighted RMS")
    axes[0].set_ylabel("Pressure closure [%]")
    axes[1].plot(t, 100*h.closure_relative_min, label="Signed minimum")
    axes[1].plot(t, 100*h.closure_relative_max, label="Signed maximum")
    axes[1].axhline(0, color="0.5", lw=.6); axes[1].set_ylabel("Signed closure [%]")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Pressure closure: 100 (pEOS − pθ) / pθ")
    save(fig, run, "04_pressure_closure_history")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    he0 = h.integral_mass_helium.iloc[0]
    axes[0, 0].plot(t, h.change_mass_helium/he0, label="He mass change / initial He mass")
    axes[0, 0].plot(t, h.species_mass_redistributed/he0, label="Reported cumulative redistributed mass / initial He mass")
    axes[0, 0].set_ylabel("Relative mass quantities")
    for q in ["air", "helium"]: axes[0, 1].plot(t, h["rate_balance_mass_"+q], label=q)
    axes[0, 1].set_ylabel("Instantaneous species balance [kg/s]")
    axes[1, 0].plot(t, h.rate_balance_energy); axes[1, 0].set_ylabel("Instantaneous energy balance [W]")
    for q in "xyz": axes[1, 1].plot(t, h["rate_balance_momentum_"+q], label=q)
    axes[1, 1].set_ylabel("Instantaneous momentum balance [N]")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Conservative budgets and species redistribution")
    save(fig, run, "05_instantaneous_budgets", "Balance = integral(RHS) + outward numerical flux; these are instantaneous rate residuals, not cumulative errors.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for q in ["air", "helium"]: axes[0].plot(t, h["change_mass_"+q], label=q)
    axes[0].set_ylabel("Raw mass change [kg]")
    axes[1].plot(t, h.change_energy); axes[1].set_ylabel("Raw energy change [J]")
    axes[2].plot(t, h.core_quadrature_volume*1e9); axes[2].set_ylabel("Core quadrature volume [mm³]")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Open-domain integral changes and fixed-core volume")
    save(fig, run, "06_open_domain_changes", "Mass/energy can change through open boundaries; raw changes are not conservation residuals.")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, key, scale, label in [(axes[0, 0], "density", 1, "Density [kg/m³]"), (axes[0, 1], "pressure", 1e-5, "Pressure [bar]"),
                                  (axes[1, 0], "temperature", 1, "Temperature [K]"), (axes[1, 1], "Y_He", 1, "Helium mass fraction")]:
        ax.plot(t, h[key+"_min"]*scale, label="Minimum"); ax.plot(t, h[key+"_max"]*scale, label="Maximum")
        ax.set_ylabel(label)
    for q in ["alpha_max", "alpha_mean", "active_fraction"]: axes[2, 0].plot(t, h[q], label=q)
    axes[2, 0].set_ylabel("HG / FV activation")
    axes[2, 1].plot(t, h.theta_min, label="Minimum"); axes[2, 1].plot(t, h.theta_max, label="Maximum")
    axes[2, 1].set_ylabel("Independent θ")
    time_axes(axes, run); legends(axes)
    fig.suptitle("State extrema and shock capture")
    save(fig, run, "07_extrema_hg_history")

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for q in ["positivity_limited", "positivity_failed", "species_mean_repaired"]: axes[0].plot(t, h[q], label=q)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Reported cumulative counts")
    for q in ["rejected_attempts", "hllc_fallbacks"]: axes[1].plot(t, h[q], label=q)
    axes[1].set_ylabel("Reported cumulative counts")
    axes[2].plot(t, h.species_mass_redistributed/he0); axes[2].set_ylabel("Redistributed mass / initial He mass")
    time_axes(axes, run); legends(axes)
    fig.suptitle("Positivity, retries and mean repair")
    save(fig, run, "08_repairs_retries_history", "Counts include repeated stage/element processing and rejected attempts; they are not counts of distinct cells.")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, q, label in zip(axes, ["mu", "kappa", "D_He"], ["Viscosity [Pa s]", "Thermal conductivity [W/(m K)]", "He diffusivity [m²/s]"]):
        ax.plot(t, h[q+"_min"], label="Minimum"); ax.plot(t, h[q+"_max"], label="Maximum"); ax.set_ylabel(label)
    time_axes(axes, run); legends(axes)
    fig.suptitle("Chapman–Enskog transport coefficients")
    save(fig, run, "09_transport_coefficients_history", "These are coefficients; diffusive species, heat and enthalpy fluxes were not exported.")

    b = read_csv(run.folder / "initial_ponchaut_background.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, q, label, scale in zip(axes.flat, ["density", "radial_velocity", "pressure", "temperature"],
                                 ["Density [kg/m³]", "Radial velocity [m/s]", "Pressure [bar]", "Temperature [K]"], [1, 1, 1e-5, 1]):
        ax.plot(b.radius*1e3, b[q]*scale); ax.set(xlabel="Radius [mm]", ylabel=label)
        ax.axvline(m["radius"]*1e3, color="0.5", ls=":")
    fig.suptitle("Prescribed pure-air background at initial time")
    save(fig, run, "10_initial_background", "Driving background only: not an independent reference solution for the bubble-containing NS flow.")


def angular_plot(ax, run, surface, values, label, norm, cmap="RdBu_r"):
    p, a = run.meta["polar"], run.meta["azimuthal"]
    mu = surface.direction_z.to_numpy().reshape(p, a)[:, 0]
    array = np.asarray(values).reshape(p, a)
    array = np.c_[array, array[:, 0]]
    artist = ax.pcolormesh(np.linspace(0, 360, a+1), mu, array, shading="nearest", norm=norm, cmap=cmap)
    ax.set(xlim=(0, 360), ylim=(-1, 1), xlabel="Azimuth φ [degrees]", ylabel="cos(polar angle)", title=label)
    ax.grid(False)
    return artist


def plot_interfaces(run):
    theory = read_csv(run.folder / "initial_interface_surface.csv")
    first = run.surfaces[min(run.surfaces)]
    def stats(d):
        good = (d.radius > 0).to_numpy()
        w, r = d.weight.to_numpy()[good], d.radius.to_numpy()[good]
        mean = np.sum(w*r)/np.sum(w)
        return float(mean), float(np.sqrt(np.sum(w*(r-mean)**2)/np.sum(w)))
    theoretical_mean, theoretical_rms = stats(theory)
    projected_mean, projected_rms = stats(first)
    if not np.allclose(theory[["direction_x", "direction_y", "direction_z"]], first[["direction_x", "direction_y", "direction_z"]], atol=1e-14, rtol=0):
        raise ValueError("Initial/projected angular grids differ")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    deviations = [(theory.radius-run.meta["radius"])*1e3, (first.radius-run.meta["radius"])*1e3]
    norm = Normalize(min(d.min() for d in deviations), max(d.max() for d in deviations))
    for ax, data, values, title in zip(axes[0], [theory, first], deviations,
                                      ["Theoretical initial R−R0 [mm]", "Projected YHe=0.5 radius − R0 [mm]"]):
        artist = angular_plot(ax, run, data, values, title, norm, "viridis")
        fig.colorbar(artist, ax=ax, shrink=.75)
    delta = (first.radius-theory.radius)*1e3
    bound = max(float(abs(delta).max()), 1e-12)
    artist = angular_plot(axes[1, 0], run, first, delta, "Projected minus theoretical radius [mm]", Normalize(-bound, bound))
    fig.colorbar(artist, ax=axes[1, 0], shrink=.75)
    for d, label in [(theory, "Theoretical surface"), (first, "Projected contour")]:
        axes[1, 1].hist((d.radius-run.meta["radius"])*1e3, bins=60, weights=d.weight, density=True,
                        histtype="step", lw=1.4, label=label)
    axes[1, 1].set(xlabel="Radius − R0 [mm]", ylabel="Weighted probability density [1/mm]")
    legends([axes[1, 1]])
    fig.suptitle("Initial shape and the projected mass-fraction interface")
    save(fig, run, "11_initial_interface_projection",
         f"Theoretical mean/RMS: {theoretical_mean*1e3:.5f}/{theoretical_rms*1e3:.5f} mm; projected: {projected_mean*1e3:.5f}/{projected_rms*1e3:.5f} mm. a0/R0 is not angular RMS.")

    ids = [row.index for row in run.samples.itertuples(index=False) if row.vtk_written]
    spread = max(float(abs(run.surfaces[i].radius-stats(run.surfaces[i])[0]).max())*1e3 for i in ids)
    norm = Normalize(-max(spread, 1e-12), max(spread, 1e-12))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, index in zip(axes.flat, ids):
        s = run.surfaces[index]; mean, rms = stats(s)
        time = float(s.time.iloc[0])*1e6
        artist = angular_plot(ax, run, s, (s.radius-mean)*1e3, f"{time:g} μs · RMS={rms*1e3:.4f} mm", norm)
    legend_ax = axes.flat[-1]; legend_ax.axis("off")
    cax = legend_ax.inset_axes([.12, .2, .12, .65])
    fig.colorbar(artist, cax=cax, label="Radius minus weighted mean [mm]")
    fig.suptitle("Angular interface evolution · shared colour scale")
    save(fig, run, "12_interface_angular_evolution", "Prescribed spherical-harmonic roughness is physical input; angular variation also contains projection/grid/sampling effects.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, d in run.spectra.items():
        if not np.all(d.complete_surface == 1):
            print(f"Incomplete interface in spectrum {i}; NaN powers remain gaps.", flush=True)
        mask = d.degree > 0
        power = d.power.to_numpy()[mask]
        power = np.where(power > 0, power, np.nan)
        mean, _ = stats(run.surfaces[i])
        label = f"{d.time.iloc[0]*1e6:g} μs"
        axes[0].semilogy(d.degree[mask], power*1e6, label=label)
        axes[1].semilogy(d.degree[mask], power/(4*np.pi*mean**2), label=label)
    axes[0].set_ylabel("Radius power Pℓ [mm²]")
    axes[1].set_ylabel("Pℓ / (4π mean radius²)")
    for ax in axes: ax.set(xlabel="Spherical harmonic degree ℓ", xlim=(1, 80)); ax.axvspan(32, 48, color="0.5", alpha=.1)
    legends(axes); fig.suptitle("Radius spectra · ℓ=0 excluded · grey: input f band before abs(f)")
    save(fig, run, "13_radius_spectrum_evolution", "The radius R=R0−a0|f| has a different spectrum from f. Finite mesh and angular resolution limit spectral interpretation.")

    coefficients = read_csv(run.folder / "initial_spherical_harmonics.csv")
    powers = coefficients.groupby("degree").degree_power.first()
    square_sum = coefficients.groupby("degree").coefficient.apply(lambda x: np.sum(x*x))
    if not np.allclose(powers, square_sum, rtol=1e-12, atol=1e-14): raise ValueError("Initial harmonic powers inconsistent")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].semilogy(powers.index, powers, "o-"); axes[0].set(xlabel="Degree ℓ", ylabel="Σm cℓm²", title="Input f degree power")
    selected = coefficients[coefficients.degree == 40]
    axes[1].plot(selected.real_mode, selected.coefficient, ".-")
    axes[1].set(xlabel="Real-basis mode index", ylabel="Coefficient", title="ℓ=40 coefficients")
    fig.suptitle("Independently generated initial harmonic field f")
    save(fig, run, "14_initial_harmonics", f"Stored orthonormal basis, integral(Yℓm²)=1; input convention: {run.meta['normalization']}. Powers include the basis conversion. This is f before abs(f), not radius power.")
    return dict(theoretical_initial_mean_mm=theoretical_mean*1e3, theoretical_initial_rms_mm=theoretical_rms*1e3,
                projected_initial_mean_mm=projected_mean*1e3, projected_initial_rms_mm=projected_rms*1e3)


def csv_segments(run, frame):
    direction = frame[["direction_x", "direction_y", "direction_z"]].iloc[0].to_numpy()
    xyz = frame.radius.to_numpy()[:, None]*direction
    logical = (xyz+run.meta["half"])/run.meta["h"]
    logical = np.where(abs(logical-np.rint(logical)) < 1e-11, np.rint(logical), logical)
    cells = np.clip(np.floor(logical).astype(int), 0, run.meta["k"]-1)
    codes = cells[:, 0]+run.meta["k"]*(cells[:, 1]+run.meta["k"]*cells[:, 2])
    cuts = np.r_[0, np.flatnonzero(np.diff(codes) != 0)+1, len(codes)]
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]


def draw_csv_ray(ax, run, frame, name, scale, colour, label):
    for j, (a, b) in enumerate(csv_segments(run, frame)):
        ax.plot(frame.radius.iloc[a:b]*1e3, frame[name].iloc[a:b]*scale, color=colour, lw=1,
                marker="." if b-a == 1 else None, markersize=2, label=label if j == 0 else None)


def sample_index(run, time_us):
    return int(run.samples.loc[(run.samples.time*1e6-time_us).abs().idxmin(), "index"])


def plot_csv_rays(run):
    times = list(dict.fromkeys(sample_index(run, t) for t in [0, 5, 6, 7, 10, 20, 26, 30, 40]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for k, index in enumerate(times):
        frame = run.rays[index]; frame = frame[frame.ray == 13]
        colour = plt.get_cmap("turbo")(k/max(len(times)-1, 1))
        for ax, (name, label, scale) in zip(axes.flat, RADIAL):
            draw_csv_ray(ax, run, frame, name, scale, colour, f"{frame.time.iloc[0]*1e6:g} μs")
            ax.set(xlabel="Radius [mm]", ylabel=label, xlim=(0, run.meta["half"]*1e3))
    axes[0, 0].legend(fontsize=7, ncol=3)
    fig.suptitle("Solver-exported +x radial profiles")
    segment_note = ("Uniform diagnostic samples, split at all finest possible dyadic leaf boundaries (coarse leaves may be oversplit)."
                    if run.meta.get("amr") else "Uniform diagnostic samples, segmented by owning DG cell.")
    save(fig, run, "15_csv_radial_evolution_x", segment_note+" CSV stores only one trace at a face; no spline or cross-face line is used.")

    indices = list(dict.fromkeys(sample_index(run, t) for t in CSV_TIMES))
    bounds = {q: (min(run.rays[i][q].min() for i in indices), max(run.rays[i][q].max() for i in indices)) for q, _, _ in RADIAL}
    for index in indices:
        frame = run.rays[index]
        time_us = frame.time.iloc[0]*1e6
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for k, (ray, direction_label, _) in enumerate(DIRECTIONS):
            d = frame[frame.ray == ray]
            for ax, (name, label, scale) in zip(axes.flat, RADIAL):
                draw_csv_ray(ax, run, d, name, scale, f"C{k}", direction_label)
                low, high = bounds[name]; pad = max((high-low)*.04, 1e-9)
                ax.set(xlabel="Radius [mm]", ylabel=label, xlim=(0, run.meta["half"]*1e3), ylim=((low-pad)*scale, (high+pad)*scale))
        axes[0, 0].legend(fontsize=8, ncol=2)
        fig.suptitle(f"Radial direction comparison · {time_us:g} μs · common axes")
        save(fig, run, f"16_csv_rays_t{time_us:06.2f}us", "Directions contain imposed roughness and trace/sampling effects. A ray need not intersect the global hottest node.")


def linear_basis(nodes, points):
    low = np.clip(np.searchsorted(nodes, points, side="right")-1, 0, len(nodes)-2)
    f = (points-nodes[low])/(nodes[low+1]-nodes[low])
    weights = np.zeros((len(points), len(nodes)))
    weights[np.arange(len(points)), low] = 1-f
    weights[np.arange(len(points)), low+1] = f
    return weights


def native_ray_geometry(run):
    m = run.meta; by_element = {}
    for direction_index, (_, _, direction) in enumerate(DIRECTIONS):
        direction = np.asarray(direction)
        crossings = [0., m["half"]]
        edges = np.linspace(-m["half"], m["half"], m["k"]+1)
        for d in direction:
            if abs(d) > 1e-14:
                values = edges/d
                crossings.extend(values[(values > 1e-13) & (values < m["half"]-1e-13)])
        crossings = sorted(crossings)
        cuts = [crossings[0]]
        for r in crossings[1:]:
            if r-cuts[-1] > 1e-12: cuts.append(r)
        for a, b in zip(cuts[:-1], cuts[1:]):
            logical = (.5*(a+b)*direction+m["half"])/m["h"]
            logical = np.where(abs(logical-np.rint(logical)) < 1e-11, np.rint(logical), logical)
            cell = np.clip(np.floor(logical).astype(int), 0, m["k"]-1)
            radius = list(np.linspace(a, b, 9))
            for d, index in zip(direction, cell):
                if abs(d) > 1e-14:
                    points = (-m["half"]+m["h"]*(index+(m["nodes"]+1)/2))/d
                    radius.extend(points[(points > a+1e-13) & (points < b-1e-13)])
            radius = np.unique(radius)
            xyz = radius[:, None]*direction
            xi = 2*(xyz-(-m["half"]+m["h"]*cell))/m["h"]-1
            if np.max(abs(xi)) > 1+1e-10: raise ValueError("Ray left its native DG element")
            lx, ly, lz = [linear_basis(m["nodes"], np.clip(xi[:, d], -1, 1)) for d in range(3)]
            basis = np.einsum("ri,rj,rk->rkji", lx, ly, lz)
            code = int(cell[0]+m["k"]*(cell[1]+m["k"]*cell[2]))
            by_element.setdefault(code, []).append((direction_index, direction, radius, basis))
    return by_element


def differentiation(nodes):
    bary = np.array([1/np.prod(x-np.delete(nodes, i)) for i, x in enumerate(nodes)])
    d = np.zeros((len(nodes), len(nodes)))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j: d[i, j] = bary[j]/bary[i]/(nodes[i]-nodes[j])
        d[i, i] = -np.sum(d[i])
    return d


def read_native_snapshot(run, row, geometry, element_callback=None):
    m = run.meta; n, k = m["n"], m["k"]
    pvtu = run.folder/(row.stem+".pvtu")
    pieces = ET.parse(pvtu).getroot().findall(".//Piece")
    if len(pieces) != m["ranks"] or len({p.get("Source") for p in pieces}) != len(pieces):
        raise ValueError("PVTU rank inventory mismatch")
    buffers = [{"coordinates": [], **{q: [] for q in FIELDS}} for _ in SLICES]
    seen = np.zeros(k**3, dtype=np.int8)
    rays = [[] for _ in DIRECTIONS]
    extrema = {q: [np.inf, -np.inf] for q in FIELDS+["pressure_eos"]}
    quad = np.einsum("i,j,k->kji", m["weights"], m["weights"], m["weights"])*m["h"]**3/8
    integral = np.zeros(6); core_volume = 0.; core_pressure = 0.; core_nodes = 0
    closure_consistency = 0.; time = None
    for entry in pieces:
        path = pvtu.with_name(entry.get("Source"))
        points, fields, current_time, cells = read_vtu_shard(path, set(FIELDS))
        if set(fields) != set(FIELDS) or current_time is None: raise ValueError(f"Missing VTK fields: {path}")
        if time is not None and abs(current_time-time) > 1e-15: raise ValueError("Inconsistent VTK shard times")
        time = current_time
        if len(points) % n**3: raise ValueError("Incomplete tensor element")
        c = points.reshape(-1, n, n, n, 3); count = len(c)
        if cells != count*m["degree"]**3: raise ValueError("Unexpected VTK cell layout")
        ids = np.rint((c[:, 0, 0, 0]+m["half"])/m["h"]).astype(int)
        if np.any(ids < 0) or np.any(ids >= k): raise ValueError("Element outside cube")
        codes = ids[:, 0]+k*(ids[:, 1]+k*ids[:, 2]); np.add.at(seen, codes, 1)
        for dim in range(3):
            shape = [count, 1, 1, 1]; shape[3-dim] = n
            expected = -m["half"]+m["h"]*(ids[:, dim, None]+(m["nodes"]+1)/2)
            if not np.allclose(c[..., dim], expected.reshape(shape), atol=1e-12, rtol=0):
                raise ValueError("VTK coordinates do not match native LGL elements")
        for q in FIELDS:
            if not np.isfinite(fields[q]).all(): raise ValueError(f"Nonfinite VTK {q}")
            extrema[q][0] = min(extrema[q][0], float(fields[q].min()))
            extrema[q][1] = max(extrema[q][1], float(fields[q].max()))
            fields[q] = fields[q].reshape(count, n, n, n)
        if any(fields[q].min() <= 0 for q in ["density", "pressure", "temperature", "theta"]): raise ValueError("Nonpositive VTK state")
        if element_callback is not None:
            element_callback(c, fields, ids)
        rho = fields["density"]
        energy = fields["pressure"]*fields["theta"] + .5*rho*sum(fields["velocity_"+q]**2 for q in "xyz")
        conserved = [rho*fields["velocity_"+q] for q in "xyz"]+[energy, fields["rho_air"], fields["rho_helium"]]
        integral += [np.einsum("ekji,kji->", value, quad) for value in conserved]
        mask = np.sum(c*c, axis=-1) <= (m["radius"]*.25)**2
        core_volume += float(np.sum(mask*quad))
        core_pressure += float(np.sum(mask*quad*fields["pressure"]))
        core_nodes += int(np.count_nonzero(mask))
        eos = fields["temperature"]*(m["air_R"]*fields["rho_air"]+m["helium_R"]*fields["rho_helium"])
        extrema["pressure_eos"][0] = min(extrema["pressure_eos"][0], float(eos.min()))
        extrema["pressure_eos"][1] = max(extrema["pressure_eos"][1], float(eos.max()))
        closure_consistency = max(closure_consistency, float(np.max(abs(eos/fields["pressure"]-1-fields["closure_relative"]))))
        for buf, (normal, a, b, _, _, _) in zip(buffers, SLICES):
            selection = [ids[:, normal] == k//2, slice(None), slice(None), slice(None)]
            selection[3-normal] = 0
            selection = tuple(selection)
            buf["coordinates"].append(c[selection][..., [a, b]].reshape(-1, n*n, 2).copy())
            for q in FIELDS: buf[q].append(fields[q][selection].reshape(-1, n*n).copy())
        for e, code in enumerate(codes):
            for direction_index, direction, radius, basis in geometry.get(int(code), []):
                values = {q: np.einsum("rkji,kji->r", basis, fields[q][e]) for q, _, _ in RADIAL if q != "radial_velocity"}
                values["radial_velocity"] = sum(direction[d]*np.einsum("rkji,kji->r", basis, fields["velocity_"+q][e]) for d, q in enumerate("xyz"))
                rays[direction_index].append((radius.copy(), values))
    if not np.all(seen == 1): raise ValueError("Missing/duplicate DG elements in VTK frame")
    if abs(time-row.time) > 1e-15: raise ValueError("VTK differs from manifest time")
    hist = history_row(run, time)
    reference = hist[["integral_momentum_x", "integral_momentum_y", "integral_momentum_z", "integral_energy", "integral_mass_air", "integral_mass_helium"]].to_numpy(dtype=float)
    relative = integral[3:]/reference[3:]-1
    if np.max(abs(relative)) > 1e-9 or not np.allclose(integral[:3], reference[:3], atol=1e-12, rtol=1e-8):
        raise ValueError("Saved-field quadrature disagrees with history")
    core_mean = core_pressure/core_volume
    if abs(core_mean/hist.core_pressure_mean-1) > 1e-9 or abs(core_volume/hist.core_quadrature_volume-1) > 1e-9:
        raise ValueError("Core quadrature disagrees with history")
    if closure_consistency > 1e-9: raise ValueError("Pressure closure disagrees with independent EOS recovery")
    triangles = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i; triangles.extend([[a, a+1, a+n], [a+1, a+n+1, a+n]])
    triangles = np.asarray(triangles)
    derivative = differentiation(m["nodes"])*2/m["h"]
    planes = {}
    for buf, (_, a, b, label, omega, sign) in zip(buffers, SLICES):
        coords = np.concatenate(buf["coordinates"])
        if len(coords) != k*k: raise ValueError("Missing centre-plane DG cells")
        values = {q: np.concatenate(buf[q]).ravel() for q in FIELDS}
        xy = coords.reshape(-1, 2)*1e3
        tri = (triangles[None]+np.arange(len(coords))[:, None, None]*n*n).reshape(-1, 3)
        grid = mtri.Triangulation(xy[:, 0], xy[:, 1], triangles=tri)
        values["pressure_eos"] = values["temperature"]*(m["air_R"]*values["rho_air"]+m["helium_R"]*values["rho_helium"])
        values["omega_normal"] = sign*values[omega]
        rho2 = values["density"].reshape(-1, n, n)
        gx = np.einsum("ik,ejk->eji", derivative, rho2)
        gy = np.einsum("jk,eki->eji", derivative, rho2)
        values["inplane_density_gradient"] = np.sqrt(gx*gx+gy*gy).ravel()
        planes[label] = dict(grid=grid, values=values, labels=("xyz"[a], "xyz"[b]))
    for curves in rays:
        curves.sort(key=lambda pair: pair[0][0])
        if geometry and not curves: raise ValueError("Missing native ray")
    report = dict(index=int(row.index), time_us=float(time*1e6), mpi_pieces=len(pieces), dg_elements=k**3,
                  independent_lgl_points=k**3*n**3, centre_plane_elements=k*k,
                  integral_energy_air_helium_relative_disagreements=relative.tolist(),
                  momentum_absolute_disagreements=(integral[:3]-reference[:3]).tolist(),
                  core_pressure_relative_disagreement=float(core_mean/hist.core_pressure_mean-1),
                  core_quadrature_volume=core_volume, core_independent_nodes=core_nodes,
                  pressure_closure_consistency_max=closure_consistency, global_field_extrema=extrema)
    run.validation.append(report)
    print(f"Validated {row.stem}: {k**3} DG elements; energy/air/He relative differences {np.max(abs(relative)):.3g}", flush=True)
    return dict(index=int(row.index), time=time, planes=planes, rays=rays, report=report)


def plot_native_rays(run, snapshots):
    bounds = {q: (min(v[q].min() for s in snapshots for curve in s["rays"] for _, v in curve),
                  max(v[q].max() for s in snapshots for curve in s["rays"] for _, v in curve)) for q, _, _ in RADIAL}
    for s in snapshots:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for k, (_, label, _) in enumerate(DIRECTIONS):
            for j, (radius, values) in enumerate(s["rays"][k]):
                for ax, (q, title, scale) in zip(axes.flat, RADIAL):
                    ax.plot(radius*1e3, values[q]*scale, color=f"C{k}", lw=1, label=label if j == 0 else None)
                    low, high = bounds[q]; pad = max((high-low)*.04, 1e-9)
                    ax.set(xlabel="Radius [mm]", ylabel=title, xlim=(0, run.meta["half"]*1e3), ylim=((low-pad)*scale, (high+pad)*scale))
        axes[0, 0].legend(fontsize=8, ncol=2)
        fig.suptitle(f"Native saved-field radial traces · {s['time']*1e6:g} μs · common axes")
        save(fig, run, f"17_native_rays_{s['index']:04d}", "Element-local LGL subcell trilinear sampling of saved primitive fields; both DG endpoint traces retained. No cross-face joins.")


SPATIAL = [("density", "Density [kg/m³]", "viridis", 1),
           ("pressure", "Pressure pθ [bar]", "magma", 1e-5),
           ("temperature", "Temperature [K]", "inferno", 1),
           ("Y_He", "Helium mass fraction", "viridis", 1),
           ("omega_normal", "Signed normal vorticity [1/s]", "RdBu_r", 1),
           ("alpha", "HG blending", "cividis", 1),
           ("closure_relative", "Signed pressure closure [%]", "RdBu_r", 100)]


def spatial_norms(snapshots):
    result = {}
    for name in FIELDS+["pressure_eos"]:
        lo = min(s["report"]["global_field_extrema"][name][0] for s in snapshots)
        hi = max(s["report"]["global_field_extrema"][name][1] for s in snapshots)
        if name in ["Y_He", "X_He", "alpha"]: lo, hi = 0, 1
        if name == "closure_relative": lo, hi = -max(abs(lo), abs(hi))*100, max(abs(lo), abs(hi))*100
        if name in ["pressure", "pressure_eos"]: lo, hi = lo*1e-5, hi*1e-5
        if hi <= lo: hi = lo+max(abs(lo)*1e-12, 1e-12)
        result[name] = Normalize(lo, hi)
    low = min(result[q].vmin for q in ["pressure", "pressure_eos"])
    high = max(result[q].vmax for q in ["pressure", "pressure_eos"])
    result["pressure"] = result["pressure_eos"] = Normalize(low, high)
    maximum = max(max(abs(s["report"]["global_field_extrema"][q][0]), abs(s["report"]["global_field_extrema"][q][1]))
                  for s in snapshots for q in ["vorticity_x", "vorticity_y", "vorticity_z"])
    result["omega_normal"] = Normalize(-max(maximum, 1e-12), max(maximum, 1e-12))
    return result


def draw_plane(ax, run, plane, name, norm, cmap, scale=1, contour=True):
    artist = ax.tripcolor(plane["grid"], plane["values"][name]*scale, shading="gouraud", norm=norm, cmap=cmap, rasterized=True)
    if contour:
        level = plane["values"]["rho_helium"]-plane["values"]["rho_air"]
        if level.min() < 0 < level.max(): ax.tricontour(plane["grid"], level, levels=[0], colors=["#55e0f0"], linewidths=.6)
    a, b = plane["labels"]
    half = run.meta["half"]*1e3
    ax.set(aspect="equal", xlim=(-half, half), ylim=(-half, half), xlabel=a+" [mm]", ylabel=b+" [mm]")
    ax.grid(False)
    return artist


def spatial_evolution(run, snapshots, name, title, cmap, scale, norm, note=""):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, s in zip(axes.flat, snapshots):
        artist = draw_plane(ax, run, s["planes"]["xy"], name, norm, cmap, scale)
        ax.set_title(f"{s['time']*1e6:g} μs")
    last = axes.flat[-1]; last.axis("off")
    cax = last.inset_axes([.12, .2, .12, .65])
    fig.colorbar(artist, cax=cax, label=title)
    fig.suptitle(title+" · native xy centre plane · fixed colour/transfer scale")
    save(fig, run, "20_evolution_"+name, note or "Cyan: YHe=0.5. The positive normal trace is selected; all in-plane DG face traces remain independent.")


def plot_spatial(run, snapshots):
    norms = spatial_norms(snapshots)
    for s in snapshots:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        for ax, (q, label, cmap, scale) in zip(axes.flat, SPATIAL[:6]):
            artist = draw_plane(ax, run, s["planes"]["xy"], q, norms[q], cmap, scale)
            ax.set_title(label); fig.colorbar(artist, ax=ax, shrink=.76)
        fig.suptitle(f"Pullin-inspired air/helium implosion · xy · {s['time']*1e6:g} μs")
        save(fig, run, f"18_xy_fields_{s['index']:04d}", "Cyan: YHe=0.5. Common colour scales across all saved volume times. Vorticity uses the exported BR1 velocity gradients.")

        fig, axes = plt.subplots(3, 3, figsize=(13, 12))
        for row_axes, (q, label, cmap, scale) in zip(axes, SPATIAL[:3]):
            for ax, plane_name in zip(row_axes, ["xy", "xz", "yz"]):
                artist = draw_plane(ax, run, s["planes"][plane_name], q, norms[q], cmap, scale)
                ax.set_title(plane_name+" · "+label); fig.colorbar(artist, ax=ax, shrink=.75)
        fig.suptitle(f"Three centre planes · {s['time']*1e6:g} μs · shared field scales")
        save(fig, run, f"19_three_planes_{s['index']:04d}", "Cyan: YHe=0.5. Positive-side normal trace; no averaging across DG faces. Imposed roughness is not forced to be symmetric.")
    for q, label, cmap, scale in SPATIAL:
        spatial_evolution(run, snapshots, q, label, cmap, scale, norms[q])

    gradient = np.concatenate([s["planes"]["xy"]["values"]["inplane_density_gradient"] for s in snapshots])
    gref = max(float(np.quantile(gradient, .99)), 1e-12)
    for s in snapshots:
        v = s["planes"]["xy"]["values"]
        v["mock_schlieren"] = np.exp(-5*v["inplane_density_gradient"]/gref)
    spatial_evolution(run, snapshots, "mock_schlieren", "Numerical schlieren S", "gray", 1, Normalize(0, 1),
                      f"S=exp(−5 |∇plane ρ| / g99), shared g99={gref:.5g} kg/m⁴. Element-local DG derivative; face jumps and optical line integration are not included.")

    final = snapshots[-1]; plane = final["planes"]["xy"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, q, label, cmap, scale in zip(axes, ["pressure", "pressure_eos", "closure_relative"],
            ["pθ [bar]", "pEOS [bar]", "100 (pEOS−pθ) / pθ [%]"], ["magma", "magma", "RdBu_r"], [1e-5, 1e-5, 100]):
        artist = draw_plane(ax, run, plane, q, norms[q], cmap, scale)
        ax.set_title(label); fig.colorbar(artist, ax=ax, shrink=.75)
    fig.suptitle(f"Pressure closure · final xy plane · {final['time']*1e6:g} μs")
    save(fig, run, "21_final_pressure_closure", "pEOS independently recovered as T (Rair ρair + RHe ρHe); gas constants are read from run_parameters.txt.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, q, label in zip(axes, ["mu", "kappa", "D_He"], ["μ [Pa s]", "κ [W/(m K)]", "DHe [m²/s]"]):
        values = plane["values"][q]
        norm = Normalize(float(values.min()), float(values.max()))
        artist = draw_plane(ax, run, plane, q, norm, "viridis")
        ax.set_title(label); fig.colorbar(artist, ax=ax, shrink=.75)
    fig.suptitle(f"Transport coefficients · final xy plane · {final['time']*1e6:g} μs")
    save(fig, run, "22_final_transport_coefficients", "Each coefficient uses its final-plane range. These are transport coefficients, not diffusive fluxes.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    omega_limit = max(float(abs(plane["values"]["omega_normal"]).max()), 1e-12)
    for ax, q, label, cmap, scale, norm in zip(axes, ["omega_normal", "alpha", "closure_relative"],
            ["ωz [1/s]", "HG blending", "Signed closure [%]"], ["RdBu_r", "cividis", "RdBu_r"], [1, 1, 100],
            [Normalize(-omega_limit, omega_limit), norms["alpha"], norms["closure_relative"]]):
        artist = draw_plane(ax, run, plane, q, norm, cmap, scale)
        ax.set_title(label); fig.colorbar(artist, ax=ax, shrink=.75)
    fig.suptitle(f"Interface diagnostics · final xy plane · {final['time']*1e6:g} μs")
    save(fig, run, "23_final_interface_diagnostics", "Vorticity uses the final xy-plane range; the evolution panels use one global saved-time range. Cyan: YHe=0.5.")
    return dict(colour_limits={q: [float(v.vmin), float(v.vmax)] for q, v in norms.items()},
                numerical_schlieren_g99=gref, numerical_schlieren_exponential_factor=5,
                final_plane_vorticity_limit=omega_limit)


def write_report(run, projection, spatial, args):
    h, m = run.h, run.meta
    parameter_text = (run.folder/"run_parameters.txt").read_text()
    initialization = re.search(r"^Projection\s*:\s*(.+)$", parameter_text, re.MULTILINE)
    field_rms = re.search(r"Field RMS\s*:\s*([\d.eE+-]+)", parameter_text)
    he0 = float(h.integral_mass_helium.iloc[0])
    hot = h.loc[h.temperature_max.idxmax()]
    pressure_peak = h.loc[h.pressure_max.idxmax()]
    closure = np.maximum(abs(h.closure_relative_min), abs(h.closure_relative_max))
    stats = dict(source=str(run.folder.resolve()), mesh=[m["k"]]*3, degree=m["degree"], mpi_ranks=m["ranks"],
                 history_records=len(h), csv_times_us=(run.samples.time*1e6).tolist(),
                 vtk_times_us=(run.samples.loc[run.samples.vtk_written == 1, "time"]*1e6).tolist(),
                 nominal_background_impact_us=m["nominal_impact"]*1e6,
                 primary_interface="Y_He=0.5 mass fraction", initial_helium_mass_kg=he0,
                 perturbation_normalization=m["normalization"], solver_contour_method=m["contour"],
                 initialization_description=initialization[1] if initialization else "unspecified",
                 initial_field_rms=float(field_rms[1]) if field_rms else None,
                 maximum_helium_mass_relative_change=float(abs(h.change_mass_helium/he0).max()),
                 cumulative_reported_redistributed_mass_kg=float(h.species_mass_redistributed.iloc[-1]),
                 redistributed_mass_over_initial_helium_mass=float(h.species_mass_redistributed.iloc[-1]/he0),
                 final_rejected_attempts=int(h.rejected_attempts.iloc[-1]), final_positivity_failed=int(h.positivity_failed.iloc[-1]),
                 final_species_mean_repaired=int(h.species_mean_repaired.iloc[-1]),
                 maximum_closure_percent=float(closure.max()*100), maximum_closure_rms_percent=float(h.closure_rms.max()*100),
                 maximum_temperature_K=float(hot.temperature_max), temperature_peak_time_us=float(hot.time*1e6),
                 hottest_node_radius_mm=float(np.sqrt(hot.hot_x**2+hot.hot_y**2+hot.hot_z**2)*1e3),
                 maximum_pressure_bar=float(pressure_peak.pressure_max*1e-5), pressure_peak_time_us=float(pressure_peak.time*1e6),
                 minimum_temperature_K=float(h.temperature_min.min()), minimum_density=float(h.density_min.min()),
                 final_mean_interface_radius_mm=float(h.interface_mean_radius.iloc[-1]*1e3),
                 final_interface_radius_rms_mm=float(h.interface_rms.iloc[-1]*1e3),
                 minimum_valid_interface_directions=int(h.interface_valid_rays.min()),
                 undefined_history_counts={q: int((~np.isfinite(h[q])).sum()) for q in h.select_dtypes(include="number") if not np.isfinite(h[q]).all()},
                 projection=projection, native_vtk_validation=run.validation, spatial_display=spatial)
    paths = sorted(run.output.glob("*.png"))
    stats["png_files"] = [p.name for p in paths]
    (run.output/"plot_summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    command = [sys.executable, str(Path(__file__).resolve()), str(args.run.resolve()), "--dpi", str(args.dpi)]
    if args.csv_only: command.append("--csv-only")
    command.extend(["--output-dir", str(args.run.resolve()/"plots")])
    (run.output/"plot_command.txt").write_text(" ".join(shlex.quote(x) for x in command)+"\n")
    listing = "\n".join(f"- [{p.name}]({p.name})" for p in paths)
    text = f'''# Pullin 空气–氦气内爆 / {args.run.name} 后处理

数据：`{run.folder}`。复用Pullin专用脚本及既有球形Riemann绘图器的raw-appended VTU读取工具。本次只读取已有数据、统计和绘图，没有运行或修改求解器。

## 本批参数与数据时刻

- 网格{m['k']}³，N={m['degree']}，{m['ranks']}个MPI进程，h={m['h']*1e3:g} mm。计算域[-{m['half']*1e3:g},{m['half']*1e3:g}] mm立方体。
- He内、空气外；Chapman–Enskog输运；独立theta压力平衡模型。
- 主界面为 **YHe=0.5（质量分数）**，与XHe=0.5不同。
- 初始R=R0−a0|f|；R0=25.4 mm，a0/R0=0.03，输入f的球谐带32–48，l0=40。a0/R0不等于角向半径RMS。
- 本批扰动归一化为 `{m['normalization']}`，原始f的RMS为{stats['initial_field_rms']}；初值构造为 `{stats['initialization_description']}`。与其他批次比较前需先确认这些条件一致。
- 求解器界面CSV采用 `{m['contour']}`；它与可视化中的相邻LGL分片线性/三线性显示不是同一提取口径。
- 41组界面/射线CSV，0–40 μs、间隔1 μs；5个三维VTK，0、10、20、30、40 μs。历史包含Progress诊断，共{len(h)}行。
- 名义背景Rs=R0时刻{m['nominal_impact']*1e6:.6f} μs仅作定位线，不当作粗网格扰动气泡的真实接触时刻。

## 图组

- 01–10：波位置候选、有效射线数与Mach；界面压缩/RMS/质心；核心平均压力和温度峰值位置；闭合差；瞬时收支；开放域变化；极值/HG；修复重试；输运系数；初始纯空气背景。
- 11–14：理论初始表面与投影界面的差异；角向半径演化；半径球谐谱；原始f系数及功率。
- 15–16：求解器CSV径向演化与代表方向对比，含26 μs真实CSV样本。
- 17：5个VTK时刻的原始保存场径向迹，单元面两侧端点均保留。
- 18–19：每个保存时刻的xy六联图、xy/xz/yz三个中心切面。
- 20：密度、压力、温度、YHe、有符号法向涡量、HG、带符号闭合差和黑白数值纹影演化。
- 21–23：最终两种压力/闭合差、输运系数、界面与涡量/HG/闭合位置对照。

共{len(paths)}张PNG；不额外生成矢量图。完整文件索引在文末。

## 初始投影与演化的区分

理论初始表面平均半径/RMS约{projection['theoretical_initial_mean_mm']:.6f}/{projection['theoretical_initial_rms_mm']:.6f} mm；求解器输出的初始YHe=0.5界面（{m['contour']}轮廓）约{projection['projected_initial_mean_mm']:.6f}/{projection['projected_initial_rms_mm']:.6f} mm。该差异包含初值投影和轮廓提取，在演化前已经存在，图11专门展示，不能归到后续物理扩散或失稳。

球谐f与半径R0−a0|f|的功率谱不同，图13和14没有把两者当同一物理量叠加。半径谱去掉l=0，给出P_l和P_l/(4π平均半径²)。主波长约2πR0/40，只跨约{2*np.pi*m['radius']/40/m['h']:.2f}个DG单元；本批没有提供网格收敛证据。角向差异既包含规定扰动，也包含投影、网格和采样效应。

## 径向与切面方法

空间用mm，绝对物理时间用μs。所有空间图只取实际保存的5帧VTK；同一物理量在本批所有时刻和三个切面共用色标。最终界面细节图的涡量另用最终xy切面的范围，图注已明确说明。输运系数细节图也使用各系数的最终切面范围。

VTK保留独立LGL节点。中心切面固定选法向正侧单元的下侧面；平面内两侧DG迹不合并。着色三角形只建在单元内部的相邻LGL节点之间，不跨面三次样条、不做全局点云插值。青色轮廓通过局部偏密度差rhoHe−rhoAir=0绘制，对应YHe=0.5。

CSV射线为求解器提供的均匀位置采样，从单元内分片三线性重构的守恒状态恢复物理量；CSV在一个坐标只存一侧迹。图15/16按所属DG单元分段，不跨面连线。原始VTK图17在每个DG单元内对保存的物理量做凸三线性采样，显式保留两个端点迹；与CSV重构守恒量后恢复物理量的顺序不同，二者不保证逐点相同。没有把CSV伪装成完整原始LGL剖面。

涡量来自程序导出的BR1速度梯度。数值纹影额外从保存的密度LGL场计算单元内二维DG梯度，采用固定映射S=exp(−5|grad_plane rho|/g99)，g99由所有保存时刻的xy梯度节点共同确定；不是逐帧调对比度。它不包含DG面跳跃分布项，也不是沿光路积分的实验纹影；不改变原始激波厚度。

## 关键记录与限制

- 历史最高温度{stats['maximum_temperature_K']:.6f} K，时刻{stats['temperature_peak_time_us']:.6f} μs，峰值节点距球心{stats['hottest_node_radius_mm']:.6f} mm；最高压力{stats['maximum_pressure_bar']:.6f} bar，时刻{stats['pressure_peak_time_us']:.6f} μs。
- 26 μs没有三维快照。该时刻只有历史、界面和26条射线CSV；20、30 μs切面不能当作26 μs峰值或接触瞬间图。射线也不一定穿过全局最热节点。
- 最大压力闭合L∞约{stats['maximum_closure_percent']:.6f}%，最大RMS约{stats['maximum_closure_rms_percent']:.6f}%。带符号空间图与极值历史均保留正负号。
- 最终界面平均半径/RMS约{stats['final_mean_interface_radius_mm']:.6f}/{stats['final_interface_radius_rms_mm']:.6f} mm。
- 氦质量相对初值变化绝对值最大{stats['maximum_helium_mass_relative_change']:.6g}；程序报告累计重分配质量/初始氦质量约{stats['redistributed_mass_over_initial_helium_mass']:.6g}。
- 最终记录重试{stats['final_rejected_attempts']}、positivity_failed={stats['final_positivity_failed']}、species_mean_repaired={stats['final_species_mean_repaired']}。这些累计阶段/单元及尝试计数不等于独立单元数量，也不能只用计数大小判断修复质量是否主导演化。
- 收支图为instantaneous integral(RHS)+outward numerical flux，量纲为kg/s、N、W；不是累计守恒误差。开放边界下空气质量和能量的原始变化允许非零。
- 驱动纯空气背景不是含气泡NS精确解。未叠加旧内爆参考，不宣称论文严格复现或完成物理验证。
- mu、kappa、DHe是输运系数；当前输出没有组分扩散、Fourier及扩散焓通量，未从系数伪造通量。
- 波候选没有检出时的NaN保留为断线，不解释为波到达球心，也不跨缺测时段插值。

## 数据核对和复现

每帧读取全部MPI分片，检查20个字段、坐标、独立DG单元覆盖、实际时间和正性。LGL求积重算总能量、空气/氦质量和动量，并重算固定核心求积体积/平均压力，与同刻历史核对。EOS压力由T和偏密度及参数文件物性常数独立恢复。详见 `plot_summary.json` 中逐帧检查。

脚本：`{Path(__file__).resolve()}`。

`plot_command.txt` 保存复现命令，`plot_summary.json` 保存图像清单、统计、色标及校验。没有修改原始输出文件。

## 全部图片

{listing}
'''
    (run.output/"README.md").write_text(text)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One job or batch directory")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--csv-only", action="store_true", help="Skip native VTK field plots")
    args = parser.parse_args()
    configure_plot_style()
    output = args.output_dir or args.run/"plots"
    run = Run.load(args.run, output, args.dpi)
    print(f"Loaded {len(run.samples)} CSV times and {len(run.h)} history records", flush=True)
    plot_histories(run)
    projection = plot_interfaces(run)
    plot_csv_rays(run)
    spatial = {}
    if not args.csv_only:
        geometry = native_ray_geometry(run)
        snapshots = []
        for row in run.samples.itertuples(index=False):
            if row.vtk_written:
                print(f"Reading {row.stem}: {run.meta['ranks']} MPI VTU shards", flush=True)
                snapshots.append(read_native_snapshot(run, row, geometry))
        if snapshots:
            plot_native_rays(run, snapshots)
            spatial = plot_spatial(run, snapshots)
    stats = write_report(run, projection, spatial, args)
    print(f"Completed {len(stats['png_files'])} PNGs in {output}", flush=True)


if __name__ == "__main__": main()
