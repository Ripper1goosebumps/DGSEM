#!/usr/bin/env python3
"""PNG diagnostics for concentric_shock_bubble_mpi / reference_v3.

Reuses the spherical-implosion plotter's raw-VTU reader, native centre-plane
extraction, segmented ray plotting and core diagnostics. Reference v3 uses
conservative space/time interpolation, matching the solver rather than v2.
Opposite-axis tests use mirrored element-local LGL traces from VTU, not the
incompatible positive-side traces selected by the CSV sampler at DG faces.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"euler"))
import plot_3d_spherical_implosion_mpi as impl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd

FIELDS = ["density", "radial_velocity", "pressure", "temperature", "Y_He", "theta"]
LABELS = [r"$\rho$ (kg m$^{-3}$)", r"$u_r$ (m s$^{-1}$)", "$p$ (MPa)",
          "$T$ (K)", r"$Y_{\mathrm{He}}$", r"$\theta$"]
SCALES = [1., 1., 1e-6, 1., 1., 1.]
save, legend = impl.save, impl.legend


@dataclass
class BubbleRun(impl.Run):
    bubble: pd.DataFrame
    vtk: dict[float, Path]

    @classmethod
    def load(cls, root, output):
        path = impl.one(root, "concentric_shock_bubble_3d_mpi_history.csv")
        h = pd.read_csv(path).sort_values("time").reset_index(drop=True)
        d = pd.read_csv(path.with_name("concentric_bubble_diagnostics.csv")).sort_values("time").reset_index(drop=True)
        if not np.array_equal(h.time, d.time) or np.any(np.diff(h.time) <= 0):
            raise ValueError("Basic/bubble history times differ or are not increasing")
        rays, shells, vtk = {}, {}, {}
        for p in sorted(path.parent.glob("concentric_bubble_*_rays.csv")):
            frame = pd.read_csv(p).sort_values(["direction", "r"]).reset_index(drop=True)
            t = float(frame.time.iloc[0])
            if frame.direction.nunique() != 26 or frame.groupby("direction").size().nunique() != 1:
                raise ValueError(f"Incomplete 26-direction rays: {p}")
            r = frame.loc[frame.direction == 0, "r"].to_numpy()
            if not np.allclose(frame.r.to_numpy().reshape(26, -1), r, rtol=0, atol=1e-15):
                raise ValueError(f"Radii differ between directions: {p}")
            rays[t] = frame
            shells[t] = pd.read_csv(p.with_name(p.name.replace("_rays", "_shells")))
            candidate = p.with_name(p.name.replace("_rays.csv", ".pvtu"))
            if candidate.is_file(): vtk[t] = candidate
        return cls(path.parent, h, rays, shells, int(h.num_elements_x.iloc[0]),
                   int(h.degree.iloc[0]), impl.COLORS[0], output, d, vtk)


class ReferenceV3(impl.Reference):
    def __init__(self, directory, times):
        path = impl.one(directory, "reference_1d.csv")
        with path.open() as f:
            if f.readline().strip() != "# spherical_implosion_reference_v3":
                raise ValueError("This plotter requires conservative reference_v3")
        super().__init__(directory, times)
        if self.meta.get("problem") != "concentric-bubble":
            raise ValueError("A bubble reference is required, not an implosion background")
        self.b = pd.read_csv(path.with_name("reference_bubble_history.csv"))
        if not np.array_equal(self.h.time, self.b.time):
            raise ValueError("Reference histories use different clocks")
        self.r0 = float(self.meta["bubble_radius"])

    def derived(self, p):
        m = self.meta; y = p["Y_He"]
        gas = (1-y)*m["gas_constant"]+y*m["gas_constant_helium"]
        cv = ((1-y)*m["gas_constant"]/(m["gamma"]-1)
              +y*m["gas_constant_helium"]/(m["gamma_helium"]-1))
        p["temperature"] = p["pressure"]*p["theta"]/(p["density"]*cv)
        p["X_He"] = y*m["gas_constant_helium"]/gas
        p["closure_relative"] = p["theta"]*gas/cv-1
        return p

    def profile(self, t, radius, coarse=False):
        """Mirror C++ Reference::evaluateMixture, including its origin rule."""
        radius = np.asarray(radius, dtype=float)
        i, j, a = self.bracket(t); samples = []
        prefix = "coarse_" if coarse else ""
        for idx in [i, j]:
            d = self.frames[self.times[idx]]; r = d.r.to_numpy()
            rho, u, p, y, theta = [d[prefix+k].to_numpy() for k in
                                  ["density", "radial_velocity", "pressure", "Y_He", "theta"]]
            q = np.array([rho*u, p*theta+.5*rho*u*u, rho*(1-y), rho*y, theta])
            v = np.array([np.interp(radius, r, component) for component in q])
            # At r <= first shell centre the solver first scales the primitive
            # radial velocity, then encodes its energy (pressure unchanged).
            inner = radius <= r[0]
            ur0 = u[0]*radius[inner]/r[0]
            v[0, inner] = rho[0]*ur0
            v[1, inner] = p[0]*theta[0]+.5*rho[0]*ur0**2
            samples.append(v)
        q = (1-a)*samples[0]+a*samples[1]
        rho = q[2]+q[3]
        state = {"density": rho, "radial_velocity": q[0]/rho,
                 "pressure": (q[1]-.5*q[0]**2/rho)/q[4], "Y_He": q[3]/rho, "theta": q[4]}
        return self.derived(state)

    def radial_grid(self, t):
        i, _, _ = self.bracket(t)
        r = self.frames[self.times[i]].r.to_numpy()
        return np.r_[0., r[r <= impl.HALF]]


def event_times(root, run):
    b = pd.read_csv(impl.one(root, "reference_bubble_history.csv"))
    first_transmitted = float(b.loc[b.transmitted_radius > 0, "time"].iloc[0])
    first_outward = float(b.loc[b.outward_shock_radius > 0, "time"].iloc[0])
    events = {"first_transmitted_candidate": first_transmitted,
              "first_outward_candidate": first_outward,
              "reference_temperature_peak": float(b.loc[b.temperature_max.idxmax(), "time"]),
              "reference_core_pressure_peak": float(b.loc[b.core_pressure_mean.idxmax(), "time"]),
              "reference_minimum_interface": float(b.loc[b.interface_radius.idxmin(), "time"]),
              "three_d_temperature_peak": float(run.bubble.loc[run.bubble.temperature_max.idxmax(), "time"]),
              "three_d_core_pressure_peak": float(run.history.loc[run.history.core_pressure_mean.idxmax(), "time"])}
    available = np.array(sorted(run.rays))
    def before(t): return float(available[available < t][-1])
    def after(t): return float(available[available >= t][0])
    times = sorted({float(available[0]), before(first_transmitted), after(first_transmitted),
                    before(first_outward), after(first_outward),
                    float(available[np.argmin(abs(available-events["reference_core_pressure_peak"]))]),
                    after(events["three_d_core_pressure_peak"]), float(available[-1])})
    return events, times


def mark_events(axes, events):
    # No asserted exact collision/focus time: these are explicitly detected
    # candidates, labelled in the figure footer / README.
    for ax in np.asarray(axes).flat:
        for key in ["first_transmitted_candidate", "first_outward_candidate"]:
            ax.axvline(events[key]*1e6, color=".65", ls=":", lw=.75, zorder=0)


def wave_interface_history(run, ref, events, dpi):
    d = run.bubble; b = ref.b; t = d.time*1e6; rt = b.time*1e6
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, field, count, title in zip(axes,
            ["incident_radius", "transmitted_radius", "outward_shock_radius"],
            ["incident_valid_rays", "transmitted_valid_rays", "outward_valid_rays"],
            ["Air-side incident candidates", "He-side transmitted candidates", "Outward compression candidates"]):
        ax.plot(t, impl.nonzero(d[field])*1e3, "-", color=run.color, lw=1.1, label="3D mean of valid directions")
        ax.scatter(t, impl.nonzero(d[field])*1e3, c=d[count], cmap="viridis", vmin=0, vmax=26, s=10)
        ax.plot(rt, impl.nonzero(b[field])*1e3, "k-", lw=1.4, label="1D 4096 native-shell diagnostic")
        ax.plot(t, impl.nonzero(d["reference_"+field])*1e3, ":", color="#ce532c", lw=1.3,
                label="1D sampled on the 3D ray radii")
        ax.set_title(title); ax.set_ylabel("Candidate radius (mm)"); ax.set_ylim(bottom=0)
    legend(axes[0], ncol=2)
    # A separate scalar mappable makes the 0..26 count convention explicit.
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 26), cmap="viridis"),
                 ax=list(axes), label="Valid 3D directions (point colour)", fraction=.025, pad=.02)
    impl.time_axes(axes); mark_events(axes, events)
    fig.suptitle("Wave candidates: incident, transmitted and outward compression")
    # Colourbar has its own axes, so use manual bounds instead of tight_layout.
    fig.subplots_adjust(left=.10, right=.82, top=.91, bottom=.09, hspace=.25)
    fig.text(.5, .015, "Zero = undetected (curve broken). Candidates may switch waves; sparse detections are not labelled reflected shocks.",
             ha="center", fontsize=8)
    run.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(run.output/"01_wave_candidates.png", dpi=dpi); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    valid = d.interface_valid_rays > 0
    lo = d.interface_min.where(valid)/ref.r0
    hi = d.interface_max.where(valid)/ref.r0
    ax = axes[0, 0]
    ax.fill_between(t, lo, hi, color=run.color, alpha=.2, label="26-direction min/max")
    ax.plot(t, d.interface_radius.where(valid)/ref.r0, color=run.color, label="3D interface mean")
    ax.plot(rt, b.interface_radius.where(b.interface_valid > 0)/ref.r0, "k-", label="1D 4096")
    ax.plot(rt, impl.nonzero(b.coarse_interface_radius)/ref.r0, "--", color=".5", label="1D 2048")
    ax.set_ylabel(r"$R_b/R_{b,0}$"); legend(ax, ncol=2)
    axes[0, 1].plot(t, impl.nonzero(d.interface_width)*1e3, color=run.color, label="3D")
    axes[0, 1].plot(rt, impl.nonzero(b.interface_width)*1e3, "k-", label="1D 4096")
    axes[0, 1].set_ylabel("XHe=0.9 to 0.1 thickness (mm)"); legend(axes[0, 1])
    h = float(run.history.mesh_size.iloc[0])
    axes[1, 0].fill_between(t, 2*d.interface_min.where(valid)/h, 2*d.interface_max.where(valid)/h, color=run.color, alpha=.2)
    axes[1, 0].plot(t, 2*d.interface_radius.where(valid)/h, color=run.color, label="3D")
    axes[1, 0].plot(rt, 2*b.interface_radius/h, "k-", label="Reference diameter / 3D h")
    axes[1, 0].set_ylabel(r"Cells across diameter: $n_D=2R_b/h$"); legend(axes[1, 0])
    axes[1, 1].plot(t, 100*(d.interface_max-d.interface_min).where(valid)/d.interface_radius, color=run.color)
    axes[1, 1].set_ylabel("Directional (max−min) / mean (%)")
    impl.time_axes(axes); mark_events(axes, events)
    fig.suptitle("Material-interface compression, width and Cartesian-grid resolution")
    save(fig, run.output, "02_interface_compression", dpi,
         "Interface = outermost decreasing XHe=0.5 crossing; width includes physical and numerical mixing. Dotted times: 1D candidate onsets.")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.7), sharex=True)
    axes[0].plot(t, d.equivalent_radius/ref.r0, color=run.color, label="3D equivalent volume radius")
    er = (3*d.reference_mole_fraction_volume/(4*np.pi))**(1/3)
    axes[0].plot(t, er/ref.r0, ":", color="k", label="1D at same 3D quadrature")
    axes[0].plot(t, d.interface_radius/ref.r0, "--", color=run.color, label="3D XHe=0.5 radius")
    axes[0].set_ylabel("Radius / initial bubble radius"); legend(axes[0], ncol=2)
    axes[1].plot(t, d.mole_fraction_volume/d.mole_fraction_volume.iloc[0], color=run.color, label="3D")
    axes[1].plot(t, d.reference_mole_fraction_volume/d.reference_mole_fraction_volume.iloc[0], "k:", label="1D at same 3D quadrature")
    axes[1].set_ylabel(r"$\int X_{He}dV$ / its initial value"); legend(axes[1])
    impl.time_axes(axes)
    fig.suptitle("Bubble volume proxy and threshold-radius sensitivity")
    save(fig, run.output, "03_volume_and_equivalent_radius", dpi,
         "The integral of mole fraction is a volume proxy, not an independently transported VOF or helium mass radius.")


def limits(values):
    a = np.concatenate([np.ravel(v) for v in values])
    a = a[np.isfinite(a)]
    lo, hi = float(a.min()), float(a.max())
    pad = max(.07*(hi-lo), abs(hi)*1e-4, 1e-10)
    return lo-pad, hi+pad


def radial_profiles(run, ref, times, dpi):
    errors = {}
    for t in times:
        d = run.rays[t]; base = d[d.direction == 0]; r = base.r.to_numpy()
        tested = ref.profile(t, r)
        for field in FIELDS+["X_He"]:
            export = base["reference_"+field].to_numpy()
            delta = float(np.max(np.abs(tested[field]-export)))
            errors[field] = max(errors.get(field, 0), delta)
            if not np.allclose(tested[field], export, rtol=4e-11, atol=2e-8):
                raise ValueError(f"Conservative v3 reference mismatch: {field}, t={t}: {delta}")
        rr = ref.radial_grid(t); fine = ref.profile(t, rr)
        row = run.bubble.iloc[np.argmin(abs(run.bubble.time-t))]
        radii = [row.interface_min, row.interface_max, row.reference_interface_radius]
        pad = max(.004, .75*row.interface_width)
        window = (max(0, min(radii)-pad)*1e3, min(impl.HALF, max(radii)+pad)*1e3)
        for mode, xlim in [("full", (0, impl.HALF*1e3)), ("interface", window), ("core", (0, 25.4))]:
            fig, axes = plt.subplots(3, 2, figsize=(11.5, 10), sharex=True)
            for ax, field, factor, label in zip(axes.flat, FIELDS, SCALES, LABELS):
                ax.plot(rr*1e3, fine[field]*factor, "k-", lw=1.4, label="1D 4096 (v3)")
                values = [fine[field][(rr*1e3 >= xlim[0])&(rr*1e3 <= xlim[1])]*factor]
                for dr, title, color in zip([0, 6, 18], ["+x axis", "+xy face diagonal", "+xyz body diagonal"], impl.RAY_COLORS):
                    ray = d[d.direction == dr]
                    impl.ray_segments(ax, run, ray, field, factor, colors=color, linewidths=1.3, label=title)
                    values.append(ray.loc[ray.r.between(xlim[0]*1e-3, xlim[1]*1e-3), field].to_numpy()*factor)
                ax.set_xlim(*xlim); ax.set_ylim(*limits(values))
                ax.set_ylabel(label); ax.set_xlabel("Radius (mm)")
                ax.axvline(row.reference_interface_radius*1e3, color=".45", ls=":", lw=.8)
                if field == "Y_He": ax.set_ylim(-.04, 1.04)
            legend(axes[0, 0], ncol=2)
            fig.suptitle(f"Concentric bubble · {run.label} · {t*1e6:g} μs · {mode} view")
            save(fig, run.output, f"profiles_{t*1e6:08.3f}us_{mode}", dpi,
                 "Cellwise conservative CSV samples, no spline; breaks at DG element changes. Dotted radius: 1D XHe=0.5 interface.")
    return errors


def reference_checks(ref, times, events, output, dpi):
    b, h = ref.b, ref.h; t = b.time*1e6
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True)
    for ax, fine, coarse, factor, label in [
        (axes[0, 0], b.interface_radius, b.coarse_interface_radius, 1e3, "Interface radius (mm)"),
        (axes[0, 1], h.core_pressure_mean, h.core_pressure_mean_coarse, 1e-6, "Core mean pressure (MPa)"),
        (axes[1, 0], h.core_total_energy, h.core_total_energy_coarse, 1., "Core total energy (J)")]:
        ax.plot(t, fine*factor, "k-", label="4096 spherical shells")
        ax.plot(t, coarse*factor, "--", color="#ce532c", label="2048 spherical shells")
        ax.set_ylabel(label); legend(ax)
    axes[1, 1].plot(t, 100*(b.coarse_interface_radius/b.interface_radius-1), label="Interface radius")
    axes[1, 1].plot(t, 100*(h.core_pressure_mean_coarse/h.core_pressure_mean-1), label="Core pressure")
    axes[1, 1].plot(t, 100*(h.core_total_energy_coarse/h.core_total_energy-1), label="Core total energy")
    axes[1, 1].set_ylabel("(Coarse / fine − 1) (%)"); legend(axes[1, 1])
    impl.time_axes(axes, 0); mark_events(axes, events)
    fig.suptitle("Reference reliability: native 2048 / 4096 spherical-shell histories")
    save(fig, output, "01_reference_grid_comparison", dpi,
         "Fixed core radius 12.7 mm. Agreement in these integrals does not prove convergence of the centre temperature peak.")

    for t in times:
        rr = ref.radial_grid(t); fine, coarse = ref.profile(t, rr), ref.profile(t, rr, True)
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True)
        for ax, field, factor, label in zip(axes.flat, FIELDS, SCALES, LABELS):
            ax.plot(rr*1e3, fine[field]*factor, "k-", lw=1.4, label="4096")
            ax.plot(rr*1e3, coarse[field]*factor, "--", color="#ce532c", lw=1.1, label="2048 exported interpolant")
            ax.set_xlim(0, impl.HALF*1e3); ax.set_ylabel(label); ax.set_xlabel("Radius (mm)")
        legend(axes[0, 0]); fig.suptitle(f"1D reference radial states · {t*1e6:g} μs (absolute)")
        save(fig, output, f"reference_profiles_{t*1e6:08.3f}us", dpi,
             "Coarse primitives are exported interpolated onto fine radii; resampling can affect local interface/temperature peaks.")

    special = [events["first_outward_candidate"]-.5e-6,
               events["reference_temperature_peak"], events["reference_core_pressure_peak"]]
    fig, axes = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
    for col, t in enumerate(special):
        r = ref.radial_grid(t); fine, coarse = ref.profile(t, r), ref.profile(t, r, True)
        for row, field, factor, label in zip(range(4), ["density", "pressure", "temperature", "Y_He"],
                                             [1, 1e-6, 1, 1], [LABELS[0], LABELS[2], LABELS[3], LABELS[4]]):
            ax = axes[row, col]
            ax.plot(r*1e3, fine[field]*factor, "k-", label="4096")
            ax.plot(r*1e3, coarse[field]*factor, "--", color="#ce532c", label="2048 exported")
            ax.set_xlim(0, 25.4); ax.set_ylim(*limits([fine[field][r <= .0254]*factor, coarse[field][r <= .0254]*factor]))
            if col == 0: ax.set_ylabel(label)
            if row == 0: ax.set_title(f"{t*1e6:g} μs")
            if row == 3: ax.set_xlabel("Radius (mm)")
    legend(axes[0, 0]); fig.suptitle("1D centre detail: before outward detection / Tmax peak / core-pressure peak")
    save(fig, output, "reference_core_event_details", dpi,
         "These event times come from this bubble reference. Centre temperature and density can remain grid-sensitive.")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, key, label in [
        (axes[0, 0], "mass_air_balance", "Cumulative air balance (kg)"),
        (axes[0, 1], "mass_helium_balance", "Cumulative helium balance (kg)"),
        (axes[1, 0], "energy_balance", "Cumulative energy balance (J)"),
        (axes[1, 1], "closure_relative_linf", "Closure relative Linf")]:
        ax.plot(h.time*1e6, h[key], color="k"); ax.set_ylabel(label)
    impl.time_axes(axes, 0); fig.suptitle("1D reference budgets and pressure closure")
    save(fig, output, "reference_cumulative_budgets_closure", dpi,
         "Reference balances are cumulative (kg, J). Three-dimensional instantaneous rate balances are shown separately.")


def temperature_diagnostics(run, ref, events, times, dpi):
    d, b = run.bubble, ref.b; t = d.time*1e6
    radius = np.linalg.norm(d[["temperature_peak_x", "temperature_peak_y", "temperature_peak_z"]], axis=1)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    axes[0, 0].plot(t, d.temperature_max, color=run.color, label="3D nodal Tmax")
    axes[0, 0].plot(b.time*1e6, b.temperature_max, "k-", label="1D 4096 shell-centre Tmax")
    axes[0, 0].set_ylabel("Maximum temperature (K)"); legend(axes[0, 0])
    axes[0, 1].plot(t, radius*1e3, color=run.color, label="3D Tmax radius")
    axes[0, 1].plot(b.time*1e6, b.temperature_peak_radius*1e3, "k-", label="1D Tmax radius")
    axes[0, 1].fill_between(t, d.interface_min*1e3, d.interface_max*1e3, color=".6", alpha=.2, label="3D interface range")
    axes[0, 1].plot(b.time*1e6, b.interface_radius*1e3, "k:", label="1D interface")
    axes[0, 1].set_ylabel("Radius (mm)"); legend(axes[0, 1], ncol=2)
    for ax, key, label in [(axes[1, 0], "temperature_peak_Y_He", "YHe at 3D Tmax node"),
                            (axes[1, 1], "temperature_peak_alpha", "HG alpha at 3D Tmax node"),
                            (axes[2, 0], "temperature_peak_density", "Density at 3D Tmax (kg/m³)"),
                            (axes[2, 1], "temperature_peak_pressure", "Pressure at 3D Tmax (MPa)")]:
        ax.plot(t, d[key]*(1e-6 if key.endswith("pressure") else 1), color=run.color); ax.set_ylabel(label)
    impl.time_axes(axes); mark_events(axes, events)
    fig.suptitle("Temperature maxima: amplitude, location and local nodal state")
    save(fig, run.output, "temperature_peak_history", dpi,
         "The maximum can switch between spatial structures. Reference and 3D peaks are sampled differently; pressure agreement is insufficient.")

    chosen = sorted({min(times, key=lambda q: abs(q-events[k])) for k in
                     ["reference_temperature_peak", "reference_core_pressure_peak", "three_d_temperature_peak"]}
                    | {max(times)})
    fig, axes = plt.subplots(3, len(chosen), figsize=(4.1*len(chosen), 10), sharex=True, squeeze=False)
    for col, time in enumerate(chosen):
        d = run.rays[time]; r = ref.radial_grid(time); fine = ref.profile(time, r)
        for row, field, factor, label in zip(range(3), ["temperature", "density", "closure_relative"],
                                             [1, 1, 100], [LABELS[3], LABELS[0], "Signed pressure closure (%)"]):
            ax = axes[row, col]
            ax.plot(r*1e3, fine[field]*factor, "k-", lw=1.3, label="1D 4096")
            for dr, title, color in zip([0, 6, 18], ["Axis", "Face diagonal", "Body diagonal"], impl.RAY_COLORS):
                impl.ray_segments(ax, run, d[d.direction == dr], field, factor, colors=color, linewidths=1.1, label=title)
            ax.set_xlim(0, 35.)
            if row == 2: ax.axhline(0, color=".6", lw=.6)
            if col == 0: ax.set_ylabel(label)
            if row == 0: ax.set_title(f"{time*1e6:g} μs")
            if row == 2: ax.set_xlabel("Radius (mm)")
    legend(axes[0, 0], ncol=2)
    fig.suptitle("Temperature, density and signed pressure closure near the centre/interface")
    save(fig, run.output, "temperature_density_closure_profiles", dpi,
         "Stored snapshots nearest reported maxima, plus final state; no temporal reconstruction of unavailable 3D fields.")


def symmetry_and_repairs(run, ref, times, events, dpi):
    d, h = run.bubble, run.history; t = d.time*1e6
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes[0, 0].fill_between(t, d.interface_min*1e3, d.interface_max*1e3, color=run.color, alpha=.25, label="26-direction range")
    axes[0, 0].plot(t, d.interface_radius*1e3, color=run.color, label="3D mean")
    axes[0, 0].plot(ref.b.time*1e6, ref.b.interface_radius*1e3, "k-", label="1D 4096")
    axes[0, 0].set_ylabel("Interface radius (mm)"); legend(axes[0, 0])
    for axis in "xyz": axes[0, 1].plot(t, d["helium_center_"+axis]*1e3, label=axis)
    axes[0, 1].set_ylabel("Helium centroid component (mm)"); legend(axes[0, 1], ncol=3)
    for key in ["tangential_rms", "tangential_max"]: axes[1, 0].plot(t, h[key], label=key)
    axes[1, 0].set_ylabel("Tangential velocity (m/s)"); legend(axes[1, 0])
    for key in ["interface_valid_rays", "incident_valid_rays", "transmitted_valid_rays", "outward_valid_rays"]:
        axes[1, 1].plot(t, d[key], label=key)
    axes[1, 1].set_ylabel("Detected directions / 26"); axes[1, 1].set_ylim(-1, 28); legend(axes[1, 1], ncol=2)
    impl.time_axes(axes); fig.suptitle("Spherical symmetry: interface range, helium centroid and tangential flow")
    save(fig, run.output, "symmetry_history", dpi,
         "CSV interface/26-ray diagnostics retain their positive-side trace convention; matched mirrored VTU traces are checked separately.")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for time, color in zip(times, plt.cm.viridis(np.linspace(.05, .9, len(times)))):
        f = run.rays[time]
        for ax, field in zip(axes, ["pressure", "density"]):
            values = f[field].to_numpy().reshape(26, -1)
            spread = 100*values.std(axis=0)/np.abs(values.mean(axis=0))
            ax.plot(f[f.direction == 0].r*1e3, spread, color=color, label=f"{time*1e6:g} μs", lw=1)
            ax.set_ylabel(field.capitalize()+": directional σ / mean (%)")
            ax.set_xlim(0, impl.HALF*1e3)
    legend(axes[0], ncol=4); axes[1].set_xlabel("Radius (mm)")
    fig.suptitle("Spread across 26 exported rays at identical radii")
    save(fig, run.output, "symmetry_26_ray_spread", dpi,
         "Includes sampling/trace choices; not a pure angular-error norm. Shell standard deviations also include radial-bin variation and are not used.")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    m0 = float(d.initial_helium_mass.iloc[0])
    axes[0, 0].plot(t, (d.helium_mass-m0)/m0, color=run.color, label="(He mass − M0) / M0")
    axes[0, 0].set_ylabel("Relative helium-mass change"); legend(axes[0, 0])
    axes[0, 1].plot(t, d.helium_rate_balance, label="Helium")
    axes[0, 1].plot(t, d.air_rate_balance, label="Air")
    axes[0, 1].set_ylabel("Instantaneous species balance (kg/s)"); legend(axes[0, 1])
    axes[1, 0].plot(t, h.energy_rate_balance, color=run.color)
    axes[1, 0].set_ylabel("Instantaneous energy balance (W)")
    axes[1, 1].plot(t, d.species_mass_redistributed/m0, color=run.color)
    axes[1, 1].set_ylabel("Cumulative redistributed mass / M0")
    axes[2, 0].plot(t, 100*h.closure_relative_linf, color=run.color, label="3D Linf")
    axes[2, 0].plot(ref.h.time*1e6, 100*ref.h.closure_relative_linf, "k-", label="1D 4096 Linf")
    axes[2, 0].set_ylabel("Absolute closure Linf (%)"); legend(axes[2, 0])
    for key in ["species_mean_repaired", "species_mean_compensated"]:
        axes[2, 1].plot(t, d[key], label=key)
    axes[2, 1].set_ylabel("Cumulative repair/compensation counts"); legend(axes[2, 1])
    impl.time_axes(axes); mark_events(axes, events)
    fig.suptitle("Mass budgets, pressure closure and conservative species repair")
    save(fig, run.output, "budgets_and_species_repair", dpi,
         "3D balances are instantaneous rates. Repair totals include stages of rejected steps; redistributed mass is not net mass loss.")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True)
    axes[0, 0].plot(t, d.helium_mass*1e6, color=run.color, label="3D")
    axes[0, 0].plot(t, d.reference_helium_mass*1e6, "k-", label="1D shell integral")
    axes[0, 0].plot(t, d.reference_helium_mass_same_quadrature*1e6, "k:", label="1D at 3D quadrature")
    axes[0, 0].axhline(d.analytic_t0_helium_mass.iloc[0]*1e6, color=".5", ls="--", label="Analytic t=0 geometry")
    axes[0, 0].set_ylabel("Helium mass (mg)"); legend(axes[0, 0], ncol=2)
    for key in ["Y_He_min", "Y_He_max"]: axes[0, 1].plot(t, d[key], label=key)
    axes[0, 1].set_ylabel("Mass-fraction extrema"); legend(axes[0, 1])
    for key in ["positivity_limited", "positivity_failed", "hllc_fallbacks", "rejected_attempts"]:
        axes[1, 0].plot(t, h[key], label=key)
    axes[1, 0].set_yscale("symlog", linthresh=1)
    axes[1, 0].set_ylabel("Cumulative reported counters"); legend(axes[1, 0], ncol=2)
    for key in ["alpha_max", "alpha_mean", "active_fraction"]: axes[1, 1].plot(t, h[key], label=key)
    axes[1, 1].set_ylabel("HG / FV activation"); legend(axes[1, 1])
    impl.time_axes(axes); fig.suptitle("Initial mass, quadrature sensitivity, positivity and HG activation")
    save(fig, run.output, "mass_quadrature_positivity_alpha", dpi,
         "Helium mass is converted from kg to mg. Same-quadrature references distinguish integration error from evolution error.")


def mirrored_axis_traces(run, pvtu):
    """Pair e with K-1-e and local (i,j,k) with (N-i,N-j,N-k).

    Transverse centre-plane traces are mirrored too. Merely comparing +x/-x
    CSV rows would compare different sides at radial AND transverse DG faces.
    """
    n, half = run.n+1, run.k//2
    fields = FIELDS
    result = {key: np.full((3, 2, half, n), np.nan) for key in ["r", *fields]}
    seen = np.zeros((3, 2, half), dtype=int)
    pieces = [p.attrib["Source"] for p in ET.parse(pvtu).findall(".//Piece")]
    for piece in pieces:
        points, values, tm, _ = impl.read_vtu_shard(pvtu.with_name(piece), set(fields))
        if set(values) != set(fields): raise ValueError("Missing native axis fields")
        c = points.reshape(-1, n, n, n, 3)
        ids = np.rint((c[:, 0, 0, 0]+impl.HALF)/(2*impl.HALF)*run.k).astype(int)
        for axis in range(3):
            other = [a for a in range(3) if a != axis]
            for side in [0, 1]:
                transverse = half if side == 0 else half-1
                mask = np.all(ids[:, other] == transverse, axis=1)
                mask &= ids[:, axis] >= half if side == 0 else ids[:, axis] < half
                if not np.any(mask): continue
                order = ids[mask, axis]-half if side == 0 else half-1-ids[mask, axis]
                index = [mask]+[0 if side == 0 else n-1]*3
                index[3-axis] = slice(None) if side == 0 else slice(None, None, -1)
                index = tuple(index)
                result["r"][axis, side, order] = np.abs(c[index][..., axis])
                for field in fields:
                    result[field][axis, side, order] = values[field].reshape(-1, n, n, n)[index]
                seen[axis, side, order] += 1
    if not np.all(seen == 1) or not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Missing/duplicate mirrored native-axis traces")
    if not np.allclose(result["r"][:, 0], result["r"][:, 1], rtol=0, atol=1e-13):
        raise ValueError("Opposite traces have different radii")
    return result


def native_axis_plot(run, ref, t, dpi):
    a = mirrored_axis_traces(run, run.vtk[t])
    r = ref.radial_grid(t); fine = ref.profile(t, r)
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    differences = {}
    for col, axis in enumerate("xyz"):
        for row, field, factor, ylabel in zip(range(3), ["density", "pressure", "temperature"],
                                             [1, 1e-6, 1], [LABELS[0], LABELS[2], LABELS[3]]):
            ax = axes[row, col]
            ax.plot(r*1e3, fine[field]*factor, "k-", label="1D 4096", lw=1.2)
            for side, color, sign, ls in [(0, "#1670a6", "+", "-"), (1, "#ce532c", "−", "--")]:
                for e in range(run.k//2):
                    ax.plot(a["r"][col, side, e]*1e3, a[field][col, side, e]*factor,
                            ls, color=color, marker=".", ms=2.8, lw=.95,
                            label=sign+axis+" mirrored trace" if e == 0 else None)
            ax.set_xlim(0, impl.HALF*1e3)
            if col == 0: ax.set_ylabel(ylabel)
            if row == 0: ax.set_title(f"±{axis} axis")
            if row == 2: ax.set_xlabel("Radius (mm)")
            if row == 0: legend(ax)
            values = a[field][col]
            differences[axis+"_"+field+"_max_relative_pair_difference"] = float(np.max(np.abs(values[0]-values[1])/(.5*np.abs(values[0]+values[1]))))
    fig.suptitle(f"Correctly mirrored native-LGL traces · {t*1e6:g} μs")
    save(fig, run.output, f"symmetry_matched_native_axes_{t*1e6:08.3f}us", dpi,
         "Opposite elements AND all local node indices are mirrored; both radial face traces retained. CSV ownership artefacts are avoided.")
    return differences


def slice_plot(run, ref, t, dpi):
    fields = {"density", "pressure", "temperature", "X_He", "closure_relative", "alpha"}
    actual, planes = impl.centre_planes(run, run.vtk[t], fields)
    if not np.isclose(actual, t, rtol=0, atol=1e-15): raise ValueError("VTK and CSV times differ")
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    ranges = {}
    for row, field, factor, label, cmap in zip(range(3), ["pressure", "density", "temperature"],
            [1e-6, 1, 1], [LABELS[2], LABELS[0], LABELS[3]], ["magma", "viridis", "inferno"]):
        lo = min(v[field].min() for _, _, v in planes)*factor
        hi = max(v[field].max() for _, _, v in planes)*factor
        ranges[field] = [float(lo), float(hi)]
        norm = Normalize(lo, hi if hi > lo else lo+1)
        for col, (definition, grid, values) in enumerate(planes):
            ax = axes[row, col]
            artist = ax.tripcolor(grid, values[field]*factor, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
            if values["X_He"].min() < .5 < values["X_He"].max():
                ax.tricontour(grid, values["X_He"], levels=[.5], colors="#38ffff", linewidths=.8)
            ax.set_aspect("equal"); ax.grid(False)
            ax.set_xlim(-impl.HALF*1e3, impl.HALF*1e3); ax.set_ylim(-impl.HALF*1e3, impl.HALF*1e3)
            _, _, _, x, y = definition
            ax.set_xlabel(f"{x} (mm)"); ax.set_ylabel(f"{y} (mm)")
            if row == 0: ax.set_title(f"{x}{y} centre plane")
        fig.colorbar(artist, ax=list(axes[row]), label=label, pad=.02, shrink=.85)
    fig.suptitle(f"Concentric bubble · {run.label} · centre planes at {t*1e6:g} μs")
    fig.supxlabel("Cyan: XHe=0.5. Same variable/time uses a shared scale; native DG traces retained, no cross-element smoothing.", fontsize=9)
    run.output.mkdir(parents=True, exist_ok=True)
    name = f"slices_{t*1e6:08.3f}us.png"
    fig.savefig(run.output/name, dpi=dpi); plt.close(fig)
    print(f"Saved {name}", flush=True)
    # The xy plane gives a compact view locating closure error and HG
    # activation relative to the same material contour (already read above).
    if t in [min(run.vtk, key=lambda q: abs(q-run.history.loc[run.history.core_pressure_mean.idxmax(), "time"])), max(run.vtk)]:
        definition, grid, values = planes[0]
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        for ax, field, factor, label, cmap in zip(axes, ["temperature", "closure_relative", "alpha"],
                [1, 100, 1], ["Temperature (K)", "Signed closure (%)", "HG alpha"], ["inferno", "RdBu_r", "viridis"]):
            v = values[field]*factor
            norm = TwoSlopeNorm(vmin=-max(np.abs(v).max(), 1e-12), vcenter=0,
                                vmax=max(np.abs(v).max(), 1e-12)) if field == "closure_relative" else Normalize(v.min(), max(v.max(), v.min()+1e-12))
            artist = ax.tripcolor(grid, v, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
            ax.tricontour(grid, values["X_He"], levels=[.5], colors="#38ffff", linewidths=.8)
            ax.set_aspect("equal"); ax.grid(False); ax.set_title(label)
            ax.set_xlim(-40, 40); ax.set_ylim(-40, 40)
            ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
            fig.colorbar(artist, ax=ax, shrink=.75)
        fig.suptitle(f"Central xy slice: temperature / closure / alpha · {t*1e6:g} μs")
        fig.supxlabel("Cyan: XHe=0.5; colours use the full xy-plane range.", fontsize=8)
        fig.savefig(run.output/f"slices_closure_alpha_{t*1e6:08.3f}us.png", dpi=dpi); plt.close(fig)
    return {"time_us": t*1e6, "file": name, "ranges": ranges}


def write_report(run, ref, events, times, validation, slices, axes_stats, dpi):
    h, d = run.history, run.bubble
    def peak(frame, key):
        i = frame[key].idxmax()
        return {"value": float(frame.loc[i, key]), "time_us": float(frame.loc[i, "time"]*1e6)}
    initial_mass = float(d.initial_helium_mass.iloc[0]); volume = float(h.core_quadrature_volume.iloc[0])
    stats = {"events_us": {k: v*1e6 for k, v in events.items()}, "profile_times_us": [t*1e6 for t in times],
        "reference_interpolation_max_abs_difference": validation,
        "three_d_core_pressure_peak": peak(h, "core_pressure_mean"),
        "fine_reference_core_pressure_peak": peak(ref.h, "core_pressure_mean"),
        "coarse_reference_core_pressure_peak": peak(ref.h, "core_pressure_mean_coarse"),
        "three_d_temperature_peak": peak(d, "temperature_max"),
        "reference_temperature_peak": peak(ref.b, "temperature_max"),
        "three_d_core_energy_peak": peak(h, "core_total_energy"),
        "reference_core_energy_peak": peak(ref.h, "core_total_energy"),
        "core_nodes": int(h.core_nodes.iloc[0]),
        "core_volume_error_percent": 100*(volume/(4*np.pi*float(h.core_radius.iloc[0])**3/3)-1),
        "minimum_cells_across_bubble": float(2*d.interface_radius.min()/h.mesh_size.iloc[0]),
        "cumulative_redistributed_mass_over_initial_helium": float(d.species_mass_redistributed.max()/initial_mass),
        "final_relative_helium_mass_change": float((d.helium_mass.iloc[-1]-initial_mass)/initial_mass),
        "final_interface_radius_mm": float(d.interface_radius.iloc[-1]*1e3),
        "final_reference_interface_radius_mm": float(ref.b.interface_radius.iloc[-1]*1e3),
        "final_interface_width_mm": float(d.interface_width.iloc[-1]*1e3),
        "final_reference_interface_width_mm": float(ref.b.interface_width.iloc[-1]*1e3),
        "maximum_abs_instantaneous_air_balance_kg_per_s": float(d.air_rate_balance.abs().max()),
        "maximum_abs_instantaneous_helium_balance_kg_per_s": float(d.helium_rate_balance.abs().max()),
        "maximum_abs_instantaneous_energy_balance_watt": float(h.energy_rate_balance.abs().max()),
        "maximum_closure_relative_linf": float(h.closure_relative_linf.max()),
        "positivity_failed_max": int(h.positivity_failed.max()), "retries_max": int(h.rejected_attempts.max()),
        "hllc_fallbacks_max": int(h.hllc_fallbacks.max()), "matched_native_axis_differences": axes_stats,
        "slices": slices, "dpi": dpi}
    output = run.output
    output.mkdir(parents=True, exist_ok=True)
    (output/"plot_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines = ["# 同心球形内爆–球泡绘图说明", "", "本次仅输出 PNG，不生成矢量图。", "",
        "## 对照方法", "",
        "- 时间均为绝对 time × 10⁶ μs；三维从 10 μs 开始，含泡一维参考从 0 开始。半径统一 mm。",
        "- 一维为独立球壳 FV 数值参考，不是解析解；先查看 reference_v3/plots 的 2048/4096 界面、中心压力/能量及剖面对照。",
        "- v3 的时空插值严格复现求解器：插值径向动量、总能量、两种偏密度和独立 theta，再恢复 rho/u/p/Y/T。已逐项核对射线文件内置参考值。",
        "- 粗一维状态已由程序按原始量插值到细网格半径，无法从这些 CSV 恢复原生粗网格全部迹；粗剖面局部温度和界面峰值受这一重采样影响，粗细积分历史更适合定量比较。",
        "- 三维径向 CSV 是逐单元保守量三线性采样，单元面处选择正侧迹；作图保留全部数据，按所属单元分段，不作样条，不删除重复坐标。",
        "- 正负轴比较额外读取 VTK：同时镜像单元索引和三个局部 LGL 节点索引，正确配对径向及横向单元面迹，保留两侧独立 DG 迹；不把 CSV 正侧采样约定导致的差异当作破坏对称。",
        "- 26 射线离散度在相同半径计算，但仍包含插值和面迹选择差异，不单独作为纯角向误差；有限壳厚标准差未用作角向误差。",
        "- 界面为最外侧递减 XHe=0.5 交点，厚度为 XHe=0.9 到 0.1 间距。不是 YHe=0.5；体积代理 integral(XHe) 也不是独立 VOF。",
        "- 入射/透射/向外压缩候选为 0 时断线；非零候选也不保证各时刻跟踪同一条波，不将稀疏波或旧 shock_radius 直接称作主反射激波。",
        "- 中心球固定半径 12.7 mm，优先比较 history 中同三维 LGL 求积点上的 reference_core_*；一维球壳积分作为独立曲线。",
        "- 三维空气/氦/能量收支为瞬时变化率余额（kg/s、W）；一维为累计通量余额（kg、J），已分图并分别标注。",
        "- 修复累计重分配质量不是净质量损失，统计可包含之后被拒绝的阶段。本次重试计数为 0。",
        "- 同一时刻同变量的 xy/xz/yz 切面共享色标，等比例坐标；青色为 XHe=0.5。只在单元内部线性着色，未跨面平滑。", "",
        "## 时刻与事件", "",
        "实际三维剖面/切面时刻："+", ".join(f"{t*1e6:g}" for t in times)+" μs。",
        f"细参考的首次透射候选为 {events['first_transmitted_candidate']*1e6:g} μs，首次向外候选为 {events['first_outward_candidate']*1e6:g} μs；这些是检测时刻，不是精确撞击或聚焦时间。",
        "81.25 μs 既是已有快照中首次作用之后、也是首次向外候选之前的时刻。75～87 μs 内没有更密的三维快照；没有为补齐阶段虚构或时间插值三维场。",
        "参考事件放大图另取首次向外候选前一帧、参考温度峰值和中心平均压力峰值时刻。", "",
        "## 主要读数", "",
        "|指标|三维 32³, N=3|一维 4096|", "|---|---:|---:|",
        f"|中心平均压力采样峰值 / MPa|{stats['three_d_core_pressure_peak']['value']/1e6:.5f}|{stats['fine_reference_core_pressure_peak']['value']/1e6:.5f}|",
        f"|对应时刻 / μs|{stats['three_d_core_pressure_peak']['time_us']:.5f}|{stats['fine_reference_core_pressure_peak']['time_us']:.5f}|",
        f"|最高温度采样峰值 / K|{stats['three_d_temperature_peak']['value']:.3f}|{stats['reference_temperature_peak']['value']:.3f}|",
        f"|最终 XHe=0.5 界面半径 / mm|{stats['final_interface_radius_mm']:.5f}|{stats['final_reference_interface_radius_mm']:.5f}|",
        f"|最终界面厚度 / mm|{stats['final_interface_width_mm']:.5f}|{stats['final_reference_interface_width_mm']:.5f}|", "",
        f"三维泡径最少只跨 {stats['minimum_cells_across_bubble']:.3f} 个 DG 单元。累计重分配质量/初始氦质量 = {stats['cumulative_redistributed_mass_over_initial_helium']:.8g}（{100*stats['cumulative_redistributed_mass_over_initial_helium']:.5f}%）。",
        f"最终氦质量相对初始变化 = {stats['final_relative_helium_mass_change']:.5g}。中心统计球有 {stats['core_nodes']} 个独立 LGL 节点，体积误差 {stats['core_volume_error_percent']:.4f}%。", "",
        "目前只有一套三维网格，无法证明中心高温差异、界面展宽或方向差异主要来自分辨率，也不能据压力接近宣称网格无关。需结合后续加密/AMR、输运和修复敏感性对照；本次保留可量化诊断，不作整体 N+1 光滑收敛阶验收。", "",
        "## 复现", "", "```sh", "python scripts/3d/navier_stokes/plot_3d_concentric_shock_bubble_mpi.py \\",
        "  --input-dir /Users/goose/Desktop/dgsem_runs/concentric_shock_bubble_mpi", "```", "",
        "--output-dir 可指定暂存输出根目录；--skip-vtk 只画 CSV；--dpi 默认为 180。"]
    (output/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/Users/goose/Desktop/dgsem_runs/concentric_shock_bubble_mpi"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--skip-vtk", action="store_true")
    args = parser.parse_args(); root = args.input_dir.resolve()
    output = (args.output_dir or root).resolve()
    impl.configure_plot_style()
    run = BubbleRun.load(root/"batch_001", output/"batch_001"/"plots")
    events, times = event_times(root/"reference_v3", run)
    special = [events["first_outward_candidate"]-.5e-6,
               events["reference_temperature_peak"], events["reference_core_pressure_peak"]]
    ref = ReferenceV3(root/"reference_v3", sorted(set([*run.rays, *special])))
    print("Selected absolute times (μs):", [t*1e6 for t in times], flush=True)
    reference_checks(ref, times, events, output/"reference_v3"/"plots", args.dpi)
    wave_interface_history(run, ref, events, args.dpi)
    impl.core_plots([run], ref, run.output, args.dpi)
    validation = radial_profiles(run, ref, times, args.dpi)
    temperature_diagnostics(run, ref, events, times, args.dpi)
    symmetry_and_repairs(run, ref, times, events, args.dpi)
    slices, axes_stats = [], {}
    if not args.skip_vtk:
        missing = [t for t in times if t not in run.vtk]
        if missing: print("Missing actual VTK times:", missing, flush=True)
        for t in times:
            if t not in run.vtk: continue
            print(f"Reading native centre planes at {t*1e6:g} μs", flush=True)
            slices.append(slice_plot(run, ref, t, args.dpi))
        for t in [times[2], min(times, key=lambda q: abs(q-events["three_d_core_pressure_peak"])), times[-1]]:
            if t in run.vtk:
                axes_stats[f"{t*1e6:g}us"] = native_axis_plot(run, ref, t, args.dpi)
    write_report(run, ref, events, times, validation, slices, axes_stats, args.dpi)
    print("Completed", output, flush=True)


if __name__ == "__main__":
    main()
