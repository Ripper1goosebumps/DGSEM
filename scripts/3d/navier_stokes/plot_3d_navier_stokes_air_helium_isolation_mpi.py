#!/usr/bin/env python3
"""PNG diagnostics for contact and shock-mixture isolation runs.

Reuses the shock/interface script's cellwise LGL plotting and PNG writer.
Reads real initial/intermediate/final profiles; never interpolates in time,
merges DG face traces, or applies a spline. The two isolation problems have
no collision marker; shock-mixture has no material-layer diagnostics.

Example:
  python scripts/3d/navier_stokes/plot_3d_navier_stokes_air_helium_isolation_mpi.py \
    --input-dir /path/to/dgsem_runs/air_helium_isolation_mpi \
    --output-root /path/to/output

Output: <output-root>/<case-folder>/<batch>/plots/. Inviscid case folders
are inviscid_contact and inviscid_shock_mixture. Use --transport-filter
inviscid --compare-ns to plot new inviscid runs with matching NS comparisons.
Only supplied runs are plotted. Missing inviscid / grid comparisons are
listed in the report, without treating initial states as evolved baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_3d_navier_stokes_air_helium_shock_interface_mpi import (
    BALANCES, BLUE, GRAY, GREEN, ORANGE, configure_plot_style, save, trace,
)


KEY_TIMES_US = (0.0, 0.2, 1.0, 4.0, 8.0)
TIME_COLORS = (GRAY, "#854db0", BLUE, GREEN, ORANGE)
CLOSURE_FIELDS = ("closure_relative_linf", "closure_relative_rms", "closure_relative_mean_abs")
CLOSURE_LABELS = (r"$L^\infty$", "Volume-weighted RMS", "Volume-weighted mean absolute")


@dataclass
class Run:
    history_path: Path
    history: pd.DataFrame
    profiles: dict[float, pd.DataFrame]
    profile_paths: dict[float, Path]
    shock_speed: float
    postshock_speed: float

    @property
    def meta(self):
        return self.history.iloc[-1]

    @property
    def problem(self):
        return str(self.meta["problem"])

    @property
    def batch(self):
        return next((p.name for p in self.history_path.parents if re.fullmatch(r"batch_?\d+", p.name)), self.history_path.parent.name)

    @property
    def folder(self):
        prefix = "inviscid_" if self.meta["transport"] == "inviscid" else ""
        return prefix + self.problem.replace("-", "_")

    @property
    def label(self):
        transport = "NS" if self.meta["transport"] != "inviscid" else "Inviscid"
        return f"{transport}, Kx={int(self.meta['num_elements_x'])}, N={int(self.meta['degree'])}"

    @property
    def length_mm(self):
        return float(self.meta["length"]) * 1e3

    @property
    def initial(self):
        return self.profiles[min(self.profiles)]

    @property
    def final(self):
        return self.profiles[max(self.profiles)]

    @property
    def time_us(self):
        return self.history["time"].to_numpy() * 1e6

    def shock_reference_mm(self, time_us):
        return float(self.meta["shock_position"]) * self.length_mm + self.shock_speed * np.asarray(time_us) * 1e-3

    def advect_reference_mm(self, time_us):
        return float(self.meta["shock_position"]) * self.length_mm + self.postshock_speed * np.asarray(time_us) * 1e-3


def read_run(path, shock_speed, postshock_speed):
    h = pd.read_csv(path, float_precision="round_trip")
    if len(h) < 2 or h.iloc[0]["sample"] != "Initial" or h.iloc[-1]["sample"] != "Final":
        raise ValueError(f"Incomplete history: {path}")
    if set(h["problem"]) not in ({"contact"}, {"shock-mixture"}) or set(h["direction"]) != {"x"}:
        raise ValueError(f"Expected x-normal contact or shock-mixture: {path}")
    for field in ("time", "temperature_peak_position", "temperature_initial_max", "temperature_excess_above_initial_max", *CLOSURE_FIELDS):
        if not np.isfinite(h[field]).all():
            raise ValueError(f"Nonfinite {field}: {path}")
    if np.any(np.diff(h["time"]) <= 0):
        raise ValueError(f"Nonincreasing history times: {path}")
    profiles, paths = {}, {}
    nx, m = int(h.iloc[-1]["num_elements_x"]), int(h.iloc[-1]["degree"]) + 1
    for profile_path in sorted(path.parent.glob("shock_interface_*_profile.csv")):
        with profile_path.open(encoding="utf-8") as stream:
            match = re.search(r"time=([^;]+)", stream.readline())
        if match is None:
            raise ValueError(f"No timestamp: {profile_path}")
        time_s = float(match[1])
        key = round(time_s * 1e6, 10)
        if key in profiles:
            raise ValueError(f"Two profiles at {key} us")
        matching = h[np.isclose(h["time"], time_s, rtol=0, atol=1e-15)]
        if len(matching) != 1:
            raise ValueError(f"Profile has no unique history entry: {profile_path}")
        index_match = re.search(r"sample_(\d+)_profile", profile_path.name)
        row = matching.iloc[0]
        if index_match and (row["sample"] != "Profile" or int(row["profile_index"]) != int(index_match[1])):
            raise ValueError(f"Incorrect profile_index: {profile_path}")
        if "initial_profile" in profile_path.name and row["sample"] != "Initial":
            raise ValueError(f"Initial profile timestamp mismatch: {profile_path}")
        if "final_profile" in profile_path.name and row["sample"] != "Final":
            raise ValueError(f"Final profile timestamp mismatch: {profile_path}")
        frame = pd.read_csv(profile_path, comment="#", float_precision="round_trip").sort_values(["normal_cell", "lgl_node"]).reset_index(drop=True)
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite profile: {profile_path}")
        if len(frame) != nx * m or frame.duplicated(["normal_cell", "lgl_node"]).any() or set(frame["normal_cell"]) != set(range(nx)):
            raise ValueError(f"Wrong cell/node inventory: {profile_path}")
        for _, cell in frame.groupby("normal_cell", sort=False):
            if cell["lgl_node"].tolist() != list(range(m)) or np.any(np.diff(cell["s"]) <= 0):
                raise ValueError(f"Invalid LGL ordering: {profile_path}")
        profiles[key], paths[key] = frame, profile_path
    if min(profiles) != 0 or not np.isclose(max(profiles), h.iloc[-1]["time"] * 1e6, rtol=0, atol=1e-9):
        raise ValueError(f"Missing initial / final profiles: {path}")
    initial = profiles[0]
    for frame in profiles.values():
        if not np.allclose(frame["s"], initial["s"], rtol=0, atol=1e-14):
            raise ValueError("Profile grids differ")
        frame["delta_p_theta"] = frame["pressure_theta"] - h.iloc[-1]["initial_pressure"]
        frame["delta_p_EOS"] = frame["pressure_EOS"] - h.iloc[-1]["initial_pressure"]
        frame["delta_T"] = frame["temperature"] - h.iloc[-1]["initial_temperature"]
        frame["delta_Y_initial"] = frame["Y_He"] - initial["Y_He"]
        frame["delta_theta_initial"] = frame["theta"] - initial["theta"]
        frame["delta_Y_constant"] = frame["Y_He"] - h.iloc[-1]["Y_He_left"]
        frame["signed_closure_percent"] = 100 * (frame["pressure_EOS"] - frame["pressure_theta"]) / frame["pressure_theta"]
    return Run(path, h, dict(sorted(profiles.items())), paths, shock_speed, postshock_speed)


def key_profiles(run):
    return [(t, run.profiles[t], color) for t, color in zip(KEY_TIMES_US, TIME_COLORS) if t in run.profiles]


def evolution(axis, run, field, scale=1.0):
    for t, frame, color in key_profiles(run):
        trace(axis, frame, field, scale=scale, color=color, initial=t == 0,
              nodes=t != 0, label=f"{t:g} $\\mu$s")


def space_axis(axis, run, zoom=None, marker=True):
    axis.set_xlim(*(zoom or (0, run.length_mm)))
    axis.set_xlabel(r"$x$ [mm]")
    if marker:
        location = float(run.meta["interface_position"] if run.problem == "contact" else run.meta["shock_position"]) * run.length_mm
        axis.axvline(location, color=GRAY, ls=":", lw=0.8, zorder=1)


def time_axis(axis, run):
    axis.set_xlim(0, run.time_us[-1])
    axis.set_xlabel(r"Time [$\mu$s]")


def heading(fig, run, text, note="Cellwise LGL curves; both DG face traces retained; no temporal interpolation"):
    fig.suptitle(f"{text} — {run.label}\n{note}", fontsize=12)


def zero_flux_note(axis, run):
    if run.meta["transport"] == "inviscid":
        axis.text(0.5, 0.8, "All saved flux values = 0 (inviscid)", transform=axis.transAxes,
                  ha="center", fontsize=9, color=GRAY)


def contact_views(run, rows, height):
    center = float(run.meta["interface_position"]) * run.length_mm
    fig, axes = plt.subplots(rows, 2, figsize=(13.1, height), squeeze=False, sharex="col", sharey="row", layout="constrained")
    for row in axes:
        space_axis(row[0], run)
        space_axis(row[1], run, (center - 0.7, center + 0.7))
    return fig, axes


def plot_contact_material(run, output, dpi):
    fig, axes = contact_views(run, 4, 12.0)
    for row, field, label in zip(axes, ("Y_He", "delta_Y_initial", "theta", "delta_theta_initial"),
                                  (r"$Y_{\mathrm{He}}$", r"$Y_{\mathrm{He}}-Y_{\mathrm{He}}(x,0)$", r"$\theta$", r"$\theta-\theta(x,0)$")):
        for ax in row:
            evolution(ax, run, field)
            ax.set_ylabel(label)
    axes[0, 0].set_title("Full domain")
    axes[0, 1].set_title("Initial material-layer neighborhood")
    axes[0, 0].legend(ncol=2, fontsize=8)
    heading(fig, run, "Stationary material layer: species and independent theta evolution")
    save(fig, output, "01_material_layer_evolution", dpi)


def plot_contact_closure(run, output, dpi):
    fig, axes = contact_views(run, 2, 8)
    for col in range(2):
        ax = axes[0, col]
        trace(ax, run.final, "delta_p_theta", label=r"$p_\theta-p_0$")
        trace(ax, run.final, "delta_p_EOS", color=ORANGE, label=r"$p_{\mathrm{EOS}}-p_0$", linestyle="--", nodes=False)
        ax.set_ylabel("Final pressure departure [Pa]")
        ax.axhline(0, color=GRAY, lw=0.6)
        evolution(axes[1, col], run, "signed_closure_percent")
        axes[1, col].set_ylabel(r"$100(p_{\mathrm{EOS}}-p_\theta)/p_\theta$ [%]")
        axes[1, col].axhline(0, color=GRAY, lw=0.6)
    axes[0, 0].set_title("Full domain")
    axes[0, 1].set_title("Material-layer zoom")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(ncol=2, fontsize=8)
    heading(fig, run, "Pressure departure and signed closure without an incident shock",
            f"Top: final {max(run.profiles):g} us; bottom: real saved profiles; pressure ratios use transverse mean pressures")
    save(fig, output, "02_pressure_closure_evolution", dpi)


def plot_contact_response(run, output, dpi):
    fig, axes = contact_views(run, 3, 10.0)
    for row, field, label in zip(axes, ("delta_p_theta", "delta_T", "normal_velocity"),
                                  (r"$p_\theta-p_0$ [Pa]", r"$T-T_0$ [K]", r"$u_x$ [m/s]")):
        for ax in row:
            evolution(ax, run, field)
            ax.axhline(0, color=GRAY, lw=0.6)
            ax.set_ylabel(label)
    axes[0, 0].set_title("Full domain: disturbance propagation")
    axes[0, 1].set_title("Material-layer response")
    axes[0, 0].legend(ncol=2, fontsize=8)
    heading(fig, run, "Small pressure, temperature and velocity responses",
            f"Departures from p0={run.meta['initial_pressure']:g} Pa and T0={run.meta['initial_temperature']:g} K; matched y limits in each row")
    save(fig, output, "03_small_disturbance_profiles", dpi)


def plot_contact_transport(run, output, dpi):
    fig, axes = contact_views(run, 4, 11.4)
    for col in range(2):
        trace(axes[0, col], run.final, "signed_closure_percent")
        trace(axes[1, col], run.final, "J_He_rhs_normal")
        trace(axes[2, col], run.final, "fourier_rhs_normal", scale=1e-3, label="Fourier")
        trace(axes[2, col], run.final, "diffusion_enthalpy_rhs_normal", scale=1e-3, color=ORANGE, label="Diffusion enthalpy")
        trace(axes[3, col], run.final, "Y_He", color=GREEN)
        for ax in axes[:3, col]:
            ax.axhline(0, color=GRAY, lw=0.6)
        for ax in axes[1:3, col]:
            zero_flux_note(ax, run)
    for row, label in zip(axes, ("Signed closure [%]", r"$J^{\mathrm{RHS}}_{\mathrm{He},x}$ [kg/(m$^2$ s)]", r"Energy flux [kW/m$^2$]", r"$Y_{\mathrm{He}}$")):
        row[0].set_ylabel(label)
        row[1].set_ylabel(label)
    axes[0, 0].set_title("Full domain")
    axes[0, 1].set_title("Material-layer zoom")
    axes[2, 0].legend(fontsize=8)
    heading(fig, run, f"Final closure / transport correspondence at {max(run.profiles):g} us",
            r"RHS flux convention: $+\nabla\cdot F_v$; species / heat signs oppose physical Fick / heat flux signs")
    save(fig, output, "04_transport_closure_correspondence", dpi)


def plot_contact_closure_history(run, output, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 5.3), layout="constrained")
    for field, label, color in zip(CLOSURE_FIELDS, CLOSURE_LABELS, (BLUE, ORANGE, GREEN)):
        values = 100 * run.history[field].to_numpy()
        axes[0].plot(run.time_us, values, ".-", color=color, label=label, ms=3)
        axes[1].semilogy(run.time_us, np.where(values > 0, values, np.nan), ".-", color=color, label=label, ms=3)
    for ax in axes:
        time_axis(ax, run)
        ax.set_ylabel("Relative closure magnitude [%]")
        ax.legend(fontsize=8)
    axes[0].set_title("Linear scale: local peak versus volume norms")
    axes[1].set_title("Log scale: departure from initial round-off level")
    heading(fig, run, "Material-layer closure: peak, RMS and mean absolute history",
            "Norms are global MPI diagnostics; RMS and mean absolute use physical-volume LGL quadrature")
    save(fig, output, "05_closure_norm_histories", dpi)


def plot_transport_histories(run, output, dpi, stem="06_transport_time_histories"):
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 8.7), sharex=True, layout="constrained")
    for ax, field, label, scale in zip(axes,
        ("J_He_rhs_normal_linf", "fourier_rhs_normal_linf", "diffusion_enthalpy_rhs_normal_linf"),
        (r"$\|J^{\mathrm{RHS}}_{\mathrm{He},x}\|_\infty$ [kg/(m$^2$ s)]", "Fourier max [kW/m$^2$]", "Diffusion enthalpy max [kW/m$^2$]"),
        (1, 1e-3, 1e-3)):
        ax.plot(run.time_us, run.history[field] * scale, ".-", color=BLUE, ms=3)
        ax.set_ylabel(label)
        time_axis(ax, run)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
        zero_flux_note(ax, run)
    heading(fig, run, "Transport flux magnitude histories",
            r"Global nodal $L^\infty$ magnitudes of RHS fluxes ($+\nabla\cdot F_v$); signs are not retained in maxima")
    save(fig, output, stem, dpi)


def plot_shock_basic(run, output, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.1, 8.3), layout="constrained")
    for ax, field, label, scale in zip(axes.flat,
        ("density", "normal_velocity", "pressure_theta", "temperature"),
        (r"$\rho$ [kg/m$^3$]", r"$u_x$ [m/s]", r"$p_\theta$ [kPa]", r"$T$ [K]"), (1, 1, 1e-3, 1)):
        trace(ax, run.initial, field, scale=scale, color=GRAY, initial=True, label="Initial, 0 $\\mu$s")
        trace(ax, run.final, field, scale=scale, label=f"Final, {max(run.profiles):g} $\\mu$s")
        space_axis(ax, run)
        ax.set_ylabel(label)
        ax.set_title(label)
    axes[0, 0].legend(fontsize=8)
    heading(fig, run, "Same-composition single shock: initial and final flow profiles",
            "Dotted line: initial shock location; no material interface and no collision time")
    save(fig, output, "01_basic_flow_profiles", dpi)


def plot_shock_temperature(run, output, dpi):
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.3), layout="constrained")
    for ax in axes:
        evolution(ax, run, "temperature")
        ax.axhline(run.meta["temperature_initial_max"], color=GRAY, ls=":", lw=0.9)
        ax.set_ylabel(r"$T$ [K]")
        space_axis(ax, run)
    peaks = [(t, frame.loc[frame["temperature"].idxmax()], color) for t, frame, color in key_profiles(run) if t > 0]
    peak_x = [row["s"] * 1e3 for _, row, _ in peaks]
    axes[1].set_xlim(max(0, min(peak_x) - 0.4), min(run.length_mm, max(peak_x) + 0.4))
    axes[1].set_ylim(float(run.meta["temperature_initial_max"]) - 1.5,
                     max(float(row["temperature"]) for _, row, _ in peaks) + 1.5)
    for _, row, color in peaks:
        axes[1].plot(row["s"] * 1e3, row["temperature"], "o", color=color, ms=5)
    axes[0].set_title("Full domain")
    axes[1].set_title("Vertical zoom around the initial post-shock temperature")
    axes[0].legend(ncol=3, fontsize=8)
    heading(fig, run, "Temperature spike: early formation and downstream motion",
            "Real profiles at 0, 0.2, 1, 4 and 8 us; dots in lower panel mark their actual sampled temperature maxima")
    save(fig, output, "02_early_temperature_evolution", dpi)


def plot_shock_local(run, output, dpi):
    final = run.final
    peak = final.loc[final["temperature"].idxmax()]
    center = float(peak["s"] * 1e3)
    fig, axes = plt.subplots(4, 1, figsize=(12.1, 10.8), sharex=True, layout="constrained")
    for ax, field, label, scale in zip(axes, ("temperature", "density", "pressure_theta", "normal_velocity"),
        (r"$T$ [K]", r"$\rho$ [kg/m$^3$]", r"$p_\theta$ [kPa]", r"$u_x$ [m/s]"), (1, 1, 1e-3, 1)):
        trace(ax, final, field, scale=scale, label="Final LGL profile")
        baseline = float(run.initial.iloc[0][field]) * scale
        ax.axhline(baseline, color=GRAY, ls="--", lw=1,
                   label="Initial post-shock plateau level")
        ax.axvline(center, color=ORANGE, lw=1, label="Final sampled temperature peak")
        ax.axvline(float(run.advect_reference_mm(max(run.profiles))), color=GREEN, lw=0.9, ls=":", label="Advection positioning reference")
        ax.set_ylabel(label)
        space_axis(ax, run, (center - 0.55, center + 0.55), marker=False)
        # Matplotlib otherwise autoscales to the entire plotted domain,
        # including the distant cold upstream state outside this x window.
        selected = final.loc[(final["s"] * 1e3).between(center - 0.55, center + 0.55), field].to_numpy() * scale
        low, high = min(float(selected.min()), baseline), max(float(selected.max()), baseline)
        pad = max(0.12 * (high - low), abs(baseline) * 1e-10, 1e-12)
        ax.set_ylim(low - pad, high + pad)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0].legend(fontsize=8, ncol=2)
    heading(fig, run, f"Temperature spike neighborhood at {max(run.profiles):g} us",
            "All four panels share the same spatial interval; horizontal levels are initial post-shock states, not a final-time exact solution")
    save(fig, output, "03_temperature_spike_local_fields", dpi)


def level_crossings(frame, field, level):
    """Within-cell linear crossings; a DG face jump uses its face coordinate."""
    results, groups = [], list(frame.groupby("normal_cell", sort=False))
    for _, cell in groups:
        x, y = cell["s"].to_numpy() * 1e3, cell[field].to_numpy()
        for k in range(len(x) - 1):
            if y[k] != y[k + 1] and (y[k] - level) * (y[k + 1] - level) <= 0:
                results.append(float(x[k] + (level - y[k]) / (y[k + 1] - y[k]) * (x[k + 1] - x[k])))
    for (_, left), (_, right) in zip(groups[:-1], groups[1:]):
        if (left[field].iloc[-1] - level) * (right[field].iloc[0] - level) < 0:
            if not np.isclose(left["s"].iloc[-1], right["s"].iloc[0], rtol=0, atol=1e-14):
                raise ValueError("Adjacent DG cells do not share a face")
            results.append(float(left["s"].iloc[-1] * 1e3))
    return results


def profile_metrics(run):
    rows = []
    for t, frame in run.profiles.items():
        peak = frame.loc[frame["temperature"].idxmax()]
        cp = frame.loc[frame["signed_closure_percent"].abs().idxmax()]
        h = run.history[np.isclose(run.time_us, t, rtol=0, atol=1e-9)].iloc[0]
        record = {
            "time_us": t, "profile_path": str(run.profile_paths[t]), "profile_rows": len(frame),
            "temperature_max_profile": float(peak["temperature"]),
            "temperature_peak_x_profile_mm": float(peak["s"] * 1e3),
            "temperature_excess_profile_K": float(max(0, peak["temperature"] - run.meta["temperature_initial_max"])),
            "temperature_max_global": float(h["temperature_max"]),
            "temperature_peak_x_global_mm": float(h["temperature_peak_position"] * 1e3),
            "temperature_excess_global_K": float(h["temperature_excess_above_initial_max"]),
            "signed_closure_min_percent": float(frame["signed_closure_percent"].min()),
            "signed_closure_max_percent": float(frame["signed_closure_percent"].max()),
            "closure_abs_peak_x_profile_mm": float(cp["s"] * 1e3),
            "closure_linf_global_percent": float(100 * h["closure_relative_linf"]),
            "closure_rms_global_percent": float(100 * h["closure_relative_rms"]),
            "closure_mean_abs_global_percent": float(100 * h["closure_relative_mean_abs"]),
            "p_theta_departure_min_Pa": float(frame["delta_p_theta"].min()),
            "p_theta_departure_max_Pa": float(frame["delta_p_theta"].max()),
            "delta_T_min_K": float(frame["delta_T"].min()), "delta_T_max_K": float(frame["delta_T"].max()),
            "velocity_min_m_s": float(frame["normal_velocity"].min()), "velocity_max_m_s": float(frame["normal_velocity"].max()),
        }
        for field in ("J_He_rhs_normal", "fourier_rhs_normal", "diffusion_enthalpy_rhs_normal"):
            flux_peak = frame.loc[frame[field].abs().idxmax()]
            record[field + "_abs_peak_x_mm"] = float(flux_peak["s"] * 1e3)
            record[field + "_signed_value_at_abs_peak"] = float(flux_peak[field])
        if run.problem == "contact":
            record["max_abs_delta_Y_from_initial"] = float(frame["delta_Y_initial"].abs().max())
            record["max_abs_delta_theta_from_initial"] = float(frame["delta_theta_initial"].abs().max())
        else:
            record["max_abs_Y_minus_initial_constant"] = float(frame["delta_Y_constant"].abs().max())
            record["shock_reference_x_mm"] = float(run.shock_reference_mm(t))
            record["advection_reference_x_mm"] = float(run.advect_reference_mm(t))
            level = (run.initial.iloc[0]["pressure_theta"] + run.initial.iloc[-1]["pressure_theta"]) / 2
            crossings = level_crossings(frame, "pressure_theta", level)
            record["pressure_midpoint_front_x_mm"] = min(crossings, key=lambda x: abs(x - record["shock_reference_x_mm"])) if crossings else None
        rows.append(record)
    return rows


def plot_shock_peak_history(run, metrics, output, dpi):
    h, t = run.history, run.time_us
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 10.3), sharex=True, layout="constrained")
    axes[0].plot(t, h["temperature_excess_above_initial_max"], ".-", color=BLUE, ms=3, label="Global nodal maximum - initial Tmax")
    axes[0].scatter([r["time_us"] for r in metrics], [r["temperature_excess_profile_K"] for r in metrics],
                    s=30, color=ORANGE, marker="x", label="Saved transverse-mean profile maxima", zorder=5)
    axes[0].set_ylabel("Temperature excess [K]")
    axes[0].legend(fontsize=8)
    valid = (h["temperature_excess_above_initial_max"].to_numpy() > 1e-8) & (t > 0)
    positions = h["temperature_peak_position"].to_numpy() * 1e3
    axes[1].plot(t[valid], positions[valid], ".-", color=BLUE, ms=3, label="Global nodal temperature peak")
    axes[1].plot(t, run.shock_reference_mm(t), "--", color=ORANGE, label=f"Shock reference: {run.shock_speed:g} m/s")
    axes[1].plot(t, run.advect_reference_mm(t), ":", color=GREEN, lw=1.8, label=f"Advection reference: {run.postshock_speed:g} m/s")
    fronts = [r for r in metrics if r["pressure_midpoint_front_x_mm"] is not None]
    axes[1].scatter([r["time_us"] for r in fronts], [r["pressure_midpoint_front_x_mm"] for r in fronts],
                    color="#333333", marker="d", s=18, label="Pressure-midpoint front in saved profiles", zorder=5)
    axes[1].set_ylabel(r"Position $x$ [mm]")
    axes[1].legend(fontsize=8, ncol=2)
    delta = positions[valid] - run.advect_reference_mm(t[valid])
    axes[2].plot(t[valid], delta, ".-", color=BLUE, ms=3)
    cell_width = float(run.meta["mesh_size_normal"]) * 1e3
    axes[2].axhspan(-cell_width, cell_width, color=GREEN, alpha=0.10, label=f"+/- one normal element ({cell_width:g} mm)")
    axes[2].axhline(0, color=GRAY, lw=0.8)
    axes[2].set_ylabel(r"$x_{T,max}-x_{advect}$ [mm]")
    axes[2].legend(fontsize=8)
    for ax in axes:
        time_axis(ax, run)
    heading(fig, run, "Temperature excess and peak trajectory",
            "Positioning references are not exact viscous trajectories; initial Tmax is a plateau, so its position is omitted at t=0")
    save(fig, output, "04_temperature_peak_history_and_trajectory", dpi)


def plot_shock_consistency(run, output, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.3), layout="constrained")
    trace(axes[0, 0], run.final, "delta_Y_constant")
    trace(axes[0, 1], run.final, "signed_closure_percent")
    axes[0, 0].set_ylabel(r"$Y_{\mathrm{He}}-Y_0$")
    axes[0, 1].set_ylabel("Signed closure [%]")
    for ax in axes[0]:
        space_axis(ax, run)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
    axes[0, 0].set_title(f"Final composition departure from {run.meta['Y_He_left']:g}")
    axes[0, 1].set_title("Final closure from transverse mean pressures")
    axes[1, 0].plot(run.time_us, run.history["Y_He_initial_range_violation_linf"], ".-", color=BLUE, ms=3)
    axes[1, 0].set_ylabel(r"Global max $|Y_{\mathrm{He}}-Y_0|$")
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
    for field, label, color in zip(CLOSURE_FIELDS, CLOSURE_LABELS, (BLUE, ORANGE, GREEN)):
        values = run.history[field].to_numpy() * 100
        axes[1, 1].semilogy(run.time_us, np.where(values > 0, values, np.nan), ".-", color=color, label=label, ms=3)
    axes[1, 1].set_ylabel("Global relative closure norms [%]")
    axes[1, 1].legend(fontsize=8)
    for ax in axes[1]:
        time_axis(ax, run)
    heading(fig, run, "Constant-composition and pressure-closure consistency checks",
            "Read scientific-notation scales explicitly; transverse averaging and subtraction affect round-off-level signed ratios")
    save(fig, output, "05_constant_composition_pressure_consistency", dpi)


def plot_shock_transport(run, output, dpi):
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 9.8), layout="constrained")
    for row, field, history_field, label, scale in zip(axes,
        ("J_He_rhs_normal", "fourier_rhs_normal", "diffusion_enthalpy_rhs_normal"),
        ("J_He_rhs_normal_linf", "fourier_rhs_normal_linf", "diffusion_enthalpy_rhs_normal_linf"),
        (r"$J^{\mathrm{RHS}}_{\mathrm{He},x}$ [kg/(m$^2$ s)]", r"Fourier flux [kW/m$^2$]", r"Diffusion enthalpy [kW/m$^2$]"), (1, 1e-3, 1e-3)):
        trace(row[0], run.initial, field, scale=scale, color=GRAY, initial=True, label="Initial")
        trace(row[0], run.final, field, scale=scale, label="Final")
        space_axis(row[0], run)
        row[1].plot(run.time_us, run.history[history_field] * scale, ".-", color=BLUE, ms=3)
        time_axis(row[1], run)
        row[0].set_ylabel(label)
        row[1].set_ylabel("Global maximum absolute value")
        for ax in row:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
            zero_flux_note(ax, run)
    axes[0, 0].set_title("Signed spatial fluxes")
    axes[0, 1].set_title("Global flux magnitude histories")
    axes[0, 0].legend(fontsize=8)
    heading(fig, run, "Single-shock transport: conduction versus species / enthalpy diffusion",
            r"RHS convention: $+\nabla\cdot F_v$; species / heat signs oppose physical Fick / heat flux signs")
    save(fig, output, "06_transport_profiles_and_histories", dpi)


def matching_ns_run(run, all_runs):
    if run.meta["transport"] != "inviscid":
        return None
    keys = ("problem", "direction", "degree", "num_elements_x", "num_elements_y", "num_elements_z",
            "length", "initial_pressure", "initial_temperature", "incident_mach", "shock_position",
            "interface_position", "interface_half_width", "Y_He_left", "Y_He_right", "mode", "volume_form",
            "surface_flux", "fv_flux", "integrator", "theta_speed", "species_mean_repair_tol", "cfl", "cfl_parabolic",
            "alpha_limit", "alpha_cutoff", "alpha_smooth")
    candidates = [other for other in all_runs if other.meta["transport"] != "inviscid"
                  and all(other.meta[key] == run.meta[key] for key in keys)
                  and max(other.profiles) == max(run.profiles)]
    if len(candidates) > 1:
        raise ValueError(f"More than one matching NS run for {run.history_path}")
    if not candidates:
        return None
    ns = candidates[0]
    fields = ["s", "density", "normal_velocity", "pressure_theta", "temperature", "Y_He", "theta"]
    if run.initial.shape[0] != ns.initial.shape[0] or not np.allclose(run.initial[fields], ns.initial[fields], rtol=1e-12, atol=1e-12):
        raise ValueError("NS/inviscid initial profiles are not matched")
    return ns


def paired_trace(axis, ns, inviscid, field, time_us, scale=1.0):
    trace(axis, ns.profiles[time_us], field, scale=scale, color=BLUE, label="NS")
    trace(axis, inviscid.profiles[time_us], field, scale=scale, color=ORANGE, linestyle="--", label="Inviscid")


def comparison_heading(fig, ns, inviscid, text, note="Matched initial data / numerical parameters; curves retain separate DG face traces"):
    fig.suptitle(f"{text} — Kx={int(ns.meta['num_elements_x'])}, NS {ns.batch} / inviscid {inviscid.batch}\n{note}", fontsize=12)


def comparison_metrics(ns, inviscid):
    rows = []
    for t in sorted(set(ns.profiles) & set(inviscid.profiles)):
        a = ns.history[np.isclose(ns.time_us, t, rtol=0, atol=1e-9)].iloc[0]
        b = inviscid.history[np.isclose(inviscid.time_us, t, rtol=0, atol=1e-9)].iloc[0]
        record = {"time_us": t}
        for prefix, row, run in (("ns", a, ns), ("inviscid", b, inviscid)):
            for field in CLOSURE_FIELDS:
                record[f"{prefix}_{field}_percent"] = float(100 * row[field])
            record[f"{prefix}_temperature_excess_K"] = float(row["temperature_excess_above_initial_max"])
            record[f"{prefix}_temperature_peak_x_mm"] = float(row["temperature_peak_position"] * 1e3)
            record[f"{prefix}_pressure_ambient_deviation_linf_Pa"] = float(row["pressure_ambient_deviation_linf"])
            record[f"{prefix}_normal_speed_linf_m_s"] = float(max(abs(row["normal_velocity_min"]), abs(row["normal_velocity_max"])))
            record[f"{prefix}_max_delta_Y_initial_profile"] = float(run.profiles[t]["delta_Y_initial"].abs().max())
        record["temperature_excess_NS_minus_inviscid_K"] = record["ns_temperature_excess_K"] - record["inviscid_temperature_excess_K"]
        rows.append(record)
    return rows


def plot_ns_comparisons(ns, inviscid, output, dpi):
    time_us = max(inviscid.profiles)
    products = {}
    if inviscid.problem == "contact":
        fig, axes = plt.subplots(3, 2, figsize=(13.0, 10.0), sharex=True, layout="constrained")
        center = float(inviscid.meta["interface_position"]) * inviscid.length_mm
        for ax, field, label in zip(axes.flat,
            ("delta_Y_initial", "delta_theta_initial", "delta_p_theta", "delta_T", "normal_velocity", "signed_closure_percent"),
            (r"$Y_{\mathrm{He}}-Y_{\mathrm{He}}(x,0)$", r"$\theta-\theta(x,0)$", r"$p_\theta-p_0$ [Pa]", r"$T-T_0$ [K]", r"$u_x$ [m/s]", "Signed closure [%]")):
            paired_trace(ax, ns, inviscid, field, time_us)
            space_axis(ax, inviscid, (center - 0.7, center + 0.7))
            ax.set_ylabel(label)
            ax.axhline(0, color=GRAY, lw=0.6)
        axes[0, 0].legend(fontsize=8)
        comparison_heading(fig, ns, inviscid, f"Material-layer final profiles at {time_us:g} us",
                           "Same axes for NS / inviscid; layer zoom; full-domain inviscid drift is retained in its separate profile figures")
        stem = "07_ns_inviscid_final_profiles"
        save(fig, output, stem, dpi)
        products[stem] = "同网格同一最终时刻的组分/theta 变化、压力、温度、速度及闭合差对照"

        fig, axes = plt.subplots(3, 2, figsize=(13.2, 10.0), sharex=True, layout="constrained")
        for index, (norm, norm_label) in enumerate(zip(CLOSURE_FIELDS, CLOSURE_LABELS)):
            for run, color, style, label in ((ns, BLUE, "-", "NS"), (inviscid, ORANGE, "--", "Inviscid")):
                values = run.history[norm].to_numpy() * 100
                axes[index, 0].semilogy(run.time_us, np.where(values > 0, values, np.nan), linestyle=style, marker=".", color=color, ms=3, label=label)
                if index == 0:
                    response = run.history["pressure_ambient_deviation_linf"].to_numpy()
                elif index == 1:
                    response = np.maximum(abs(run.history["temperature_min"] - run.meta["initial_temperature"]),
                                          abs(run.history["temperature_max"] - run.meta["initial_temperature"])).to_numpy()
                else:
                    response = np.maximum(abs(run.history["normal_velocity_min"]), abs(run.history["normal_velocity_max"])).to_numpy()
                axes[index, 1].semilogy(run.time_us, np.where(response > 0, response, np.nan), linestyle=style, marker=".", color=color, ms=3, label=label)
            axes[index, 0].set_ylabel(f"Closure {norm_label} [%]")
            for ax in axes[index]:
                time_axis(ax, inviscid)
        for ax, label in zip(axes[:, 1], (r"Global max $|p_\theta-p_0|$ [Pa]", r"Global max $|T-T_0|$ [K]", r"Global max $|u_x|$ [m/s]")):
            ax.set_ylabel(label)
        axes[0, 0].legend(fontsize=8)
        comparison_heading(fig, ns, inviscid, "Material-layer closure and response histories",
                           "Log scales; zero values omitted; each history uses its actual accepted-step times without resampling")
        stem = "08_ns_inviscid_closure_response_histories"
        save(fig, output, stem, dpi)
        products[stem] = "NS/inviscid 的 Linf、RMS、平均绝对闭合差及压力/温度/速度响应历史"
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.3), sharex=True, layout="constrained")
        for ax, field, label, scale in zip(axes.flat, ("density", "normal_velocity", "pressure_theta", "temperature"),
            (r"$\rho$ [kg/m$^3$]", r"$u_x$ [m/s]", r"$p_\theta$ [kPa]", r"$T$ [K]"), (1, 1, 1e-3, 1)):
            paired_trace(ax, ns, inviscid, field, time_us, scale)
            space_axis(ax, inviscid)
            ax.set_ylabel(label)
        axes[0, 0].legend(fontsize=8)
        comparison_heading(fig, ns, inviscid, f"Single-shock final profiles at {time_us:g} us")
        stem = "07_ns_inviscid_final_profiles"
        save(fig, output, stem, dpi)
        products[stem] = "同网格同一最终时刻的 rho、u_x、p_theta、T 对照"

        times = [t for t in (0.2, 1.0, 4.0, 8.0) if t in ns.profiles and t in inviscid.profiles]
        fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.3), sharex=True, sharey=True, layout="constrained")
        for ax, t in zip(axes.flat, times):
            paired_trace(ax, ns, inviscid, "temperature", t)
            ax.axhline(ns.meta["temperature_initial_max"], color=GRAY, ls=":", lw=0.8)
            space_axis(ax, inviscid, (1.65, 4.5))
            ax.set_ylim(ns.meta["temperature_initial_max"] - 1.5, max(ns.history["temperature_max"].max(), inviscid.history["temperature_max"].max()) + 1)
            ax.set_ylabel(r"$T$ [K]")
            ax.set_title(f"{t:g} $\\mu$s")
        axes[0, 0].legend(fontsize=8)
        comparison_heading(fig, ns, inviscid, "Early temperature spike: matched physical times",
                           "Identical x / T ranges in all panels; real profiles only; cold upstream state is outside the vertical zoom")
        stem = "08_ns_inviscid_temperature_evolution"
        save(fig, output, stem, dpi)
        products[stem] = "0.2、1、4、8 μs 温度尖峰对照，各图保持相同 x/T 范围"

        fig, axes = plt.subplots(3, 1, figsize=(12.5, 10.2), sharex=True, layout="constrained")
        for run, color, style, label in ((ns, BLUE, "-", "NS"), (inviscid, ORANGE, "--", "Inviscid")):
            h, t = run.history, run.time_us
            axes[0].plot(t, h["temperature_excess_above_initial_max"], linestyle=style, marker=".", color=color, ms=3, label=label)
            valid = (t > 0) & (h["temperature_excess_above_initial_max"].to_numpy() > 1e-8)
            axes[1].plot(t[valid], h.loc[valid, "temperature_peak_position"] * 1e3, linestyle=style, marker=".", color=color, ms=3, label=label)
        axes[0].set_ylabel("Temperature excess [K]")
        axes[0].legend(fontsize=8)
        axes[1].plot(inviscid.time_us, inviscid.shock_reference_mm(inviscid.time_us), ":", color=GRAY, label="Shock positioning reference")
        axes[1].plot(inviscid.time_us, inviscid.advect_reference_mm(inviscid.time_us), ":", color=GREEN, label="Advection positioning reference")
        axes[1].set_ylabel("Temperature peak position [mm]")
        axes[1].legend(fontsize=8, ncol=2)
        records = comparison_metrics(ns, inviscid)
        axes[2].plot([r["time_us"] for r in records], [r["temperature_excess_NS_minus_inviscid_K"] for r in records], "o-", color=BLUE, ms=4)
        axes[2].axhline(0, color=GRAY, lw=0.8)
        axes[2].set_ylabel("Excess NS - inviscid [K]")
        for ax in axes:
            time_axis(ax, inviscid)
        comparison_heading(fig, ns, inviscid, "Temperature excess and trajectory comparison",
                           "Bottom: differences only at exactly matched saved-profile times; histories above retain their distinct time samples")
        stem = "09_ns_inviscid_temperature_peak_histories"
        save(fig, output, stem, dpi)
        products[stem] = "温度超调幅度与轨迹历史，以及真实共同时刻的 NS−inviscid 超调差"
    return products


def comparison_inventory(run, all_runs):
    return [{"problem": run.problem, "transport_group": kind, "normal_elements": nx,
             "available": any(r.problem == run.problem and int(r.meta["num_elements_x"]) == nx
                              and (r.meta["transport"] != "inviscid") == (kind == "NS") for r in all_runs)}
            for kind in ("NS", "inviscid") for nx in (80, 160)]


def summarize(run, metrics, inventory):
    h = run.history
    cp = h.loc[h["closure_relative_linf"].idxmax()]
    tp = h.loc[h["temperature_excess_above_initial_max"].idxmax()]
    balances = {}
    for field in BALANCES:
        residual = h[f"rate_{field}"] + h[f"net_outward_flux_{field}"] - h[f"rate_balance_{field}"]
        balances[field] = float(residual.abs().max())
    repair_fields = [f for f in h if f.startswith("species_mean_") and f != "species_mean_repair_tol"] + ["species_mass_redistributed"]
    s = {
        "problem": run.problem, "batch": run.batch, "transport": str(run.meta["transport"]),
        "history_path": str(run.history_path), "mpi_ranks": int(run.meta["mpi_ranks"]),
        "degree": int(run.meta["degree"]), "elements_xyz": [int(run.meta[f"num_elements_{a}"]) for a in "xyz"],
        "history_samples": len(h), "accepted_steps": int(run.meta["steps"]),
        "saved_profile_times_us": list(run.profiles), "profile_count": len(run.profiles),
        "rows_per_profile": len(run.initial),
        "coincident_DG_face_pairs_per_profile": len(run.initial) - len(np.unique(np.round(run.initial["s"], 14))),
        "profile_peak_convention": "Actual sampled transverse quadrature means; no spatial refinement or temporal interpolation",
        "history_peak_convention": "Full 3D nodal extrema; norms use physical-volume LGL quadrature",
        "closure_final_percent": {field: float(100 * run.meta[field]) for field in CLOSURE_FIELDS},
        "closure_peak_linf_percent": float(100 * cp["closure_relative_linf"]),
        "closure_peak_time_us": float(cp["time"] * 1e6),
        "closure_final_peak_x_global_mm": float(run.meta["closure_peak_position"] * 1e3),
        "temperature_initial_max_K": float(run.meta["temperature_initial_max"]),
        "temperature_excess_max_history_K": float(tp["temperature_excess_above_initial_max"]),
        "temperature_excess_peak_time_us": float(tp["time"] * 1e6),
        "temperature_final_max_global_K": float(run.meta["temperature_max"]),
        "temperature_final_peak_x_global_mm": float(run.meta["temperature_peak_position"] * 1e3),
        "temperature_final_excess_K": float(run.meta["temperature_excess_above_initial_max"]),
        "final_transverse_velocity_linf_m_s": float(run.meta["transverse_velocity_linf"]),
        "max_absolute_relative_rate_balance": float(h[[f"relative_rate_balance_{f}" for f in BALANCES]].abs().to_numpy().max()),
        "rate_balance_recomputation_max_discrepancy": balances,
        "mean_repair_max_statistics": {f: float(h[f].max()) for f in repair_fields},
        "rejected_attempts": int(run.meta["rejected_attempts"]),
        "positivity_limited": int(run.meta["positivity_limited"]), "positivity_failed": int(run.meta["positivity_failed"]),
        "comparison_inventory": inventory, "snapshot_metrics": metrics,
        "notes": ["Only supplied simulation results are plotted; missing comparison datasets are not synthesized.",
                  "No collision-time marker; no material-layer position or width analysis for shock-mixture.",
                  "RHS transport flux convention is +div(Fv); signed species and heat fluxes oppose physical Fick/heat fluxes.",
                  "Global history norms differ from ratios formed from transverse mean pressures.",
                  "Conservation residuals are instantaneous semi-discrete rate balances, not accumulated errors.",
                  "History sampling may miss intermediate maxima; plotted times come from saved timestamps."],
    }
    if run.problem == "contact":
        s["initial_layer_center_mm"] = float(run.meta["interface_position"]) * run.length_mm
        s["final_max_abs_delta_Y_from_initial"] = float(run.final["delta_Y_initial"].abs().max())
        s["final_max_abs_delta_theta_from_initial"] = float(run.final["delta_theta_initial"].abs().max())
        for field in ("delta_p_theta", "delta_T", "normal_velocity"):
            s["final_" + field + "_profile_abs_peak_x_mm"] = float(run.final.loc[run.final[field].abs().idxmax(), "s"] * 1e3)
    else:
        s["trajectory_references"] = {"initial_shock_x_mm": float(run.meta["shock_position"]) * run.length_mm,
                                      "shock_speed_m_s": run.shock_speed, "advection_speed_m_s": run.postshock_speed,
                                      "final_shock_reference_mm": float(run.shock_reference_mm(max(run.profiles))),
                                      "final_advection_reference_mm": float(run.advect_reference_mm(max(run.profiles)))}
        s["final_peak_minus_advection_reference_mm"] = s["temperature_final_peak_x_global_mm"] - s["trajectory_references"]["final_advection_reference_mm"]
        s["max_Y_He_departure_global"] = float(h["Y_He_initial_range_violation_linf"].max())
        valid = h[(h["time"] > 0) & (h["temperature_excess_above_initial_max"] > 1e-8)]
        if not valid.empty:
            row = valid.iloc[0]
            s["first_saved_nontrivial_temperature_excess"] = {"time_us": float(row["time"] * 1e6),
                                                            "excess_K": float(row["temperature_excess_above_initial_max"])}
    return s


def write_report(run, summary, output, output_root, dpi):
    s, last = summary, summary["snapshot_metrics"][-1]
    available = "\n".join(f"| {r['transport_group']} | {r['normal_elements']} | {'已提供' if r['available'] else '未提供，后续补充'} |" for r in s["comparison_inventory"])
    norms = s["closure_final_percent"]
    comparison_rows = "\n".join(f"| [{stem[:2]}]({stem}.png) | {label} |" for stem, label in s.get("ns_comparison_figures", {}).items())
    comparison_note = "已完成同网格、同初值的 NS/inviscid 对照。80 网格尚未提供，网格对照留待补充后制作。对照历史保留各自采样时刻；只有共同保存的实际时刻才计算快照差值。" if comparison_rows else "本次完成现有结果；NS/inviscid 与 80/160 的成对比较按已提供的数据补充，不据单网格给出收敛结论。"
    comparison_details = ""
    if "ns_comparison" in s:
        c = s["ns_comparison"]
        comparison_details = (f"\n配对 NS 数据：`{c['ns_history']}`。两者的初值、网格、方法/CFL 参数已核对一致，全部 {len(c['common_saved_times_us'])} 个保存时刻可直接配对。"
                              "输运关闭后接受步长/步数仍可能变化，因此本对照不能单独分解空间输运和时间离散的贡献。\n")
    if run.problem == "contact" and run.meta["transport"] == "inviscid":
        contact_transport_note = "inviscid 的全部组分扩散、Fourier 导热、扩散焓通量在所有已保存时刻均为零。零通量不定义有定位意义的峰位；图中明确标为零。"
        contact_conclusion = (f"该 inviscid 基线的组分/theta 剖面变化很小、压力闭合差很小，但并非处处严格保持静止。最终平均剖面的最大 |p_theta−p0|、|T−T0|、|u_x| 均位于 "
                              f"{s['final_delta_p_theta_profile_abs_peak_x_mm']:.6f}、{s['final_delta_T_profile_abs_peak_x_mm']:.6f}、{s['final_normal_velocity_profile_abs_peak_x_mm']:.6f} mm，"
                              f"全域历史压力偏差最大值 {run.history['pressure_ambient_deviation_linf'].max():.6e} Pa。全域图保留出口附近这类小漂移，应与材料层闭合差区分。")
    else:
        contact_transport_note = (f"最终组分扩散最大绝对值位于 {last['J_He_rhs_normal_abs_peak_x_mm']:.6f} mm；Fourier 通量位于 {last['fourier_rhs_normal_abs_peak_x_mm']:.6f} mm；"
                                  f"扩散焓通量位于 {last['diffusion_enthalpy_rhs_normal_abs_peak_x_mm']:.6f} mm。图 04 比较这些区域与闭合差的对应关系，空间相关本身不能单独证明因果。")
        contact_conclusion = "该完整 NS 材料层在没有激波撞击时出现闭合差；需要结合已提供的 inviscid 基线以及后续另一套网格区分输运和离散贡献。"
    common = f"""## 数据与绘图约定

- N={s['degree']}，网格 {'×'.join(map(str, s['elements_xyz']))}，MPI ranks={s['mpi_ranks']}，输运={s['transport']}，接受 {s['accepted_steps']} 步，最终 {max(run.profiles):g} μs。
- 使用全部 {s['profile_count']} 份真实剖面，实际时间为 {', '.join(f'{t:g}' for t in s['saved_profile_times_us'])} μs；演化叠加图主要取 0、0.2、1、4、8 μs。其余时刻也列入 snapshot_metrics.csv。
- 每份剖面保留 {s['rows_per_profile']} 行和 {s['coincident_DG_face_pairs_per_profile']} 对重合面坐标，按 normal_cell/lgl_node 分段连接；最终及中间曲线显示实际 LGL 节点。未合并重复坐标、未用三次样条、未插值制造时间快照。
- 空间单位 mm、时间单位 μs。两项均无激波–材料层碰撞，因此没有碰撞时间线。单激波不计算材料层中心或宽度。
- 剖面为横向物理面积求积均值；历史为全三维节点极值。闭合差空间图使用 100(平均 p_EOS−平均 p_theta)/平均 p_theta；历史三个闭合范数直接使用程序输出，其中 RMS、平均绝对值按物理体积加权。两种统计口径可能不同，尤其在舍入量级。
- 组分扩散、Fourier 导热和扩散焓通量使用 RHS 的 **+div(F_v)** 约定，符号与通常物理 Fick 通量/热流相反。历史通量 Linf 为绝对值最大值。
- 每幅图仅输出 PNG，{dpi} dpi。曲线均来自保存数据；初始平台水平线和定位参考线均有显式标注。

## 当前对照数据

| 输运 | 法向单元数 | 状态 |
|---|---:|---|
{available}

{comparison_note}
{comparison_details}

## 辅助运行统计

- 六个守恒分量的最大绝对相对瞬时收支残差：{s['max_absolute_relative_rate_balance']:.6e}。口径为积分 RHS 与边界净流出的当前时刻抵消量，不能解释为累计守恒误差。
- 拒绝次数：{s['rejected_attempts']}；正性限制/失败累计数：{s['positivity_limited']}/{s['positivity_failed']}。
- 均值修复统计：`{json.dumps(s['mean_repair_max_statistics'],ensure_ascii=False)}`。
- 最终横向速度全域最大范数：{s['final_transverse_velocity_linf_m_s']:.6e} m/s。
"""
    if run.problem == "contact":
        contents = f"""# 静止空气/氦气材料层：{run.batch}

## 图像索引

| 图 | 内容 |
|---|---|
| [01](01_material_layer_evolution.png) | Y_He、theta 及各自相对初始剖面的变化；全域与 5 mm 附近 |
| [02](02_pressure_closure_evolution.png) | 最终两种压力相对 p0 的变化、带符号闭合差演化 |
| [03](03_small_disturbance_profiles.png) | p_theta−p0、T−T0、u_x 的全域传播和材料层局部响应 |
| [04](04_transport_closure_correspondence.png) | 最终闭合差、组分扩散、Fourier/扩散焓通量及组分位置对照 |
| [05](05_closure_norm_histories.png) | 全域 Linf、物理加权 RMS、平均绝对闭合差历史 |
| [06](06_transport_time_histories.png) | 三种输运通量的全域最大绝对值历史 |
{comparison_rows}

## 定量观察

- 此结果没有激波。最终闭合差 Linf={norms['closure_relative_linf']:.6g}%，RMS={norms['closure_relative_rms']:.6g}%，平均绝对值={norms['closure_relative_mean_abs']:.6g}%。Linf 最大位置约 {s['closure_final_peak_x_global_mm']:.6f} mm；其绝对量级见上述范数。
- 全部历史采样中的闭合差 Linf 峰值为 {s['closure_peak_linf_percent']:.6g}%，时间 {s['closure_peak_time_us']:.6f} μs。峰值/RMS/平均绝对值分别反映局部极值和体积偏差，不能互相代替。
- 最终横向均值剖面 p_theta−p0 范围 {last['p_theta_departure_min_Pa']:.6e} 至 {last['p_theta_departure_max_Pa']:.6e} Pa；T−T0 范围 {last['delta_T_min_K']:.6e} 至 {last['delta_T_max_K']:.6e} K；u_x 范围 {last['velocity_min_m_s']:.6e} 至 {last['velocity_max_m_s']:.6e} m/s。
- 最终相对初始剖面的最大 |ΔY_He|={s['final_max_abs_delta_Y_from_initial']:.6e}，最大 |Δtheta|={s['final_max_abs_delta_theta_from_initial']:.6e}。theta 没有组分扩散通量，其独立输运仍可受流动与数值离散影响。
- {contact_transport_note}
- {contact_conclusion}

{common}
"""
    else:
        reference = s["trajectory_references"]
        first = s.get("first_saved_nontrivial_temperature_excess", {})
        at02 = next((r for r in s["snapshot_metrics"] if r["time_us"] == 0.2), None)
        early_note = f"0.2 μs 的真实剖面已出现 {at02['temperature_excess_profile_K']:.6f} K 超调，峰值位于 {at02['temperature_peak_x_profile_mm']:.6f} mm。" if at02 else "未提供 0.2 μs 剖面。"
        contents = f"""# 同组分空气/氦气单激波：{run.batch}

## 图像索引

| 图 | 内容 |
|---|---|
| [01](01_basic_flow_profiles.png) | rho、u_x、p_theta、T 初末剖面 |
| [02](02_early_temperature_evolution.png) | 0、0.2、1、4、8 μs 温度演化和启动尖峰的温度范围放大 |
| [03](03_temperature_spike_local_fields.png) | 最终温度尖峰同一空间区间内的 T、rho、p_theta、u_x |
| [04](04_temperature_peak_history_and_trajectory.png) | 温度超调、峰值轨迹、激波/输运定位线及压力中值波前 |
| [05](05_constant_composition_pressure_consistency.png) | Y_He−0.02、带符号闭合差剖面及全域历史 |
| [06](06_transport_profiles_and_histories.png) | Fourier、组分扩散、扩散焓的初末剖面及最大值历史 |
{comparison_rows}

## 定量观察

- 初始最高温度 {s['temperature_initial_max_K']:.9f} K。{early_note}
- 最早保存到的非平凡温度超调在 {first.get('time_us',float('nan')):.6f} μs，幅度 {first.get('excess_K',float('nan')):.6f} K；这给出“该时刻之前已形成”的证据，不能由稀疏采样确定准确的首次形成时间。
- 历史采样最高超调 {s['temperature_excess_max_history_K']:.6f} K，出现在 {s['temperature_excess_peak_time_us']:.6f} μs。最终全域 Tmax={s['temperature_final_max_global_K']:.6f} K，超调 {s['temperature_final_excess_K']:.6f} K，峰值 x={s['temperature_final_peak_x_global_mm']:.6f} mm。
- 定位参考线使用 x_shock(t)=x0+{reference['shock_speed_m_s']:g}t 和 x_advect(t)=x0+{reference['advection_speed_m_s']:g}t，速度 m/s、t 为 s、x0={reference['initial_shock_x_mm']:g} mm。最终两条参考线分别在 {reference['final_shock_reference_mm']:.6f}、{reference['final_advection_reference_mm']:.6f} mm。实际温度峰相对输运线偏移 {s['final_peak_minus_advection_reference_mm']:.6f} mm；保存剖面中的压力中值波前约在 {last['pressure_midpoint_front_x_mm']:.6f} mm。
- 早期已出现尖峰，之后的剖面峰值逐渐与激波前沿分离、位置接近输运参考线，支持启动扰动随流动输运的解释。应结合本次 NS/inviscid 对照评估；两种输运都出现尖峰时，不能将尖峰仅归因于物理黏性/导热。该证据尚不足以独立认定来源，也不替代网格对照。
- 整个历史的最大 |Y_He−Y0| 为 {s['max_Y_He_departure_global']:.6e}；最终闭合差 Linf={norms['closure_relative_linf']:.6e}%，RMS={norms['closure_relative_rms']:.6e}%，平均绝对值={norms['closure_relative_mean_abs']:.6e}%。这些量需按图中的科学计数法读取，不能将极小纵轴上的形状直接视为可见物理扰动。
- t=0 的温度最大值来自平坦平台，极值位置不唯一，因此轨迹图省略初始平台的峰值位置。压力中值波前只在实际保存剖面中按单元内线性定位，跨 DG 跳跃时取面坐标；没有进行跨单元平滑。

{common}
"""
    batch_dir = next((p for p in run.history_path.parents if p.name == run.batch), run.history_path.parent)
    command_parts = [sys.executable, str(Path(__file__).resolve()), "--input-dir", s["reproduction"]["input_dir"],
                          "--output-root", str(output_root), "--dpi", str(dpi),
                          "--shock-speed", str(run.shock_speed), "--postshock-speed", str(run.postshock_speed), "--batch", run.batch]
    if s["reproduction"].get("compare_ns"):
        command_parts.append("--compare-ns")
    command = shlex.join(command_parts)
    contents += f"""
## 源数据与重现

历史：`{run.history_path}`。
复用仓库原有 cellwise LGL 绘图函数及 PNG 保存函数。依赖 Python、NumPy、pandas、Matplotlib；本次重点使用历史和所有中间剖面，不读取三维 VTU 生成额外切片。

```sh
{command}
```

完整数值：[analysis_summary.json](analysis_summary.json)；逐快照诊断：[snapshot_metrics.csv](snapshot_metrics.csv)；对照数据清单：[comparison_availability.csv](comparison_availability.csv)。
"""
    if comparison_rows:
        contents += "\n共同保存时刻的对照数值：[ns_inviscid_comparison_metrics.csv](ns_inviscid_comparison_metrics.csv)。\n"
    (output / "README.md").write_text(contents, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, help="Root containing the NS / inviscid case folders")
    parser.add_argument("--transport-filter", choices=("all", "ns", "inviscid"), default="all", help="Generate figures only for the selected transport group; retain all runs as comparison context")
    parser.add_argument("--batch", action="append", help="Generate only this batch; repeat for multiple batches")
    parser.add_argument("--compare-ns", action="store_true", help="Add same-grid NS comparisons to inviscid outputs when a matched NS run is available")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--shock-speed", type=float, default=556.575, help="Shock positioning reference speed [m/s]")
    parser.add_argument("--postshock-speed", type=float, default=255.364, help="Advection positioning reference speed [m/s]")
    args = parser.parse_args()
    paths = sorted(args.input_dir.resolve().rglob("air_helium_shock_interface_3d_mpi_history.csv"))
    if not paths:
        raise FileNotFoundError(f"No isolation histories below {args.input_dir}")
    all_runs = [read_run(path, args.shock_speed, args.postshock_speed) for path in paths]
    runs = [run for run in all_runs if (not args.batch or run.batch in args.batch)
            and (args.transport_filter == "all" or (run.meta["transport"] == "inviscid") == (args.transport_filter == "inviscid"))]
    if not runs:
        raise ValueError("No runs match --transport-filter / --batch")
    keys = [(run.folder, run.batch) for run in runs]
    if len(keys) != len(set(keys)):
        raise ValueError("More than one run per problem/batch; pass individual run directories to avoid output collisions")
    configure_plot_style()
    for run in runs:
        batch_dir = next((p for p in run.history_path.parents if p.name == run.batch), run.history_path.parent)
        output_root = args.output_root.resolve() if args.output_root else batch_dir.parents[1]
        output = output_root / run.folder / run.batch / "plots"
        output.mkdir(parents=True, exist_ok=True)
        metrics = profile_metrics(run)
        if run.problem == "contact":
            for plot in (plot_contact_material, plot_contact_closure, plot_contact_response,
                         plot_contact_transport, plot_contact_closure_history, plot_transport_histories):
                plot(run, output, args.dpi)
        else:
            for plot in (plot_shock_basic, plot_shock_temperature, plot_shock_local):
                plot(run, output, args.dpi)
            plot_shock_peak_history(run, metrics, output, args.dpi)
            plot_shock_consistency(run, output, args.dpi)
            plot_shock_transport(run, output, args.dpi)
        products = {}
        ns = matching_ns_run(run, all_runs) if args.compare_ns else None
        if ns is not None:
            products = plot_ns_comparisons(ns, run, output, args.dpi)
            pd.DataFrame(comparison_metrics(ns, run)).to_csv(output / "ns_inviscid_comparison_metrics.csv", index=False, float_format="%.17g")
        inventory = comparison_inventory(run, all_runs)
        summary = summarize(run, metrics, inventory)
        summary["ns_comparison_figures"] = products
        if ns is not None:
            summary["ns_comparison"] = {"ns_history": str(ns.history_path), "inviscid_history": str(run.history_path),
                                        "common_saved_times_us": sorted(set(ns.profiles) & set(run.profiles)),
                                        "matched_initial_and_numerical_parameters": True,
                                        "matched_time_metrics": comparison_metrics(ns, run)}
        summary["reproduction"] = {"script": str(Path(__file__).resolve()), "input_dir": str(args.input_dir.resolve()),
                                   "output_root": str(output_root), "output_dir": str(output), "python": sys.executable, "dpi": args.dpi,
                                   "transport_filter": args.transport_filter, "compare_ns": args.compare_ns}
        pd.DataFrame(metrics).to_csv(output / "snapshot_metrics.csv", index=False, float_format="%.17g")
        pd.DataFrame(inventory).to_csv(output / "comparison_availability.csv", index=False)
        (output / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_report(run, summary, output, output_root, args.dpi)
        print(f"Wrote report and metrics: {output}", flush=True)


if __name__ == "__main__":
    main()
