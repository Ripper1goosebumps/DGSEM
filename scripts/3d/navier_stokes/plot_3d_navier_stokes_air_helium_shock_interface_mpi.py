#!/usr/bin/env python3
"""Evaluate an x-normal planar shock / air-helium layer MPI run.

Uses the mixing-layer plot style and the existing appended-raw VTU reader.
CSV curves are drawn separately for every normal_cell, in LGL-node order;
coincident face coordinates are never merged. No spline is applied. The
optional native-LGL VTU slice also retains independent element traces.
Figures are saved as PNG; no vector output is generated.

Example:
  python scripts/3d/navier_stokes/plot_3d_navier_stokes_air_helium_shock_interface_mpi.py \
    --input-dir /path/to/air_helium_shock_interface_mpi/batch_001 \
    --output-dir /path/to/air_helium_shock_interface_mpi/batch_001/plots
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from plot_3d_navier_stokes_air_helium_mixing_layer_mpi import configure_plot_style

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "euler"))
from plot_3d_euler_spherical_riemann_mpi import read_vtu_shard


BLUE = "#1768ac"
ORANGE = "#d36b25"
GREEN = "#238b77"
GRAY = "#737980"
BALANCES = ("momentum_x", "momentum_y", "momentum_z", "energy", "mass_air", "mass_helium")
BALANCE_LABELS = (r"$\rho u_x$", r"$\rho u_y$", r"$\rho u_z$", r"$\rho E$", "Air mass", "He mass")


@dataclass
class Case:
    history_path: Path
    history: pd.DataFrame
    initial: pd.DataFrame
    final: pd.DataFrame
    arrival_us: float

    @property
    def meta(self) -> pd.Series:
        return self.history.iloc[-1]

    @property
    def length_mm(self) -> float:
        return float(self.meta["length"]) * 1e3

    @property
    def shock_mm(self) -> float:
        return float(self.meta["shock_position"]) * self.length_mm

    @property
    def interface_mm(self) -> float:
        return float(self.meta["interface_position"]) * self.length_mm

    @property
    def time_us(self) -> np.ndarray:
        return self.history["time"].to_numpy() * 1e6

    @property
    def final_label(self) -> str:
        return f"Final, {self.time_us[-1]:g} $\\mu$s"


def load_case(input_dir: Path, arrival_us: float) -> Case:
    paths = sorted(input_dir.rglob("air_helium_shock_interface_3d_mpi_history.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one run below {input_dir}; found {len(paths)} histories")
    history = pd.read_csv(paths[0], float_precision="round_trip")
    if len(history) < 2 or history.iloc[-1]["sample"] != "Final":
        raise ValueError("History must include a completed Final sample")
    if not np.isfinite(history["time"]).all() or np.any(np.diff(history["time"]) <= 0):
        raise ValueError("History times must be finite and strictly increasing")
    if set(history["direction"]) != {"x"}:
        raise ValueError("This plotting script currently requires direction=x")
    profiles = []
    for stage, row in (("initial", history.iloc[0]), ("final", history.iloc[-1])):
        path = paths[0].with_name(f"shock_interface_{stage}_profile.csv")
        with path.open(encoding="utf-8") as stream:
            header = stream.readline()
        match = re.search(r"time=([^;]+)", header)
        if match is None or not np.isclose(float(match[1]), row["time"], atol=1e-15, rtol=1e-12):
            raise ValueError(f"Profile time differs from history: {path}")
        frame = pd.read_csv(path, comment="#", float_precision="round_trip").sort_values(["normal_cell", "lgl_node"])
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite profile values: {path}")
        nodes = int(row["degree"]) + 1
        cells = int(row["num_elements_x"])
        if len(frame) != cells * nodes or frame.duplicated(["normal_cell", "lgl_node"]).any():
            raise ValueError(f"Unexpected cell/node inventory: {path}")
        if set(frame["normal_cell"]) != set(range(cells)):
            raise ValueError(f"Unexpected normal_cell IDs: {path}")
        for _, cell in frame.groupby("normal_cell", sort=False):
            if cell["lgl_node"].tolist() != list(range(nodes)) or np.any(np.diff(cell["s"]) <= 0):
                raise ValueError(f"Invalid within-cell LGL ordering: {path}")
        profiles.append(frame.reset_index(drop=True))
    if not np.allclose(profiles[0]["s"], profiles[1]["s"], rtol=0, atol=1e-14):
        raise ValueError("Initial and final profile grids differ")
    return Case(paths[0], history, *profiles, arrival_us)


def trace(axis, frame, field, *, scale=1.0, color=BLUE, label=None, initial=False, nodes=True, linestyle=None):
    """One line per DG cell, including both face traces and every LGL node."""
    for k, (_, cell) in enumerate(frame.groupby("normal_cell", sort=False)):
        axis.plot(
            cell["s"].to_numpy() * 1e3, cell[field].to_numpy() * scale,
            color=color, lw=1.35 if not initial else 1.2,
            ls=linestyle or ("--" if initial else "-"), marker="." if nodes and not initial else None,
            ms=2.7, label=label if k == 0 else None, zorder=3 if not initial else 2,
        )


def markers(axis, case, labels=False):
    for value, color, style, text in (
        (case.shock_mm, GRAY, ":", f"Initial shock: {case.shock_mm:g} mm"),
        (case.interface_mm, ORANGE, "--", f"Initial layer: {case.interface_mm:g} mm"),
    ):
        axis.axvline(value, color=color, ls=style, lw=0.85, alpha=0.85,
                     label=text if labels else None, zorder=1)
    axis.set_xlim(0, case.length_mm)
    axis.set_xlabel(r"$x$ [mm]")


def time_marker(axis, case):
    axis.axvline(case.arrival_us, color=ORANGE, ls="--", lw=1,
                 label=f"Nominal arrival: {case.arrival_us:g} $\\mu$s")
    axis.set_xlim(0, case.time_us[-1])
    axis.set_xlabel(r"Time [$\mu$s]")


def pair(axis, case, field, scale=1.0):
    trace(axis, case.initial, field, scale=scale, color=GRAY, initial=True, label="Initial, 0 $\\mu$s")
    trace(axis, case.final, field, scale=scale, color=BLUE, label=case.final_label)


def title(figure, main, note="Cellwise lines + native LGL nodes; both DG face traces retained"):
    figure.suptitle(f"{main}\n{note}", fontsize=13)


def save(figure, output_dir, stem, dpi):
    path = output_dir / f"{stem}.png"
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    print(f"Wrote {stem}.png", flush=True)


def plot_basic(case, output_dir, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5), layout="constrained")
    fields = (("density", r"Density $\rho$ [kg/m$^3$]", 1),
              ("normal_velocity", r"Normal velocity $u_x$ [m/s]", 1),
              ("pressure_theta", r"Pressure $p_\theta$ [kPa]", 1e-3),
              ("temperature", r"Temperature $T$ [K]", 1))
    for ax, (field, label, scale) in zip(axes.flat, fields):
        pair(ax, case, field, scale)
        markers(ax, case, labels=field == "density")
        ax.set_ylabel(label)
        ax.set_title(label.split(" [")[0])
    axes[0, 0].legend(fontsize=8, framealpha=0.93)
    title(fig, "Planar shock / air-helium layer: initial and final flow profiles",
          "Initial state shows evolution only; no exact post-interaction solution is available")
    save(fig, output_dir, "01_basic_flow_profiles", dpi)


def plot_species(case, output_dir, dpi):
    fig = plt.figure(figsize=(13.2, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.05, 1))
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    low, high = float(case.meta["Y_He_left"]), float(case.meta["Y_He_right"])
    extrema = []
    for index in (case.final["Y_He"].idxmin(), case.final["Y_He"].idxmax()):
        row = case.final.loc[index]
        extrema.append((float(row["s"] * 1e3), float(row["Y_He"])))
    for ax in axes:
        pair(ax, case, "Y_He")
        markers(ax, case)
        ax.axhline(low, color=GREEN, ls=":", lw=1, label=f"Initial plateaus: {low:g}, {high:g}")
        ax.axhline(high, color=GREEN, ls=":", lw=1)
        ax.set_ylabel(r"$Y_{\mathrm{He}}$")
    axes[0].set_title("Full profile")
    axes[0].legend(fontsize=8, loc="upper left")
    for ax, (x, y), plateau, name, side in zip(axes[1:], extrema, (low, high), ("Low plateau / undershoot", "High plateau / overshoot"), (-1, 1)):
        deviation = abs(y - plateau)
        center = x
        if deviation <= 1e-12:
            # A plateau extremum at floating-point scale can lie far from the
            # layer. Inspect the interface-side plateau without magnifying
            # round-off to fill the panel; leave all plotted samples intact.
            crossings = threshold_crossings(case.final, low + (0.1 if side < 0 else 0.9) * (high - low))
            if crossings:
                center = crossings[0 if side < 0 else -1] + side * 0.35
            span = 1e-5
            bound = "Min" if side < 0 else "Max"
            ax.text(0.97, 0.12, f"{bound} - initial plateau = {y - plateau:+.2e}\n"
                    "Extremum within $10^{-12}$ of initial plateau", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, color=ORANGE)
        else:
            span = 1.7 * deviation
            ax.plot(x, y, "o", color=ORANGE, ms=5, zorder=5)
            ax.annotate(f"{y:.8f}\n$x$ = {x:.5f} mm", (x, y), xytext=(14, 16 if y < plateau else -40),
                        textcoords="offset points", fontsize=9, color=ORANGE,
                        arrowprops={"arrowstyle": "-", "color": ORANGE})
        ax.set_xlim(max(0, center - 0.7), min(case.length_mm, center + 0.7))
        ax.set_ylim(plateau - span, plateau + span)
        ax.set_title(name)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    title(fig, "Helium mass fraction: interface motion and plateau extrema",
          "Profile is a transverse quadrature mean; broadening includes physical and numerical diffusion")
    save(fig, output_dir, "02_helium_mass_fraction_zoom", dpi)


def plot_closure(case, output_dir, dpi):
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8), sharex=True, layout="constrained")
    final = case.final.copy()
    final["signed_closure_percent"] = 100 * (final["pressure_EOS"] - final["pressure_theta"]) / final["pressure_theta"]
    trace(axes[0], final, "pressure_theta", scale=1e-3, label=r"$p_\theta$")
    trace(axes[0], final, "pressure_EOS", scale=1e-3, color=ORANGE, label=r"$p_{\mathrm{EOS}}$", linestyle="--", nodes=False)
    axes[0].set_ylabel("Pressure [kPa]")
    axes[0].legend()
    trace(axes[1], final, "signed_closure_percent", label="Signed pressure closure")
    axes[1].axhline(0, color=GRAY, lw=0.7)
    axes[1].set_ylabel(r"$100(p_{\mathrm{EOS}}-p_\theta)/p_\theta$ [%]")
    twin = axes[1].twinx()
    twin.grid(False)
    trace(twin, final, "Y_He", color=GREEN, label=r"$Y_{\mathrm{He}}$", nodes=False)
    twin.set_ylabel(r"$Y_{\mathrm{He}}$", color=GREEN)
    twin.set_ylim(-0.05, 1.05)
    handles, labels = axes[1].get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels()
    axes[1].legend(handles + h2, labels + l2, loc="lower left")
    for ax in axes:
        markers(ax, case)
    title(fig, f"Pressure closure and material interface at {case.time_us[-1]:g} $\\mu$s",
          "Signed closure uses the two plotted mean pressures; global nodal Linf is shown in the history")
    save(fig, output_dir, "03_pressure_closure_profiles", dpi)


def plot_hg(case, output_dir, dpi):
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.6), sharex=True, layout="constrained")
    for ax, field, label, scale in zip(axes, ("alpha", "pressure_theta", "Y_He"),
                                      (r"HG $\alpha$", r"$p_\theta$ [kPa]", r"$Y_{\mathrm{He}}$"), (1, 1e-3, 1)):
        trace(ax, case.final, field, scale=scale)
        markers(ax, case, labels=field == "pressure_theta")
        ax.set_ylabel(label)
        for _, cell in case.final.groupby("normal_cell", sort=False):
            if cell["alpha"].max() > 0:
                ax.axvspan(cell["s"].min() * 1e3, cell["s"].max() * 1e3, color=ORANGE, alpha=0.15, lw=0)
    axes[0].set_ylim(-0.04 * case.final["alpha"].max(), 1.3 * case.final["alpha"].max())
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].text(0.025, 0.88, f"Global final $\\alpha_{{max}}$ = {case.meta['alpha_max']:.6g}\n"
                 f"Active elements ($\\alpha>0$): {100 * case.meta['active_fraction']:.2f}%",
                 transform=axes[0].transAxes, va="top")
    axes[1].legend(loc="upper right", fontsize=8)
    title(fig, f"HG DG/FV blending versus pressure and composition at {case.time_us[-1]:g} $\\mu$s",
          "Orange bands: cells with nonzero final mean alpha; alpha=0 is DG, alpha=1 is full FV")
    save(fig, output_dir, "04_hg_pressure_species_comparison", dpi)


def plot_transport(case, output_dir, dpi):
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.4), sharex=True, layout="constrained")
    trace(axes[0], case.initial, "J_He_rhs_normal", color=GRAY, initial=True, label="Initial")
    trace(axes[0], case.final, "J_He_rhs_normal", label=case.final_label)
    axes[0].set_ylabel(r"$J^{\mathrm{RHS}}_{\mathrm{He},x}$ [kg/(m$^2$ s)]")
    axes[0].legend()
    trace(axes[1], case.final, "fourier_rhs_normal", scale=1e-3, label="Fourier")
    trace(axes[1], case.final, "diffusion_enthalpy_rhs_normal", scale=1e-3, color=ORANGE, label="Diffusion enthalpy")
    axes[1].set_ylabel(r"Energy flux [kW/m$^2$]")
    axes[1].legend()
    trace(axes[2], case.final, "pressure_theta", scale=1e-3, label=r"$p_\theta$")
    axes[2].set_ylabel(r"$p_\theta$ [kPa]")
    twin = axes[2].twinx()
    twin.grid(False)
    trace(twin, case.final, "Y_He", color=GREEN, nodes=False)
    twin.set_ylabel(r"$Y_{\mathrm{He}}$", color=GREEN)
    for ax in axes:
        markers(ax, case)
    title(fig, "Species diffusion, Fourier conduction and diffusion enthalpy",
          r"RHS convention: $+\nabla\cdot F_v$; plotted species / heat fluxes have opposite signs to physical Fick / heat fluxes")
    save(fig, output_dir, "05_transport_flux_profiles", dpi)


def plot_histories(case, output_dir, dpi):
    h, t = case.history, case.time_us
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), layout="constrained")
    ax = axes[0, 0]
    closure = 100 * h["closure_relative_linf"].to_numpy()
    ax.plot(t, closure, ".-", color=BLUE, ms=4)
    peak = int(np.argmax(closure))
    ax.annotate(f"Peak {closure[peak]:.3f}% at {t[peak]:.3f} $\\mu$s", (t[peak], closure[peak]),
                xytext=(0.03, 0.87), textcoords="axes fraction", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": GRAY})
    ax.text(0.97, 0.05, f"Final: {closure[-1]:.3f}%", transform=ax.transAxes, ha="right", fontsize=9)
    ax.set_ylabel(r"$100\,\mathrm{closure\_relative\_linf}$ [%]")
    ax.set_title("Pressure closure")
    ax = axes[0, 1]
    transverse = h["transverse_velocity_linf"].to_numpy()
    ax.semilogy(t, np.where(transverse > 0, transverse, np.nan), ".-", color=BLUE, ms=4)
    ax.text(0.04, 0.06, f"Initial: 0; final: {transverse[-1]:.3e} m/s", transform=ax.transAxes, fontsize=9)
    ax.set_ylabel(r"Transverse velocity $L^\infty$ [m/s]")
    ax.set_title("Departure from planar motion")
    ax = axes[1, 0]
    for field, label, color in (("alpha_max", r"$\alpha_{max}$", BLUE), ("alpha_mean", r"$\alpha_{mean}$", GREEN)):
        ax.semilogy(t, h[field], ".-", color=color, label=label, ms=4)
    ax.set_ylabel(r"HG $\alpha$ (log scale)")
    twin = ax.twinx()
    twin.grid(False)
    twin.plot(t, 100 * h["active_fraction"], ".--", color=ORANGE, label=r"Active ($\alpha>0$)", ms=3)
    twin.set_ylabel("Active elements [%]", color=ORANGE)
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, fontsize=8, loc="lower left")
    ax.set_title("HG activity at saved samples")
    ax = axes[1, 1]
    for field, label in zip(BALANCES, BALANCE_LABELS):
        values = np.abs(h[f"relative_rate_balance_{field}"].to_numpy())
        ax.semilogy(t, np.where(values > 0, values, np.nan), ".-", lw=1, ms=2, label=label)
    ax.set_ylabel("Absolute relative instantaneous residual")
    ax.set_title("Six conservative balances")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    for ax in axes.flat:
        time_marker(ax, case)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    title(fig, "Run histories: closure, transverse motion, HG and conservation",
          f"{len(h)} saved samples; orange dashed line is the nominal pre-interaction arrival at the initial layer center")
    save(fig, output_dir, "06_key_time_histories", dpi)


def plot_transport_histories(case, output_dir, dpi):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, layout="constrained")
    for ax, field, label, scale in zip(axes,
        ("J_He_rhs_normal_linf", "fourier_rhs_normal_linf", "diffusion_enthalpy_rhs_normal_linf"),
        (r"$\|J^{\mathrm{RHS}}_{\mathrm{He},x}\|_\infty$ [kg/(m$^2$ s)]", "Fourier max [kW/m$^2$]", "Diffusion enthalpy max [kW/m$^2$]"),
        (1, 1e-3, 1e-3)):
        ax.plot(case.time_us, case.history[field] * scale, ".-", color=BLUE, ms=4)
        time_marker(ax, case)
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    title(fig, "Transport flux maxima through shock / layer interaction",
          r"Global nodal $L^\infty$ magnitudes of RHS fluxes ($+\nabla\cdot F_v$); these are not signed histories")
    save(fig, output_dir, "07_transport_time_histories", dpi)


def plot_raw_balances(case, output_dir, dpi):
    fig, axes = plt.subplots(3, 2, figsize=(13.3, 10), sharex=True, layout="constrained")
    units = ("N", "N", "N", "W", "kg/s", "kg/s")
    for ax, field, label, unit in zip(axes.flat, BALANCES, BALANCE_LABELS, units):
        ax.plot(case.time_us, case.history[f"rate_balance_{field}"], ".-", color=BLUE, ms=3)
        ax.axhline(0, color=GRAY, lw=0.7)
        time_marker(ax, case)
        ax.set_title(label)
        ax.set_ylabel(f"Signed residual [{unit}]")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0, 0].legend(fontsize=8)
    title(fig, "Instantaneous conservative rate balances (signed, dimensional)",
          r"$\int RHS\,dV+\oint(\widehat F_a-\widehat F_v)\cdot n\,dS$; semi-discrete rate balance, not accumulated conservation error")
    save(fig, output_dir, "08_instantaneous_conservation_balances", dpi)


def plot_slice(case, output_dir, dpi):
    """Stream MPI pieces; retain one-sided z-center faces without node merging.

    The current solver exports native tensor-product LGL points in i,j,k
    order, with every element owning its own points. An explicit triangle
    list prevents interpolation between neighboring DG elements.
    """
    path = case.history_path.with_name("shock_interface_final.pvtu")
    if not path.exists():
        return {"available": False, "reason": "No final PVTU snapshot"}
    root = ET.parse(path).getroot()
    sources = [node.attrib["Source"] for node in root.findall(".//Piece")]
    if len(sources) != int(case.meta["mpi_ranks"]):
        raise ValueError("PVTU piece count differs from recorded MPI ranks")
    m = int(case.meta["degree"]) + 1
    nx = int(case.meta["num_elements_x"])
    n_normal = nx * m
    length = float(case.meta["length"])
    center = length / 2
    tolerance = length * 1e-10
    fields = ("pressure_theta", "Y_He", "velocity_y", "velocity_z")
    minima = {f: np.full(n_normal, np.inf) for f in fields}
    maxima = {f: np.full(n_normal, -np.inf) for f in fields}
    counts = np.zeros(n_normal, dtype=int)
    points_xy, values_p, values_y = [], [], []
    elements, points_total, transverse_max = 0, 0, 0.0
    x_expected = case.final["s"].to_numpy().reshape(nx, m)
    slice_elements = set()
    for rank, source in enumerate(sources):
        points, values, time, _ = read_vtu_shard(path.parent / source, set(fields))
        if set(values) != set(fields) or not np.isfinite(points).all():
            raise ValueError(f"Missing fields / invalid coordinates in {source}")
        if any(not np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Nonfinite volume values in {source}")
        if time is None or not np.isclose(time, case.meta["time"], rtol=1e-12, atol=1e-15):
            raise ValueError(f"Snapshot time differs from history in {source}")
        if len(points) % m**3:
            raise ValueError("Snapshot must use native (degree+1)^3 element points")
        xyz = points.reshape(-1, m, m, m, 3)
        n = len(xyz)
        cell_ids = np.floor(np.mean(xyz[..., 0], axis=(1, 2, 3)) / length * nx).astype(int)
        if np.any(cell_ids < 0) or np.any(cell_ids >= nx):
            raise ValueError(f"Invalid normal cell coordinates in {source}")
        if not np.allclose(xyz[..., 0], x_expected[cell_ids, None, None, :], rtol=0, atol=tolerance):
            raise ValueError("VTU points do not match the native LGL profile grid")
        normal_ids = np.broadcast_to(cell_ids[:, None, None, None] * m + np.arange(m), xyz.shape[:-1]).ravel()
        counts += np.bincount(normal_ids, minlength=n_normal)
        for field in fields:
            np.minimum.at(minima[field], normal_ids, values[field])
            np.maximum.at(maxima[field], normal_ids, values[field])
        transverse_max = max(transverse_max, float(np.hypot(values["velocity_y"], values["velocity_z"]).max()))
        # At a z face, take the element below the plane (z=5 mm^-).
        for element in range(n):
            z = xyz[element, :, 0, 0, 2]
            selected = np.flatnonzero(np.abs(z - center) < tolerance)
            if not len(selected) or z[0] >= center - tolerance:
                continue
            k = int(selected[0])
            face = xyz[element, k, :, :, :2]
            y_cell = int(np.floor(face[..., 1].mean() / length * int(case.meta["num_elements_y"])))
            key = (int(cell_ids[element]), y_cell)
            if key in slice_elements:
                raise ValueError("More than one selected z trace per x-y element")
            slice_elements.add(key)
            points_xy.append(face.reshape(-1, 2))
            values_p.append(values["pressure_theta"].reshape(n, m, m, m)[element, k].ravel())
            values_y.append(values["Y_He"].reshape(n, m, m, m)[element, k].ravel())
        elements += n
        points_total += len(points)
        if (rank + 1) % 128 == 0 or rank + 1 == len(sources):
            print(f"Read {rank + 1}/{len(sources)} VTU pieces", flush=True)
    expected_elements = nx * int(case.meta["num_elements_y"]) * int(case.meta["num_elements_z"])
    expected_per_normal = int(case.meta["num_elements_y"]) * int(case.meta["num_elements_z"]) * m**2
    if elements != expected_elements or np.any(counts != expected_per_normal):
        raise ValueError("Incomplete or duplicated native 3D element inventory")
    if len(slice_elements) != nx * int(case.meta["num_elements_y"]):
        raise ValueError("No complete native-LGL center plane; center must coincide with a z node")
    xy = np.concatenate(points_xy) * 1e3
    triangles = []
    for element in range(len(points_xy)):
        base = element * m**2
        for j in range(m - 1):
            for i in range(m - 1):
                a = base + j * m + i
                triangles.extend(((a, a + 1, a + m + 1), (a, a + m + 1, a + m)))
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], np.asarray(triangles))
    spans = {f: float(np.max(maxima[f] - minima[f])) for f in fields}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), layout="constrained")
    for ax, values, label, cmap in zip(axes, (np.concatenate(values_p) * 1e-3, np.concatenate(values_y)),
                                      (r"$p_\theta$ [kPa]", r"$Y_{\mathrm{He}}$"), ("magma", "viridis")):
        mesh = ax.tripcolor(triangulation, values, shading="gouraud", cmap=cmap, rasterized=True)
        fig.colorbar(mesh, ax=ax, label=label, shrink=0.8)
        ax.set(xlim=(0, case.length_mm), ylim=(0, case.length_mm), xlabel=r"$x$ [mm]", ylabel=r"$y$ [mm]", title=label)
        ax.set_aspect("equal")
        ax.grid(False)
    title(fig, f"Final x-y slice at z = {center * 1e3:g} mm (lower trace), t = {case.time_us[-1]:g} $\\mu$s",
          f"Max full-volume transverse spans at fixed (x-cell, LGL node): pressure {spans['pressure_theta']:.3e} Pa; Y_He {spans['Y_He']:.3e}")
    save(fig, output_dir, "09_final_xy_slice", dpi)
    return {"available": True, "pvtu": str(path), "mpi_pieces": len(sources), "elements": elements,
            "native_points": points_total, "slice_elements": len(points_xy), "slice_z_mm": center * 1e3,
            "trace": "z-minus; x/y element traces retained separately",
            "interpolation": "Piecewise linear triangles within each element only; no cross-element interpolation",
            "max_transverse_span_at_fixed_cell_and_lgl_node": spans,
            "transverse_velocity_linf_from_vtu": transverse_max}


def threshold_crossings(frame, threshold):
    """Linear crossing diagnostics within cells; jumps use their face coordinate."""
    positions = []
    groups = list(frame.groupby("normal_cell", sort=False))
    for _, cell in groups:
        x, y = cell["s"].to_numpy() * 1e3, cell["Y_He"].to_numpy()
        for a in range(len(x) - 1):
            if y[a] != y[a + 1] and (y[a] - threshold) * (y[a + 1] - threshold) <= 0:
                positions.append(x[a] + (threshold - y[a]) / (y[a + 1] - y[a]) * (x[a + 1] - x[a]))
    for (_, left), (_, right) in zip(groups[:-1], groups[1:]):
        if (left["Y_He"].iloc[-1] - threshold) * (right["Y_He"].iloc[0] - threshold) < 0:
            if not np.isclose(left["s"].iloc[-1], right["s"].iloc[0], rtol=0, atol=1e-14):
                raise ValueError("Adjacent cells do not share a face")
            positions.append(float(left["s"].iloc[-1] * 1e3))
    return sorted(set(round(float(x), 12) for x in positions))


def summarize(case, slice_summary):
    h, final = case.history, case.final
    low, high = float(case.meta["Y_He_left"]), float(case.meta["Y_He_right"])
    closure = (final["pressure_EOS"] - final["pressure_theta"]) / final["pressure_theta"]
    idx = int(np.argmax(np.abs(closure)))
    peak = h.loc[h["closure_relative_linf"].idxmax()]
    def extremum(field, mode):
        row = final.loc[getattr(final[field], "idx" + mode)()]
        return {"value": float(row[field]), "x_mm": float(row["s"] * 1e3),
                "normal_cell": int(row["normal_cell"]), "lgl_node": int(row["lgl_node"]),
                "alpha": float(row["alpha"])}
    thresholds = {}
    for stage, profile in (("initial", case.initial), ("final", final)):
        crossings = {str(q): threshold_crossings(profile, low + q * (high - low)) for q in (0.1, 0.5, 0.9)}
        thresholds[stage] = {"crossings_mm": crossings}
        if all(len(crossings[str(q)]) == 1 for q in (0.1, 0.5, 0.9)):
            thresholds[stage]["center_mm"] = crossings["0.5"][0]
            thresholds[stage]["width_10_90_mm"] = crossings["0.9"][0] - crossings["0.1"][0]
    active = []
    for cell_id, cell in final.groupby("normal_cell", sort=False):
        if cell["alpha"].max() > 0:
            active.append({"normal_cell": int(cell_id), "x_min_mm": float(cell["s"].min() * 1e3),
                           "x_max_mm": float(cell["s"].max() * 1e3), "alpha": float(cell["alpha"].mean())})
    repairs = {field: float(h[field].max()) for field in h if field.startswith("species_mean_") and field != "species_mean_repair_tol"}
    repairs["species_mass_redistributed"] = float(h["species_mass_redistributed"].max())
    # Recompute dimensional rate residuals to verify the CSV interpretation.
    discrepancies = {}
    for field in BALANCES:
        computed = h[f"rate_{field}"] + h[f"net_outward_flux_{field}"]
        discrepancies[field] = float(np.max(np.abs(computed - h[f"rate_balance_{field}"])))
    return {
        "history": str(case.history_path), "final_time_us": float(case.time_us[-1]),
        "degree": int(case.meta["degree"]), "mpi_ranks": int(case.meta["mpi_ranks"]),
        "elements_xyz": [int(case.meta[f"num_elements_{a}"]) for a in "xyz"],
        "accepted_steps": int(case.meta["steps"]), "history_samples": len(h),
        "profile_rows_each": len(final), "normal_cells": int(final["normal_cell"].nunique()),
        "coincident_face_pairs_preserved": len(final) - len(np.unique(np.round(final["s"], 14))),
        "initial_shock_mm": case.shock_mm, "initial_layer_center_mm": case.interface_mm,
        "nominal_arrival_us": case.arrival_us,
        "helium_minimum": extremum("Y_He", "min"), "helium_maximum": extremum("Y_He", "max"),
        "threshold_diagnostics": thresholds,
        "closure_peak_global_percent": float(100 * peak["closure_relative_linf"]),
        "closure_peak_time_us": float(peak["time"] * 1e6),
        "closure_final_global_percent": float(100 * case.meta["closure_relative_linf"]),
        "closure_final_signed_range_percent": [float(100 * closure.min()), float(100 * closure.max())],
        "closure_final_abs_peak_x_mm": float(final.loc[idx, "s"] * 1e3),
        "final_alpha_max_global": float(case.meta["alpha_max"]),
        "final_alpha_mean_global": float(case.meta["alpha_mean"]),
        "final_active_fraction_global": float(case.meta["active_fraction"]),
        "final_active_normal_cells": active,
        "final_transverse_velocity_linf": float(case.meta["transverse_velocity_linf"]),
        "max_absolute_relative_rate_balance": float(h[[f"relative_rate_balance_{f}" for f in BALANCES]].abs().to_numpy().max()),
        "rate_balance_recomputation_max_discrepancy": discrepancies,
        "max_absolute_dimensional_rate_balance": {f: float(h[f"rate_balance_{f}"].abs().max()) for f in BALANCES},
        "mean_repair_max_statistics": repairs,
        "rejected_attempts_final": int(case.meta["rejected_attempts"]),
        "positivity_limited_final": int(case.meta["positivity_limited"]),
        "positivity_failed_final": int(case.meta["positivity_failed"]),
        "slice": slice_summary,
        "notes": ["No exact post-interaction reference is available; initial state is not a final-time reference.",
                  "Profiles are transverse quadrature means; histories contain full-volume nodal extrema.",
                  "RHS fluxes use +div(Fv); species and heat flux signs oppose physical Fick/heat fluxes.",
                  "Width diagnostics use only within-cell linear crossings or face jump coordinates; no cubic interpolation.",
                  "Instantaneous rate balances are not time-integrated conservation errors.",
                  "The arrival marker is nominal for the incident shock reaching the initial layer center.",
                  "History sampling can miss intervening peaks and HG switches."],
    }


def write_readme(case, summary, output_dir):
    s = summary
    active = s["final_active_normal_cells"]
    regions = ", ".join(f"{a['x_min_mm']:.4f}–{a['x_max_mm']:.4f}" for a in active) or "无"
    batch_label = next((p.name for p in case.history_path.parents if re.fullmatch(r"batch_?\d+", p.name)), case.history_path.parent.name)
    threshold_lines = []
    for stage in ("initial", "final"):
        d = s["threshold_diagnostics"][stage]
        if "center_mm" in d:
            threshold_lines.append(f"- {stage}：平台归一化 50% 位置 {d['center_mm']:.6f} mm；10%–90% 厚度 {d['width_10_90_mm']:.6f} mm。")
    slice_note = "最终快照未提供，未生成二维切片。"
    if s["slice"]["available"]:
        spans = s["slice"]["max_transverse_span_at_fixed_cell_and_lgl_node"]
        slice_note = (f"读取全部 {s['slice']['mpi_pieces']} 个 MPI 分片、{s['slice']['native_points']} 个原生节点。"
                      f"固定同一 x 单元及 LGL 节点后，全体横向节点的最大压力跨度为 {spans['pressure_theta']:.6e} Pa，"
                      f"氦质量分数跨度为 {spans['Y_He']:.6e}；结合切片可评估平面流保持。")
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--input-dir", s["reproduction"]["input_dir"],
                          "--output-dir", str(output_dir), "--arrival-us", str(case.arrival_us),
                          "--dpi", str(s["reproduction"]["dpi"])])
    slice_index = "| [09](09_final_xy_slice.png) | 最终 z=L/2 下侧迹的 x-y 压力与组分切片 |" if s["slice"]["available"] else ""
    plateau_note = ""
    if abs(s['helium_maximum']['value'] - case.meta['Y_He_right']) <= 1e-12:
        delta = s['helium_maximum']['value'] - case.meta['Y_He_right']
        plateau_note = f"\n- 高平台最大值相对初始平台的差为 {delta:+.6e}，在 1e-12 以内。高平台放大图使用 ±1e-5 的纵轴范围，并观察材料层右侧平台；未将浮点量级差异放大为可见过冲。\n"
    contents = f"""# 三维平面激波–空气/氦气材料层 NS MPI：{batch_label} 评估图

源数据：`{case.history_path.parent}`。
N={s['degree']}，网格 {'×'.join(map(str, s['elements_xyz']))}，{s['mpi_ranks']} MPI ranks，最终 {s['final_time_us']:g} μs，接受 {s['accepted_steps']} 步。

## 图像索引

每幅图仅提供 PNG，分辨率 {s['reproduction']['dpi']} dpi。

| 图 | 内容 |
|---|---|
| [01](01_basic_flow_profiles.png) | 密度、法向速度、p_theta、温度初末剖面 |
| [02](02_helium_mass_fraction_zoom.png) | 氦质量分数全域及两侧平台放大 |
| [03](03_pressure_closure_profiles.png) | p_theta/p_EOS、带符号闭合差与组分对照 |
| [04](04_hg_pressure_species_comparison.png) | 最终 α、压力、组分共用横轴；非零 α 单元着色 |
| [05](05_transport_flux_profiles.png) | 组分扩散、Fourier 导热、扩散焓通量剖面 |
| [06](06_key_time_histories.png) | 闭合差、横向速度、HG、相对瞬时守恒收支历史 |
| [07](07_transport_time_histories.png) | 三类输运通量全域最大绝对值历史 |
| [08](08_instantaneous_conservation_balances.png) | 六分量带符号、带量纲瞬时收支残差 |
{slice_index}

## 定量观察

- 最终剖面 Y_He 最低 {s['helium_minimum']['value']:.9f}，x={s['helium_minimum']['x_mm']:.6f} mm；最高 {s['helium_maximum']['value']:.9f}，x={s['helium_maximum']['x_mm']:.6f} mm。两者均来自实际 LGL 值，未做逐点裁剪。
{plateau_note}
- 全域节点闭合差历史采样峰值 {s['closure_peak_global_percent']:.6f}%，t={s['closure_peak_time_us']:.6f} μs；最终 {s['closure_final_global_percent']:.6f}%。最终由均值压力计算的带符号剖面范围为 {s['closure_final_signed_range_percent'][0]:.6f}% 至 {s['closure_final_signed_range_percent'][1]:.6f}%，最大绝对值位于 x={s['closure_final_abs_peak_x_mm']:.6f} mm。
- 最终 α_max={s['final_alpha_max_global']:.9g}，α_mean={s['final_alpha_mean_global']:.9g}，激活比例 {100*s['final_active_fraction_global']:.3f}%。非零平均 α 的法向单元区间为 {regions} mm。组分最小值/最大值位置的平均 α 分别为 {s['helium_minimum']['alpha']:.9g}/{s['helium_maximum']['alpha']:.9g}：需要结合局部波形和加密结果评估，单凭 α 最大值或这一次最终快照不能认定捕捉充分。
- 最终全域横向速度范数最大值 {s['final_transverse_velocity_linf']:.6e} m/s。
- 所有历史采样、六个守恒分量的最大绝对相对瞬时收支残差为 {s['max_absolute_relative_rate_balance']:.6e}。它是 RHS 与边界净流出的半离散瞬时抵消量，不能解释为累计守恒误差。
- 均值修复相关统计及重分配质量最大值均为 {max(s['mean_repair_max_statistics'].values()):g}；拒绝步 {s['rejected_attempts_final']}，正性限制/失败累计数 {s['positivity_limited_final']}/{s['positivity_failed_final']}。
{chr(10).join(threshold_lines)}

{slice_note}

## 绘图与解释约定

- 横轴空间单位 mm、时间单位 μs；标出初始激波 x={s['initial_shock_mm']:g} mm、初始材料层中心 x={s['initial_layer_center_mm']:g} mm，以及名义到达时间 {s['nominal_arrival_us']:g} μs。材料层有有限初始厚度，该时间标记只表示入射激波按初始速度到达初始层中心的估计。
- 每份剖面保留 {s['profile_rows_each']} 行、{s['normal_cells']} 个单元、{s['coincident_face_pairs_preserved']} 对重合单元面坐标。按 normal_cell/lgl_node 分段连接，最终图标出 LGL 节点；不合并重合坐标、不跨单元插值、不使用三次样条。二维切片保留 x/y 两侧迹，只在单个单元内用线性三角形着色。
- 剖面是横向物理面积加权均值，历史最大值是全三维节点极值。03 图用两条均值压力计算闭合比，与输出的“节点闭合比的横向均值”可能有细微差别。
- 当前无相互作用后的精确解；初始曲线仅展示演化。界面增宽混合了物理扩散和数值耗散，不能单凭增宽认定物理扩散正确。10%–90% 指标相对 {case.meta['Y_He_left']:g}/{case.meta['Y_He_right']:g} 平台归一化，使用单元内线性定位，属于离散剖面的诊断。
- 所画扩散、Fourier 和扩散焓通量均采用 RHS 的 **+div(F_v)** 约定，与通常物理 Fick 组分通量、热流的方向相反。07 图为绝对值最大值，不含符号。
- {s['history_samples']} 个已保存历史采样点之间可能存在未记录的峰值或开关；折线只连接采样点。

## 重现

依赖：Python、NumPy、pandas、Matplotlib；VTU 解析复用仓库已有读取器，不依赖 VTK/PyVista。

```sh
{command}
```

结构化数值见 [analysis_summary.json](analysis_summary.json)。
"""
    (output_dir / "README.md").write_text(contents, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--arrival-us", type=float, default=5.39, help="Nominal arrival at initial layer center [microseconds]")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--skip-slice", action="store_true", help="Generate CSV diagnostics without reading VTU pieces")
    args = parser.parse_args()
    case = load_case(args.input_dir.resolve(), args.arrival_us)
    output_dir = (args.output_dir or args.input_dir / "plots").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()
    for plot in (plot_basic, plot_species, plot_closure, plot_hg, plot_transport,
                 plot_histories, plot_transport_histories, plot_raw_balances):
        plot(case, output_dir, args.dpi)
    slice_summary = {"available": False, "reason": "Skipped by --skip-slice"} if args.skip_slice else plot_slice(case, output_dir, args.dpi)
    summary = summarize(case, slice_summary)
    summary["reproduction"] = {"script": str(Path(__file__).resolve()), "input_dir": str(args.input_dir.resolve()),
                               "output_dir": str(output_dir), "python": sys.executable, "dpi": args.dpi}
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_readme(case, summary, output_dir)
    print(f"Wrote summary and README in {output_dir}", flush=True)


if __name__ == "__main__":
    main()
