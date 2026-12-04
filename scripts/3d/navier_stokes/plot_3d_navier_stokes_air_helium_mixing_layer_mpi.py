#!/usr/bin/env python3

"""Plot the 3D MPI air/helium mixing-layer verification data.

The case writes one-dimensional coarse/fine reference solutions, three 3D
grid histories, and initial/final line profiles.  This script compares all
coupled variables and transport terms without requiring VTK snapshots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GRID_COLORS = {10: "#8c8c8c", 20: "#2a9d8f", 40: "#1768ac"}
GRID_STYLES = {10: ":", 20: "--", 40: "-"}
INTERFACES = (0.25, 0.75)


@dataclass(frozen=True)
class ReferenceMetadata:
    length: float
    end_time: float
    pressure: float
    temperature: float
    transport: str
    direction: str


@dataclass
class CaseData:
    input_dir: Path
    data_dir: Path
    history_path: Path
    reference_path: Path
    metadata: ReferenceMetadata
    history: pd.DataFrame
    reference: pd.DataFrame
    profiles_initial: dict[int, pd.DataFrame]
    profiles_final: dict[int, pd.DataFrame]


PROFILE_VARIABLES = (
    ("Y_He", "reference_Y_He", r"$Y_{He}$", 1.0),
    ("density", "reference_rho", r"$\rho$ [kg/m$^3$]", 1.0),
    ("velocity_x", "reference_u", r"$u$ [m/s]", 1.0),
    ("pressure_theta", "reference_p", r"$p_\theta-p_0$ [Pa]", "pressure"),
    ("temperature", "reference_T", r"$T-T_0$ [K]", "temperature"),
    ("theta", "reference_theta", r"$\theta$", 1.0),
)

REFERENCE_VARIABLES = (
    ("Y_He_observable", r"$Y_{He}$", 1.0),
    ("u_observable", r"$u$ [m/s]", 1.0),
    ("p_observable", r"$p_\theta-p_0$ [Pa]", "pressure"),
    ("T_observable", r"$T-T_0$ [K]", "temperature"),
    ("theta_observable", r"$\theta$", 1.0),
)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#252a30",
            "axes.labelcolor": "#252a30",
            "axes.titleweight": "semibold",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.55,
            "font.size": 10,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
        }
    )


def read_metadata(path: Path) -> ReferenceMetadata:
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    parts = first_line.removeprefix("# ").removeprefix("#").split("|")
    if len(parts) < 7 or parts[0] != "pe-air-he-v1":
        raise ValueError(f"Unrecognized reference metadata in {path}")
    return ReferenceMetadata(
        length=float(parts[3]),
        end_time=float(parts[4]),
        pressure=float(parts[5]),
        temperature=float(parts[6]),
        transport=parts[1],
        direction=parts[2],
    )


def discover_case(input_dir: Path) -> CaseData:
    histories = sorted(input_dir.rglob("air_helium_mixing_3d_mpi_history.csv"))
    if len(histories) != 1:
        raise FileNotFoundError(
            f"Expected one 3D history below {input_dir}, found {len(histories)}"
        )
    data_dir = histories[0].parent
    reference_path = data_dir / "reference_1d.csv"
    if not reference_path.is_file():
        candidates = sorted(input_dir.rglob("reference_1d.csv"))
        if not candidates:
            raise FileNotFoundError("reference_1d.csv")
        reference_path = candidates[0]

    initial: dict[int, pd.DataFrame] = {}
    final: dict[int, pd.DataFrame] = {}
    for elements in (10, 20, 40):
        initial_path = data_dir / f"mixing_k{elements}_initial_profile.csv"
        final_path = data_dir / f"mixing_k{elements}_final_profile.csv"
        if not initial_path.is_file() or not final_path.is_file():
            raise FileNotFoundError(
                f"Missing initial/final profile for {elements}^3 below {data_dir}"
            )
        initial[elements] = pd.read_csv(initial_path)
        final[elements] = pd.read_csv(final_path)

    history = pd.read_csv(histories[0])
    reference = pd.read_csv(reference_path, comment="#")
    if set(reference["level"].unique()) != {"coarse", "fine"}:
        raise ValueError("Reference CSV must contain coarse and fine levels")
    return CaseData(
        input_dir=input_dir,
        data_dir=data_dir,
        history_path=histories[0],
        reference_path=reference_path,
        metadata=read_metadata(reference_path),
        history=history,
        reference=reference,
        profiles_initial=initial,
        profiles_final=final,
    )


def transformed(values: np.ndarray, transform: object, metadata: ReferenceMetadata) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if transform == "pressure":
        return result - metadata.pressure
    if transform == "temperature":
        return result - metadata.temperature
    return result * float(transform)


def periodic_interp(
    target_phase: np.ndarray, source_phase: np.ndarray, source_values: np.ndarray
) -> np.ndarray:
    phase = np.asarray(source_phase, dtype=float)
    values = np.asarray(source_values, dtype=float)
    order = np.argsort(phase)
    phase = phase[order]
    values = values[order]
    extended_phase = np.concatenate((phase, [phase[0] + 1.0]))
    extended_values = np.concatenate((values, [values[0]]))
    return np.interp(np.asarray(target_phase) % 1.0, extended_phase, extended_values)


def add_interface_markers(axis: plt.Axes) -> None:
    for location in INTERFACES:
        axis.axvline(location, color="#777777", lw=0.65, ls=":", alpha=0.75)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel(r"$x/L$")


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    print(f"Wrote {path}", flush=True)


def plot_final_profiles(data: CaseData, path: Path, dpi: int) -> None:
    fine = data.reference[data.reference["level"] == "fine"]
    reference_fields = {
        "Y_He": "Y_He_observable",
        "density": "rho_observable",
        "velocity_x": "u_observable",
        "pressure_theta": "p_observable",
        "temperature": "T_observable",
        "theta": "theta_observable",
    }
    figure, axes = plt.subplots(3, 2, figsize=(13.2, 11.2), constrained_layout=True)
    for axis, (field, _, label, transform) in zip(axes.flat, PROFILE_VARIABLES):
        ref_field = reference_fields[field]
        axis.plot(
            fine["phase"],
            transformed(fine[ref_field], transform, data.metadata),
            color="#111111",
            lw=2.0,
            label="1D reference (1024)",
            zorder=5,
        )
        for elements in (10, 20, 40):
            profile = data.profiles_final[elements]
            axis.plot(
                profile["phase"],
                transformed(profile[field], transform, data.metadata),
                color=GRID_COLORS[elements],
                ls=GRID_STYLES[elements],
                lw=1.45,
                label=rf"3D ${elements}^3$",
            )
        add_interface_markers(axis)
        axis.set_ylabel(label)
        axis.set_title(label.split(" [")[0])
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=9)
    figure.suptitle(
        rf"Final profiles at $t={data.metadata.end_time * 1.0e6:.1f}\,\mu s$",
        fontsize=15,
    )
    save_figure(figure, path, dpi)


def plot_interface_zoom(data: CaseData, path: Path, dpi: int) -> None:
    fine = data.reference[data.reference["level"] == "fine"]
    fields = (
        ("Y_He", "Y_He_observable", r"$Y_{He}$", 1.0),
        ("velocity_x", "u_observable", r"$u$ [m/s]", 1.0),
        ("pressure_theta", "p_observable", r"$p_\theta-p_0$ [Pa]", "pressure"),
        ("temperature", "T_observable", r"$T-T_0$ [K]", "temperature"),
        ("theta", "theta_observable", r"$\theta$", 1.0),
    )
    figure, axes = plt.subplots(3, 2, figsize=(12.8, 11.0), constrained_layout=True)
    for axis, (field, ref_field, label, transform) in zip(axes.flat, fields):
        axis.plot(
            fine["phase"],
            transformed(fine[ref_field], transform, data.metadata),
            color="#111111",
            lw=2.0,
            label="1D reference (1024)",
        )
        for elements in (10, 20, 40):
            profile = data.profiles_final[elements]
            axis.plot(
                profile["phase"],
                transformed(profile[field], transform, data.metadata),
                color=GRID_COLORS[elements],
                ls=GRID_STYLES[elements],
                lw=1.45,
                label=rf"3D ${elements}^3$",
            )
        axis.axvline(0.25, color="#777777", lw=0.7, ls=":")
        axis.set_xlim(0.19, 0.31)
        axis.set_xlabel(r"$x/L$")
        axis.set_ylabel(label)
        axis.set_title(label.split(" [")[0])
    axes.flat[-1].axis("off")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=9)
    figure.suptitle(r"Final-profile zoom near the $x/L=0.25$ interface", fontsize=15)
    save_figure(figure, path, dpi)


def plot_pressure_closure(data: CaseData, path: Path, dpi: int) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)
    for level, color, style, width in (
        ("coarse", "#666666", "--", 1.25),
        ("fine", "#111111", "-", 2.0),
    ):
        reference = data.reference[data.reference["level"] == level]
        axes[0].plot(
            reference["phase"],
            reference["p_observable"] - data.metadata.pressure,
            color=color,
            ls=style,
            lw=width,
            label=f"1D {level}",
        )
        axes[1].plot(
            reference["phase"],
            reference["p_EOS"] - data.metadata.pressure,
            color=color,
            ls=style,
            lw=width,
            label=f"1D {level}",
        )
        axes[2].plot(
            reference["phase"],
            100.0 * reference["closure_mismatch"] / reference["p_observable"],
            color=color,
            ls=style,
            lw=width,
            label=f"1D {level}",
        )
    for elements in (10, 20, 40):
        profile = data.profiles_final[elements]
        style = {
            "color": GRID_COLORS[elements],
            "ls": GRID_STYLES[elements],
            "lw": 1.35,
            "label": rf"3D ${elements}^3$",
        }
        axes[0].plot(
            profile["phase"], profile["pressure_theta"] - data.metadata.pressure, **style
        )
        axes[1].plot(
            profile["phase"], profile["pressure_EOS"] - data.metadata.pressure, **style
        )
        axes[2].plot(
            profile["phase"],
            100.0 * profile["closure_mismatch"] / profile["pressure_theta"],
            **style,
        )
    titles = (
        r"Independent pressure $p_\theta-p_0$",
        r"Composition EOS pressure $p_{EOS}-p_0$",
        r"Relative closure $(p_{EOS}-p_\theta)/p_\theta$",
    )
    ylabels = ("Pressure perturbation [Pa]", "Pressure perturbation [Pa]", "Percent [%]")
    for axis, title, ylabel in zip(axes, titles, ylabels):
        add_interface_markers(axis)
        axis.axhline(0.0, color="#333333", lw=0.7)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    figure.suptitle("Pressure-closure comparison: 3D and 1D references", fontsize=15)
    save_figure(figure, path, dpi)


def plot_reference_resolution(data: CaseData, path: Path, dpi: int) -> None:
    coarse = data.reference[data.reference["level"] == "coarse"]
    fine = data.reference[data.reference["level"] == "fine"]
    figure, axes = plt.subplots(5, 2, figsize=(13.2, 16.2), constrained_layout=True)
    for row, (field, label, transform) in enumerate(REFERENCE_VARIABLES):
        coarse_values = transformed(coarse[field], transform, data.metadata)
        fine_values = transformed(fine[field], transform, data.metadata)
        coarse_on_fine = periodic_interp(fine["phase"], coarse["phase"], coarse_values)
        difference = fine_values - coarse_on_fine
        axes[row, 0].plot(
            coarse["phase"], coarse_values, color="#777777", lw=1.1, ls="--", label="512"
        )
        axes[row, 0].plot(
            fine["phase"], fine_values, color="#111111", lw=1.5, label="1024"
        )
        axes[row, 1].plot(fine["phase"], difference, color="#c44536", lw=1.2)
        axes[row, 1].text(
            0.98,
            0.92,
            f"max |gap| = {np.max(np.abs(difference)):.3e}",
            transform=axes[row, 1].transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
        for axis in axes[row]:
            add_interface_markers(axis)
        axes[row, 0].set_ylabel(label)
        axes[row, 1].set_ylabel("1024 - interp(512)")
        axes[row, 0].legend(frameon=False)
    axes[0, 0].set_title("Reference profiles")
    axes[0, 1].set_title("Reference-resolution difference")
    figure.suptitle("One-dimensional reference-resolution check", fontsize=15)
    save_figure(figure, path, dpi)


def plot_local_errors(data: CaseData, path: Path, dpi: int) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(13.2, 11.4), constrained_layout=True)
    for axis, (field, reference_field, label, _) in zip(axes.flat, PROFILE_VARIABLES):
        all_errors: list[np.ndarray] = []
        for elements in (10, 20, 40):
            profile = data.profiles_final[elements]
            error = np.abs(
                np.asarray(profile[field], dtype=float)
                - np.asarray(profile[reference_field], dtype=float)
            )
            all_errors.append(error)
        maximum = max(float(np.max(values)) for values in all_errors)
        floor = max(maximum * 1.0e-9, np.finfo(float).tiny)
        for elements, error in zip((10, 20, 40), all_errors):
            profile = data.profiles_final[elements]
            axis.semilogy(
                profile["phase"],
                np.maximum(error, floor),
                color=GRID_COLORS[elements],
                ls=GRID_STYLES[elements],
                lw=1.45,
                label=rf"${elements}^3$",
            )
        add_interface_markers(axis)
        axis.set_ylabel(f"Absolute error: {label}")
        axis.set_title(label.split(" [")[0])
    axes[0, 0].legend(frameon=False, ncol=3)
    figure.suptitle("Local errors against the 1024-point reference", fontsize=15)
    save_figure(figure, path, dpi)


def plot_convergence(data: CaseData, path: Path, dpi: int) -> None:
    final = data.history[data.history["sample"] == "Final"].sort_values("mesh_size")
    h_over_l = np.asarray(final["mesh_size"], dtype=float) / data.metadata.length
    variables = (
        ("Y_He", "Y_He_rms_l2_error", "Y_He_linf_error", "#1768ac"),
        ("rho", "rho_rms_l2_error", "rho_linf_error", "#2a9d8f"),
        ("u", "u_rms_l2_error", "u_linf_error", "#c44536"),
        ("p", "p_rms_l2_error", "p_linf_error", "#8e5db7"),
        ("T", "T_rms_l2_error", "T_linf_error", "#e09f3e"),
        ("theta", "theta_rms_l2_error", "theta_linf_error", "#264653"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)
    for label, l2_field, linf_field, color in variables:
        axes[0].loglog(
            h_over_l, final[l2_field], marker="o", color=color, lw=1.5, label=label
        )
        axes[1].loglog(
            h_over_l, final[linf_field], marker="o", color=color, lw=1.5, label=label
        )
    for axis, anchor_field in zip(axes, ("Y_He_rms_l2_error", "Y_He_linf_error")):
        anchor_h = float(np.max(h_over_l))
        anchor_error = float(final.iloc[int(np.argmax(h_over_l))][anchor_field])
        reference_line = anchor_error * (h_over_l / anchor_h) ** 4
        axis.loglog(h_over_l, reference_line, color="#111111", ls="--", lw=1.2, label="4th order")
        axis.set_xlabel(r"Normalized mesh size $h/L$")
        axis.set_ylabel("Error")
        axis.invert_xaxis()
        axis.legend(frameon=False, ncol=2, fontsize=8.5)
    axes[0].set_title("RMS L2 convergence")
    axes[1].set_title(r"$L_\infty$ convergence")
    figure.suptitle("Three-dimensional grid convergence", fontsize=15)
    save_figure(figure, path, dpi)


def plot_transport_fluxes(data: CaseData, path: Path, dpi: int) -> None:
    fine = data.reference[data.reference["level"] == "fine"]
    fields = (
        ("mu", r"Dynamic viscosity $\mu$"),
        ("kappa", r"Thermal conductivity $\kappa$"),
        ("D_He", r"Helium diffusivity $D_{He}$"),
        ("J_He_rhs_normal", r"Species diffusion term"),
        ("fourier_rhs_normal", r"Fourier term"),
        ("diffusion_enthalpy_rhs_normal", r"Diffusion-enthalpy term"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.4), constrained_layout=True)
    for axis, (field, label) in zip(axes.flat, fields):
        axis.plot(
            fine["phase"], fine[field], color="#111111", lw=2.0, label="1D reference (1024)"
        )
        for elements in (10, 20, 40):
            profile = data.profiles_final[elements]
            axis.plot(
                profile["phase"],
                profile[field],
                color=GRID_COLORS[elements],
                ls=GRID_STYLES[elements],
                lw=1.35,
                label=rf"3D ${elements}^3$",
            )
        add_interface_markers(axis)
        axis.set_title(label)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8.5)
    figure.suptitle(
        r"Transport properties and signed RHS flux terms (reported $+\nabla\cdot F_v$ convention)",
        fontsize=14,
    )
    save_figure(figure, path, dpi)


def positive_floor(values: np.ndarray, floor: float = 1.0e-18) -> np.ndarray:
    return np.maximum(np.abs(np.asarray(values, dtype=float)), floor)


def plot_histories(data: CaseData, path: Path, dpi: int) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), constrained_layout=True)
    for elements in (10, 20, 40):
        history = data.history[data.history["num_elements_x"] == elements].sort_values("time")
        time_us = np.asarray(history["time"], dtype=float) * 1.0e6
        color = GRID_COLORS[elements]
        label = rf"${elements}^3$"
        axes[0, 0].plot(
            time_us,
            np.asarray(history["integral_mixing_width"], dtype=float) * 1.0e6,
            color=color,
            lw=1.6,
            label=label,
        )
        axes[0, 1].plot(
            time_us,
            100.0 * np.asarray(history["closure_relative_linf"], dtype=float),
            color=color,
            lw=1.6,
            label=label,
        )
        axes[1, 0].semilogy(
            time_us,
            positive_floor(history["mass_air_relative_change"]),
            color=color,
            lw=1.5,
            label=label + " air",
        )
        axes[1, 0].semilogy(
            time_us,
            positive_floor(history["mass_helium_relative_change"]),
            color=color,
            ls="--",
            lw=1.3,
            label=label + " helium",
        )
        axes[1, 1].semilogy(
            time_us,
            positive_floor(history["energy_relative_change"]),
            color=color,
            lw=1.6,
            label=label,
        )
    axes[0, 0].set_ylabel(r"Integral mixing width [$\mu$m]")
    axes[0, 0].set_title("Integral mixing width")
    axes[0, 1].set_ylabel("Maximum relative closure [%]")
    axes[0, 1].set_title("Pressure-closure history")
    axes[1, 0].set_ylabel("Absolute relative mass change")
    axes[1, 0].set_title("Species-mass conservation")
    axes[1, 1].set_ylabel("Absolute relative energy change")
    axes[1, 1].set_title("Total-energy conservation")
    for axis in axes.flat:
        axis.set_xlabel(r"Time [$\mu$s]")
        axis.legend(frameon=False, fontsize=8.5)
    figure.suptitle("Three-dimensional mixing-layer histories", fontsize=15)
    save_figure(figure, path, dpi)


def pairwise_orders(errors: np.ndarray, mesh_sizes: np.ndarray) -> list[float]:
    result = []
    for index in range(1, len(errors)):
        result.append(
            float(
                math.log(errors[index - 1] / errors[index])
                / math.log(mesh_sizes[index - 1] / mesh_sizes[index])
            )
        )
    return result


def write_summary(data: CaseData, outputs: dict[str, Path], path: Path) -> None:
    final = data.history[data.history["sample"] == "Final"].sort_values("mesh_size", ascending=False)
    mesh_sizes = np.asarray(final["mesh_size"], dtype=float)
    variables = {
        "Y_He": ("Y_He_rms_l2_error", "Y_He_linf_error", "Y_He_reference_gap_rms_l2.1"),
        "density": ("rho_rms_l2_error", "rho_linf_error", "rho_reference_gap_rms_l2"),
        "u": ("u_rms_l2_error", "u_linf_error", "u_reference_gap_rms_l2"),
        "pressure": ("p_rms_l2_error", "p_linf_error", "p_reference_gap_rms_l2"),
        "temperature": ("T_rms_l2_error", "T_linf_error", "T_reference_gap_rms_l2"),
        "theta": ("theta_rms_l2_error", "theta_linf_error", "theta_reference_gap_rms_l2"),
    }
    convergence: dict[str, object] = {}
    for name, (l2_field, linf_field, gap_field) in variables.items():
        l2 = np.asarray(final[l2_field], dtype=float)
        linf = np.asarray(final[linf_field], dtype=float)
        convergence[name] = {
            "mesh_sizes": mesh_sizes.tolist(),
            "rms_l2": l2.tolist(),
            "rms_l2_orders": pairwise_orders(l2, mesh_sizes),
            "linf": linf.tolist(),
            "linf_orders": pairwise_orders(linf, mesh_sizes),
            "fine_reference_gap_rms_l2": float(final.iloc[-1][gap_field]),
        }
    payload = {
        "case": "air_helium_mixing_layer_mpi",
        "input_directory": str(data.input_dir),
        "data_directory": str(data.data_dir),
        "history_file": str(data.history_path),
        "reference_file": str(data.reference_path),
        "metadata": {
            "length_m": data.metadata.length,
            "end_time_s": data.metadata.end_time,
            "pressure_Pa": data.metadata.pressure,
            "temperature_K": data.metadata.temperature,
            "transport": data.metadata.transport,
            "direction": data.metadata.direction,
        },
        "convergence": convergence,
        "final_history_rows": final.replace({np.nan: None}).to_dict(orient="records"),
        "outputs": {name: str(output) for name, output in outputs.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plot_style()
    data = discover_case(args.input_dir.resolve())
    output_dir = args.output_dir.resolve()
    tag = "air_helium_mixing_layer_mpi_batch001"
    outputs = {
        "final_profiles": output_dir / f"{tag}_final_profiles.png",
        "interface_zoom": output_dir / f"{tag}_final_profiles_interface_zoom.png",
        "pressure_closure": output_dir / f"{tag}_pressure_closure.png",
        "reference_resolution": output_dir / f"{tag}_reference_resolution.png",
        "local_errors": output_dir / f"{tag}_local_errors.png",
        "convergence": output_dir / f"{tag}_convergence.png",
        "transport_fluxes": output_dir / f"{tag}_transport_fluxes.png",
        "histories": output_dir / f"{tag}_histories.png",
    }
    plot_final_profiles(data, outputs["final_profiles"], args.dpi)
    plot_interface_zoom(data, outputs["interface_zoom"], args.dpi)
    plot_pressure_closure(data, outputs["pressure_closure"], args.dpi)
    plot_reference_resolution(data, outputs["reference_resolution"], args.dpi)
    plot_local_errors(data, outputs["local_errors"], args.dpi)
    plot_convergence(data, outputs["convergence"], args.dpi)
    plot_transport_fluxes(data, outputs["transport_fluxes"], args.dpi)
    plot_histories(data, outputs["histories"], args.dpi)
    write_summary(data, outputs, output_dir / f"{tag}_analysis_summary.json")


if __name__ == "__main__":
    main()
