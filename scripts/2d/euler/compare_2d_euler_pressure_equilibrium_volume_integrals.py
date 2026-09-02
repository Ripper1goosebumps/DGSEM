#!/usr/bin/env python3
"""Compare standard and flux-differencing helium-bubble runs at equal times."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


PLOTTER = Path(__file__).with_name(
    "plot_2d_euler_pressure_equilibrium_helium_bubble_amr_mpi.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-dir", required=True, type=Path)
    parser.add_argument("--flux-differencing-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--times-us", help="Optional comma-separated snapshot times in us."
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_plotter() -> ModuleType:
    specification = importlib.util.spec_from_file_location(
        "pressure_equilibrium_plotter", PLOTTER
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Unable to import plotting helpers from {PLOTTER}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def validate_pair(standard: object, flux_differencing: object) -> None:
    if standard.time_us != flux_differencing.time_us:
        raise RuntimeError("Internal error: snapshot times are not paired.")
    keys = ("degree", "root_mesh", "interface", "helium", "shock_mach")
    disagreements = [
        key
        for key in keys
        if standard.metadata[key] != flux_differencing.metadata[key]
    ]
    if disagreements:
        raise ValueError(
            f"Runs differ at {standard.time_us} us in: "
            + ", ".join(disagreements)
        )
    standard_form = str(standard.metadata["volume_integral"])
    flux_form = str(flux_differencing.metadata["volume_integral"])
    if not standard_form.startswith("standard"):
        raise ValueError(
            f"Expected a standard run, found volume_integral={standard_form!r}."
        )
    if flux_form != "flux-differencing":
        raise ValueError(
            "Expected a flux-differencing run, found "
            f"volume_integral={flux_form!r}."
        )


def paired_snapshots(
    plotter: ModuleType,
    standard_dir: Path,
    flux_dir: Path,
    requested: set[int] | None,
) -> list[tuple[object, object]]:
    standard = {
        item.time_us: item
        for item in plotter.discover_snapshots(standard_dir, requested)
    }
    flux = {
        item.time_us: item
        for item in plotter.discover_snapshots(flux_dir, requested)
    }
    if standard.keys() != flux.keys():
        only_standard = sorted(standard.keys() - flux.keys())
        only_flux = sorted(flux.keys() - standard.keys())
        raise ValueError(
            "Snapshot times must match exactly; "
            f"standard-only={only_standard}, flux-differencing-only={only_flux}."
        )
    result = [(standard[time], flux[time]) for time in sorted(standard)]
    for pair in result:
        validate_pair(*pair)
    return result


def metric(summary: dict[str, object], path: str) -> float:
    value: object = summary
    for key in path.split("."):
        value = value[key]  # type: ignore[index]
    if value is None:
        return math.nan
    return float(value)


METRICS = {
    "peak_abs_vorticity_per_s": "flow_structure.peak_abs_vorticity_per_s",
    "absolute_circulation_m2_s": "flow_structure.absolute_circulation_m2_s",
    "enstrophy_m2_s2": "flow_structure.enstrophy_m2_s2",
    "mixing_area_m2": "flow_structure.mixing_area_m2_Y_0p01_to_0p99",
    "peak_density_gradient_kg_m4": "flow_structure.peak_density_gradient_kg_m4",
    "pressure_mismatch_max_pa": "pressure_equilibrium.max_abs_mismatch_pa",
    "pressure_mismatch_rms_pa": "pressure_equilibrium.rms_mismatch_pa",
    "global_leaves": "global_leaves",
    "global_mortars": "global_mortars",
    "hg_active_leaf_fraction": "amr.hg_active_leaf_fraction",
    "hg_mean_active_alpha": "amr.hg_mean_active_alpha",
    "hllc_fallback_count": "hllc_fallback_count",
}


def comparison_rows(
    summaries: list[tuple[dict[str, object], dict[str, object]]]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for standard, flux in summaries:
        row: dict[str, object] = {"time_us": int(standard["time_us"])}
        for name, path in METRICS.items():
            standard_value = metric(standard, path)
            flux_value = metric(flux, path)
            row[f"standard_{name}"] = standard_value
            row[f"flux_differencing_{name}"] = flux_value
            row[f"difference_{name}"] = flux_value - standard_value
            row[f"ratio_{name}"] = (
                flux_value / standard_value
                if np.isfinite(standard_value) and standard_value != 0.0
                else math.nan
            )
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, object]], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_histories(
    summaries: list[tuple[dict[str, object], dict[str, object]]],
    output: Path,
    dpi: int,
) -> None:
    times = np.asarray([pair[0]["time_us"] for pair in summaries], dtype=float)
    panels = (
        ("flow_structure.peak_abs_vorticity_per_s", r"max $|\omega_z|$ (1/s)"),
        ("flow_structure.absolute_circulation_m2_s", r"$\int|\omega_z|dA$ (m$^2$/s)"),
        ("flow_structure.enstrophy_m2_s2", r"$\frac{1}{2}\int\omega_z^2dA$ (m$^2$/s$^2$)"),
        ("flow_structure.mixing_area_m2_Y_0p01_to_0p99", r"area with $0.01<Y_{He}<0.99$ (m$^2$)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)
    for ax, (path, label) in zip(axes.ravel(), panels):
        standard = [metric(pair[0], path) for pair in summaries]
        flux = [metric(pair[1], path) for pair in summaries]
        ax.plot(times, standard, "o-", label="standard")
        ax.plot(times, flux, "s-", label="flux-differencing")
        ax.set_xlabel(r"time ($\mu$s)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Pressure-equilibrium volume-integral A/B: flow structures")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_numerical_histories(
    summaries: list[tuple[dict[str, object], dict[str, object]]],
    output: Path,
    dpi: int,
) -> None:
    times = np.asarray([pair[0]["time_us"] for pair in summaries], dtype=float)
    panels = (
        ("pressure_equilibrium.max_abs_mismatch_pa", "max pressure mismatch (Pa)"),
        ("global_leaves", "global AMR leaves"),
        ("amr.hg_active_leaf_fraction", "HG-active leaf fraction"),
        ("hllc_fallback_count", "cumulative HLLC fallbacks"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)
    for ax, (path, label) in zip(axes.ravel(), panels):
        standard = [metric(pair[0], path) for pair in summaries]
        flux = [metric(pair[1], path) for pair in summaries]
        ax.plot(times, standard, "o-", label="standard")
        ax.plot(times, flux, "s-", label="flux-differencing")
        ax.set_xlabel(r"time ($\mu$s)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Pressure-equilibrium volume-integral A/B: numerical diagnostics")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_density_gradient_pair(
    plotter: ModuleType,
    standard_geometry: object,
    flux_geometry: object,
    bounds: tuple[float, float, float, float],
    time_us: int,
    output: Path,
    dpi: int,
) -> None:
    standard_gradient = standard_geometry.subcell_values["density_gradient"]
    flux_gradient = flux_geometry.subcell_values["density_gradient"]
    combined = np.concatenate((standard_gradient, flux_gradient))
    scale = plotter.robust_positive_limit(combined, 99.5)
    standard_value = 1.0 + 0.5 * np.clip(standard_gradient / scale, 0.0, 1.0)
    flux_value = 1.0 + 0.5 * np.clip(flux_gradient / scale, 0.0, 1.0)
    levels = np.linspace(1.0, 1.5, 51)
    cmap = plt.get_cmap("Greys", 50)
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.5), constrained_layout=True)
    artist = None
    for ax, geometry, values, title in (
        (axes[0], standard_geometry, standard_value, "standard"),
        (axes[1], flux_geometry, flux_value, "flux-differencing"),
    ):
        artist = plotter.add_collection(
            ax, geometry.subcells, values, cmap=cmap, norm=norm
        )
        plotter.configure_domain(ax, bounds, title)
    assert artist is not None
    colorbar = fig.colorbar(
        artist, ax=axes, label=r"$1+0.5|\nabla\rho|/|\nabla\rho|_{99.5\%}$",
        pad=0.015, shrink=0.92
    )
    colorbar.set_ticks(np.linspace(1.0, 1.5, 6))
    fig.suptitle(f"Matched 50-level density-gradient diagnostic, t={time_us} us")
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    plotter = load_plotter()
    plotter.configure_style()
    standard_dir = args.standard_dir.expanduser().resolve()
    flux_dir = args.flux_differencing_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = paired_snapshots(
        plotter,
        standard_dir,
        flux_dir,
        plotter.parse_times(args.times_us),
    )

    summaries: list[tuple[dict[str, object], dict[str, object]]] = []
    density_gradient_images: list[str] = []
    for standard_snapshot, flux_snapshot in pairs:
        standard_data = plotter.load_snapshot(standard_snapshot)
        flux_data = plotter.load_snapshot(flux_snapshot)
        degree = int(standard_snapshot.metadata["degree"])
        standard_geometry = plotter.build_geometry(standard_data, degree)
        flux_geometry = plotter.build_geometry(flux_data, degree)
        standard_summary = plotter.snapshot_summary(
            standard_snapshot, standard_data, standard_geometry
        )
        flux_summary = plotter.snapshot_summary(
            flux_snapshot, flux_data, flux_geometry
        )
        summaries.append((standard_summary, flux_summary))
        bounds = (
            min(float(standard_data.x_m.min()), float(flux_data.x_m.min())),
            max(float(standard_data.x_m.max()), float(flux_data.x_m.max())),
            min(float(standard_data.y_m.min()), float(flux_data.y_m.min())),
            max(float(standard_data.y_m.max()), float(flux_data.y_m.max())),
        )
        image = output_dir / (
            f"pressure_equilibrium_volume_integral_comparison_"
            f"t{standard_snapshot.time_us:06d}us_density_gradient.png"
        )
        plot_density_gradient_pair(
            plotter,
            standard_geometry,
            flux_geometry,
            bounds,
            standard_snapshot.time_us,
            image,
            args.dpi,
        )
        density_gradient_images.append(str(image))
        print(f"Compared matched snapshot t={standard_snapshot.time_us} us.")

    rows = comparison_rows(summaries)
    csv_output = output_dir / "pressure_equilibrium_volume_integral_comparison.csv"
    json_output = output_dir / "pressure_equilibrium_volume_integral_comparison.json"
    flow_plot = output_dir / "pressure_equilibrium_volume_integral_flow_metrics.png"
    numerical_plot = output_dir / "pressure_equilibrium_volume_integral_numerical_metrics.png"
    write_csv(rows, csv_output)
    plot_metric_histories(summaries, flow_plot, args.dpi)
    plot_numerical_histories(summaries, numerical_plot, args.dpi)
    payload = {
        "standard_directory": str(standard_dir),
        "flux_differencing_directory": str(flux_dir),
        "matched_times_us": [int(pair[0]["time_us"]) for pair in summaries],
        "standard_summaries": [pair[0] for pair in summaries],
        "flux_differencing_summaries": [pair[1] for pair in summaries],
        "comparison_csv": str(csv_output),
        "flow_metrics_plot": str(flow_plot),
        "numerical_metrics_plot": str(numerical_plot),
        "density_gradient_images": density_gradient_images,
    }
    json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {csv_output}")
    print(f"Wrote {json_output}")


if __name__ == "__main__":
    main()
