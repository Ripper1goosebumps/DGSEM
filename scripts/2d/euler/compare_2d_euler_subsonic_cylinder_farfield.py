from __future__ import annotations

import argparse
import os
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from plot_2d_euler_subsonic_cylinder_annulus_mpi import (
    PREFIX,
    SOLUTION_COLUMNS,
    SOLUTION_PATTERN,
    add_entropy_error,
    build_element_triangulation,
    contour_levels,
    crop_triangulation,
    finish_flow_axes,
    load_rank_files,
    read_metadata,
)


ENTROPY_NORMS_NAME = f"{PREFIX}_entropy_norms.csv"
FIELDS = [
    ("rho", "density", "density"),
    ("p", "pressure", "pressure"),
    ("mach", "Mach number", "mach"),
    ("entropy_error", "isentropic error", "entropy_error"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare legacy and characteristic farfield results for the MPI "
            "DGSEM subsonic-cylinder case."
        )
    )
    parser.add_argument("--legacy-dir", type=Path, required=True)
    parser.add_argument("--characteristic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--near-radius", type=float, default=3.0)
    parser.add_argument("--levels", type=int, default=41)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", default="viridis")
    return parser.parse_args()


def load_case(input_dir: Path) -> tuple[pd.Series, pd.DataFrame]:
    metadata = read_metadata(input_dir / f"{PREFIX}_metadata.csv")
    solution, files = load_rank_files(
        input_dir, SOLUTION_PATTERN, SOLUTION_COLUMNS, "solution"
    )
    expected_files = int(metadata["ranks"])
    if files != expected_files:
        raise RuntimeError(
            f"Found {files} solution files in {input_dir}; expected {expected_files}."
        )
    expected_rows = int(metadata["global_elements"]) * (
        int(metadata["degree"]) + 1
    ) ** 2
    if len(solution) != expected_rows:
        raise RuntimeError(
            f"Merged solution in {input_dir} has {len(solution)} rows; "
            f"expected {expected_rows}."
        )
    solution = solution.sort_values(["global_element", "node"]).reset_index(drop=True)
    add_entropy_error(solution, metadata)
    return metadata, solution


def validate_pair(
    legacy_metadata: pd.Series,
    characteristic_metadata: pd.Series,
    legacy_solution: pd.DataFrame,
    characteristic_solution: pd.DataFrame,
) -> None:
    exact_columns = [
        "ranks",
        "degree",
        "geometry_degree",
        "radial_elements",
        "angular_elements",
        "global_elements",
        "gamma",
        "mach_inf",
        "aoa_deg",
        "rho_inf",
        "p_inf",
        "u_inf",
        "cylinder_radius",
        "outer_radius",
        "cfl",
        "final_time",
        "surface_flux",
        "volume_flux",
        "integrator",
    ]
    for column in exact_columns:
        if legacy_metadata[column] != characteristic_metadata[column]:
            raise RuntimeError(
                f"A/B metadata differs in {column}: "
                f"{legacy_metadata[column]} != {characteristic_metadata[column]}."
            )

    for column in ["global_element", "node"]:
        if not np.array_equal(
            legacy_solution[column].to_numpy(),
            characteristic_solution[column].to_numpy(),
        ):
            raise RuntimeError(f"A/B solution ordering differs in {column}.")
    coordinate_difference = np.max(
        np.hypot(
            legacy_solution["x"].to_numpy()
            - characteristic_solution["x"].to_numpy(),
            legacy_solution["y"].to_numpy()
            - characteristic_solution["y"].to_numpy(),
        )
    )
    if coordinate_difference > 1.0e-12:
        raise RuntimeError(
            f"A/B meshes differ (maximum coordinate difference "
            f"{coordinate_difference:.6e})."
        )


def annulus_triangulation(
    triangulation: mtri.Triangulation, minimum_radius: float
) -> mtri.Triangulation:
    triangles = triangulation.triangles
    x = triangulation.x
    y = triangulation.y
    centroid_x = np.mean(x[triangles], axis=1)
    centroid_y = np.mean(y[triangles], axis=1)
    keep = np.hypot(centroid_x, centroid_y) >= minimum_radius
    if not np.any(keep):
        raise RuntimeError(
            f"No triangles remain outside radius {minimum_radius:.6g}."
        )
    return mtri.Triangulation(x, y, triangles[keep])


def comparison_plot(
    triangulation: mtri.Triangulation,
    legacy_values: np.ndarray,
    characteristic_values: np.ndarray,
    label: str,
    title: str,
    output: Path,
    cylinder_radius: float,
    plot_radius: float,
    levels: int,
    cmap: str,
    dpi: int,
) -> None:
    shared_levels = contour_levels(
        np.concatenate([legacy_values, characteristic_values]), levels
    )
    difference = characteristic_values - legacy_values
    difference_limit = float(np.max(np.abs(difference)))
    if difference_limit == 0.0:
        difference_limit = 1.0e-15
    difference_levels = np.linspace(-difference_limit, difference_limit, levels)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6), constrained_layout=True)
    shared_artist = None
    for axis, values, panel_title in [
        (axes[0], legacy_values, "legacy"),
        (axes[1], characteristic_values, "characteristic"),
    ]:
        shared_artist = axis.tricontourf(
            triangulation,
            values,
            levels=shared_levels,
            cmap=cmap,
            extend="both",
        )
        finish_flow_axes(axis, cylinder_radius, plot_radius)
        axis.set_title(panel_title)

    difference_artist = axes[2].tricontourf(
        triangulation,
        difference,
        levels=difference_levels,
        cmap="coolwarm",
        extend="both",
    )
    finish_flow_axes(axes[2], cylinder_radius, plot_radius)
    axes[2].set_title("characteristic - legacy")
    fig.suptitle(title)
    fig.colorbar(shared_artist, ax=axes[:2], shrink=0.82, label=label)
    fig.colorbar(difference_artist, ax=axes[2], shrink=0.82, label=f"delta {label}")
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def farfield_entropy_metrics(
    solution: pd.DataFrame, metadata: pd.Series
) -> dict[str, float]:
    x = solution["x"].to_numpy(dtype=float)
    y = solution["y"].to_numpy(dtype=float)
    radius = np.hypot(x, y)
    outer_radius = float(metadata["outer_radius"])
    tolerance = 1.0e-10 * max(1.0, outer_radius)
    farfield = np.abs(radius - outer_radius) <= tolerance
    angle = np.radians(float(metadata["aoa_deg"]))
    velocity_inf = float(metadata["u_inf"]) * np.array(
        [np.cos(angle), np.sin(angle)]
    )
    normal_velocity_inf = velocity_inf[0] * x / radius + velocity_inf[1] * y / radius
    entropy_error = solution["entropy_error"].to_numpy(dtype=float)

    metrics: dict[str, float] = {}
    for region_name, mask in [
        ("inflow", farfield & (normal_velocity_inf < 0.0)),
        ("outflow", farfield & (normal_velocity_inf >= 0.0)),
    ]:
        values = entropy_error[mask]
        if values.size == 0:
            raise RuntimeError(f"No farfield {region_name} nodes found.")
        metrics[f"farfield_{region_name}_mean_abs"] = float(np.mean(np.abs(values)))
        metrics[f"farfield_{region_name}_rms"] = float(
            np.sqrt(np.mean(values * values))
        )
        metrics[f"farfield_{region_name}_linf"] = float(np.max(np.abs(values)))
    return metrics


def print_entropy_comparison(
    legacy_dir: Path,
    characteristic_dir: Path,
    legacy_solution: pd.DataFrame,
    characteristic_solution: pd.DataFrame,
    legacy_metadata: pd.Series,
    characteristic_metadata: pd.Series,
) -> None:
    legacy_norms = pd.read_csv(legacy_dir / ENTROPY_NORMS_NAME).iloc[0]
    characteristic_norms = pd.read_csv(
        characteristic_dir / ENTROPY_NORMS_NAME
    ).iloc[0]
    legacy_farfield = farfield_entropy_metrics(legacy_solution, legacy_metadata)
    characteristic_farfield = farfield_entropy_metrics(
        characteristic_solution, characteristic_metadata
    )

    metrics = [
        "cell_mean_l1_error",
        "cell_rms_l2_error",
        "cell_linf_error",
        "area_mean_l1_error",
        "area_rms_l2_error",
        "area_linf_error",
    ]
    print("metric,legacy,characteristic,characteristic_over_legacy,reduction_percent")
    for metric in metrics:
        legacy_value = float(legacy_norms[metric])
        characteristic_value = float(characteristic_norms[metric])
        ratio = characteristic_value / legacy_value
        print(
            f"{metric},{legacy_value:.15e},{characteristic_value:.15e},"
            f"{ratio:.15e},{100.0 * (1.0 - ratio):.9f}"
        )
    for metric in legacy_farfield:
        legacy_value = legacy_farfield[metric]
        characteristic_value = characteristic_farfield[metric]
        ratio = characteristic_value / legacy_value
        print(
            f"{metric},{legacy_value:.15e},{characteristic_value:.15e},"
            f"{ratio:.15e},{100.0 * (1.0 - ratio):.9f}"
        )


def print_field_difference_metrics(
    legacy_solution: pd.DataFrame,
    characteristic_solution: pd.DataFrame,
    near_radius: float,
    outer_quarter_start: float,
) -> None:
    radius = np.hypot(
        legacy_solution["x"].to_numpy(dtype=float),
        legacy_solution["y"].to_numpy(dtype=float),
    )
    regions = [
        ("full", np.ones(radius.shape, dtype=bool)),
        ("near", radius <= near_radius),
        ("outer_quarter", radius >= outer_quarter_start),
    ]
    print("field_difference,region,mean_abs,rms,linf")
    for field, _, _ in FIELDS:
        difference = (
            characteristic_solution[field].to_numpy(dtype=float)
            - legacy_solution[field].to_numpy(dtype=float)
        )
        for region_name, mask in regions:
            values = difference[mask]
            print(
                f"{field},{region_name},{np.mean(np.abs(values)):.15e},"
                f"{np.sqrt(np.mean(values * values)):.15e},"
                f"{np.max(np.abs(values)):.15e}"
            )


def main() -> None:
    args = parse_args()
    legacy_dir = args.legacy_dir.expanduser().resolve()
    characteristic_dir = args.characteristic_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else characteristic_dir / "comparison_legacy_vs_characteristic"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    legacy_metadata, legacy_solution = load_case(legacy_dir)
    characteristic_metadata, characteristic_solution = load_case(
        characteristic_dir
    )
    validate_pair(
        legacy_metadata,
        characteristic_metadata,
        legacy_solution,
        characteristic_solution,
    )

    degree = int(legacy_metadata["degree"])
    cylinder_radius = float(legacy_metadata["cylinder_radius"])
    outer_radius = float(legacy_metadata["outer_radius"])
    radial_elements = int(legacy_metadata["radial_elements"])
    outer_quarter_start = cylinder_radius * (
        outer_radius / cylinder_radius
    ) ** ((radial_elements * 3 // 4) / radial_elements)

    triangulation = build_element_triangulation(legacy_solution, degree)
    near_triangulation = crop_triangulation(
        triangulation, args.near_radius * np.sqrt(2.0) * 1.05
    )
    outer_triangulation = annulus_triangulation(
        triangulation, outer_quarter_start
    )
    case_label = (
        f"N={degree}, {int(legacy_metadata['radial_elements'])}x"
        f"{int(legacy_metadata['angular_elements'])}, "
        f"Ma={float(legacy_metadata['mach_inf']):g}, "
        f"t={float(legacy_metadata['final_time']):g}"
    )

    outputs: list[Path] = []
    for field, label, suffix in FIELDS:
        legacy_values = legacy_solution[field].to_numpy(dtype=float)
        characteristic_values = characteristic_solution[field].to_numpy(dtype=float)
        full_output = output_dir / f"{PREFIX}_{suffix}_ab_full_domain.png"
        comparison_plot(
            triangulation,
            legacy_values,
            characteristic_values,
            label,
            f"Subsonic cylinder {label}: {case_label}",
            full_output,
            cylinder_radius,
            outer_radius,
            args.levels,
            args.cmap,
            args.dpi,
        )
        outputs.append(full_output)

        near_output = output_dir / f"{PREFIX}_{suffix}_ab_near_field.png"
        comparison_plot(
            near_triangulation,
            legacy_values,
            characteristic_values,
            label,
            f"Subsonic cylinder near-field {label}: {case_label}",
            near_output,
            cylinder_radius,
            args.near_radius,
            args.levels,
            args.cmap,
            args.dpi,
        )
        outputs.append(near_output)

    outer_entropy_output = (
        output_dir / f"{PREFIX}_entropy_error_ab_outer_quarter.png"
    )
    comparison_plot(
        outer_triangulation,
        legacy_solution["entropy_error"].to_numpy(dtype=float),
        characteristic_solution["entropy_error"].to_numpy(dtype=float),
        "isentropic error",
        f"Outer-quarter isentropic error (r >= {outer_quarter_start:.3f}): "
        f"{case_label}",
        outer_entropy_output,
        cylinder_radius,
        outer_radius,
        args.levels,
        args.cmap,
        args.dpi,
    )
    outputs.append(outer_entropy_output)

    print_entropy_comparison(
        legacy_dir,
        characteristic_dir,
        legacy_solution,
        characteristic_solution,
        legacy_metadata,
        characteristic_metadata,
    )
    print_field_difference_metrics(
        legacy_solution,
        characteristic_solution,
        args.near_radius,
        outer_quarter_start,
    )
    print(f"outer_quarter_start={outer_quarter_start:.15g}")
    for output in outputs:
        print(f"wrote={output}")


if __name__ == "__main__":
    main()
