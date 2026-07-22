from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_2d_euler_subsonic_cylinder_entropy as entropy


@dataclass
class RegionalEntropyResult:
    input_directory: str
    time: float
    ranks: int
    degree: int
    radial_elements: int
    angular_elements: int
    resolution_scale: float
    run_mode: str
    stop_reason: str
    reached_residual_tolerance: bool
    density_residual_ratio: float
    region: str
    region_description: str
    excluded_cylinder_layers: int
    excluded_farfield_layers: int
    region_inner_radius: float
    region_outer_radius: float
    region_elements: int
    region_area: float
    weighted_l1_error: float
    weighted_l2_error: float
    weighted_linf_error: float
    weighted_l1_order: float = math.nan
    weighted_l2_order: float = math.nan
    weighted_linf_order: float = math.nan


def logarithmic_radius(
    radial_index: int, radial_elements: int, inner_radius: float, outer_radius: float
) -> float:
    fraction = radial_index / radial_elements
    return inner_radius * math.exp(fraction * math.log(outer_radius / inner_radius))


def postprocessed_entropy_and_weights(
    input_dir: Path, metadata: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    degree = int(metadata["degree"])
    nodes_1d = degree + 1
    nodes_per_element = nodes_1d * nodes_1d
    global_elements = int(metadata["global_elements"])
    solution = entropy.load_solution(input_dir, metadata)
    expected_rows = global_elements * nodes_per_element
    if len(solution) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(solution)} rows; expected {expected_rows}."
        )

    ordered = solution.sort_values(["global_element", "node"]).reset_index(drop=True)
    expected_elements = np.repeat(np.arange(global_elements), nodes_per_element)
    if not np.array_equal(
        ordered["global_element"].to_numpy(dtype=int), expected_elements
    ):
        raise RuntimeError("Solution global element numbering is incomplete or duplicated.")
    expected_nodes = np.tile(np.arange(nodes_per_element), global_elements)
    if not np.array_equal(ordered["node"].to_numpy(dtype=int), expected_nodes):
        raise RuntimeError("Solution node numbering is incomplete or duplicated.")

    postprocessing_degree = 2 * degree + 3
    interpolation, derivative, post_weights = entropy.interpolation_matrices(
        degree, postprocessing_degree
    )

    x = entropy.reshape_element_field(ordered, "x", nodes_1d)
    y = entropy.reshape_element_field(ordered, "y", nodes_1d)
    x_r = entropy.tensor_transform(x, interpolation, derivative)
    x_s = entropy.tensor_transform(x, derivative, interpolation)
    y_r = entropy.tensor_transform(y, interpolation, derivative)
    y_s = entropy.tensor_transform(y, derivative, interpolation)
    jacobian = x_r * y_s - x_s * y_r
    if not np.all(np.isfinite(jacobian)) or np.any(jacobian <= 0.0):
        raise RuntimeError(
            f"Postprocessed geometry has non-positive J (min={np.nanmin(jacobian)})."
        )

    rho = entropy.reshape_element_field(ordered, "rho", nodes_1d)
    velocity_x = entropy.reshape_element_field(ordered, "u", nodes_1d)
    velocity_y = entropy.reshape_element_field(ordered, "v", nodes_1d)
    total_energy = entropy.reshape_element_field(ordered, "total_energy", nodes_1d)
    density = entropy.tensor_transform(rho, interpolation, interpolation)
    momentum_x = entropy.tensor_transform(
        rho * velocity_x, interpolation, interpolation
    )
    momentum_y = entropy.tensor_transform(
        rho * velocity_y, interpolation, interpolation
    )
    energy = entropy.tensor_transform(total_energy, interpolation, interpolation)

    gamma = float(metadata["gamma"])
    density_inf = float(metadata["rho_inf"])
    pressure_inf = float(metadata["p_inf"])
    pressure = (gamma - 1.0) * (
        energy
        - 0.5 * (momentum_x * momentum_x + momentum_y * momentum_y) / density
    )
    if (
        not np.all(np.isfinite(density))
        or not np.all(np.isfinite(pressure))
        or np.any(density <= 0.0)
        or np.any(pressure <= 0.0)
    ):
        raise RuntimeError("Postprocessed solution contains non-positive rho or p.")

    # expm1(log(.)) avoids cancellation when the isentropic error is small.
    log_entropy_ratio = np.log(pressure / pressure_inf) - gamma * np.log(
        density / density_inf
    )
    entropy_error = np.expm1(log_entropy_ratio)
    tensor_weights = np.outer(post_weights, post_weights)
    physical_weights = jacobian * tensor_weights[np.newaxis, :, :]
    return entropy_error, physical_weights


def region_norms(
    entropy_error: np.ndarray, physical_weights: np.ndarray, element_mask: np.ndarray
) -> tuple[float, float, float, float]:
    selected_error = entropy_error[element_mask]
    selected_weights = physical_weights[element_mask]
    area = float(np.sum(selected_weights))
    if area <= 0.0:
        raise RuntimeError("Regional entropy norm received an empty or invalid region.")
    l1_error = float(np.sum(selected_weights * np.abs(selected_error)) / area)
    l2_error = float(
        np.sqrt(np.sum(selected_weights * selected_error * selected_error) / area)
    )
    linf_error = float(np.max(np.abs(selected_error)))
    return area, l1_error, l2_error, linf_error


def analyze_run(
    input_dir: Path, coarsest_radial_elements: int, allow_incomplete: bool
) -> list[RegionalEntropyResult]:
    input_dir = input_dir.expanduser().resolve()
    metadata = entropy.read_single_row_csv(
        input_dir / entropy.METADATA_NAME, "metadata"
    )
    radial_elements = int(metadata["radial_elements"])
    angular_elements = int(metadata["angular_elements"])
    if radial_elements % coarsest_radial_elements != 0:
        raise RuntimeError(
            f"nr={radial_elements} is not divisible by the coarsest nr="
            f"{coarsest_radial_elements}; fixed radial bands cannot be aligned."
        )
    run_mode = str(metadata.get("mode", "unknown"))
    reached_tolerance = bool(
        int(metadata.get("reached_residual_tolerance", 0))
    )
    if run_mode == "steady" and not reached_tolerance and not allow_incomplete:
        raise RuntimeError(
            f"Steady run did not reach its residual tolerance: {input_dir}. "
            "Use --allow-incomplete only for a provisional regional analysis."
        )

    entropy_error, physical_weights = postprocessed_entropy_and_weights(
        input_dir, metadata
    )
    global_elements = radial_elements * angular_elements
    if entropy_error.shape[0] != global_elements:
        raise RuntimeError("Regional analysis found an unexpected element count.")
    radial_index = np.arange(global_elements) // angular_elements
    excluded_layers = radial_elements // coarsest_radial_elements
    inner_radius = float(metadata["cylinder_radius"])
    outer_radius = float(metadata["outer_radius"])
    inner_cutoff = logarithmic_radius(
        excluded_layers, radial_elements, inner_radius, outer_radius
    )
    outer_cutoff = logarithmic_radius(
        radial_elements - excluded_layers,
        radial_elements,
        inner_radius,
        outer_radius,
    )

    regions = [
        (
            "full_domain",
            "Full annulus",
            np.ones(global_elements, dtype=bool),
            0,
            0,
            inner_radius,
            outer_radius,
        ),
        (
            "exclude_cylinder_band",
            "Exclude fixed cylinder-adjacent radial band",
            radial_index >= excluded_layers,
            excluded_layers,
            0,
            inner_cutoff,
            outer_radius,
        ),
        (
            "exclude_farfield_band",
            "Exclude fixed farfield-adjacent radial band",
            radial_index < radial_elements - excluded_layers,
            0,
            excluded_layers,
            inner_radius,
            outer_cutoff,
        ),
        (
            "interior_only",
            "Exclude both fixed boundary-adjacent radial bands",
            (radial_index >= excluded_layers)
            & (radial_index < radial_elements - excluded_layers),
            excluded_layers,
            excluded_layers,
            inner_cutoff,
            outer_cutoff,
        ),
    ]

    results: list[RegionalEntropyResult] = []
    for (
        region,
        description,
        mask,
        excluded_cylinder_layers,
        excluded_farfield_layers,
        region_inner_radius,
        region_outer_radius,
    ) in regions:
        area, l1_error, l2_error, linf_error = region_norms(
            entropy_error, physical_weights, mask
        )
        results.append(
            RegionalEntropyResult(
                input_directory=str(input_dir),
                time=float(metadata["final_time"]),
                ranks=int(metadata["ranks"]),
                degree=int(metadata["degree"]),
                radial_elements=radial_elements,
                angular_elements=angular_elements,
                resolution_scale=math.sqrt(radial_elements * angular_elements),
                run_mode=run_mode,
                stop_reason=str(metadata.get("stop_reason", "unknown")),
                reached_residual_tolerance=reached_tolerance,
                density_residual_ratio=float(
                    metadata.get("density_residual_ratio", math.nan)
                ),
                region=region,
                region_description=description,
                excluded_cylinder_layers=excluded_cylinder_layers,
                excluded_farfield_layers=excluded_farfield_layers,
                region_inner_radius=region_inner_radius,
                region_outer_radius=region_outer_radius,
                region_elements=int(np.count_nonzero(mask)),
                region_area=area,
                weighted_l1_error=l1_error,
                weighted_l2_error=l2_error,
                weighted_linf_error=linf_error,
            )
        )
    return results


def observed_order(
    previous_error: float,
    current_error: float,
    previous_resolution: float,
    current_resolution: float,
) -> float:
    return math.log(previous_error / current_error) / math.log(
        current_resolution / previous_resolution
    )


def add_orders(results: list[RegionalEntropyResult]) -> None:
    regions = sorted({result.region for result in results})
    for region in regions:
        region_results = sorted(
            (result for result in results if result.region == region),
            key=lambda result: result.resolution_scale,
        )
        for previous, current in zip(region_results, region_results[1:]):
            current.weighted_l1_order = observed_order(
                previous.weighted_l1_error,
                current.weighted_l1_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.weighted_l2_order = observed_order(
                previous.weighted_l2_error,
                current.weighted_l2_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.weighted_linf_order = observed_order(
                previous.weighted_linf_error,
                current.weighted_linf_error,
                previous.resolution_scale,
                current.resolution_scale,
            )


def format_order(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute DG quadrature-weighted isentropic error norms on fixed "
            "full, boundary-excluded, and interior annular regions."
        )
    )
    parser.add_argument("input_dirs", metavar="RUN_DIR", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Include steady runs that did not reach their residual tolerance.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_rows = [
        entropy.read_single_row_csv(
            path.expanduser().resolve() / entropy.METADATA_NAME, "metadata"
        )
        for path in args.input_dirs
    ]
    coarsest_radial_elements = min(
        int(metadata["radial_elements"]) for metadata in metadata_rows
    )
    results = [
        result
        for path in args.input_dirs
        for result in analyze_run(
            path, coarsest_radial_elements, args.allow_incomplete
        )
    ]
    add_orders(results)
    results.sort(key=lambda result: (result.region, result.resolution_scale))

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(result) for result in results]).to_csv(output, index=False)

    for region in [
        "full_domain",
        "exclude_cylinder_band",
        "exclude_farfield_band",
        "interior_only",
    ]:
        print(region)
        print(
            "  nr x ntheta       weighted L1  order       weighted L2  order"
            "     weighted Linf  order"
        )
        for result in (item for item in results if item.region == region):
            print(
                f"  {result.radial_elements:4d} x {result.angular_elements:<6d}"
                f"  {result.weighted_l1_error:11.4e}"
                f"  {format_order(result.weighted_l1_order):>5s}"
                f"  {result.weighted_l2_error:11.4e}"
                f"  {format_order(result.weighted_l2_order):>5s}"
                f"  {result.weighted_linf_error:13.4e}"
                f"  {format_order(result.weighted_linf_order):>5s}"
            )
        print()
    print(f"wrote={output}")


if __name__ == "__main__":
    main()
