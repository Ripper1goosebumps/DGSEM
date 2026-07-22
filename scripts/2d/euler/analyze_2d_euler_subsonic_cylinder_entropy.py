from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre, legvander


PREFIX = "dgsem2d_euler_subsonic_cylinder_annulus_mpi"
METADATA_NAME = f"{PREFIX}_metadata.csv"
ENTROPY_NORMS_NAME = f"{PREFIX}_entropy_norms.csv"
SOLUTION_PATTERN = f"{PREFIX}_solution_rank*.csv"
REQUIRED_SOLUTION_COLUMNS = {
    "time",
    "rank",
    "global_element",
    "node",
    "x",
    "y",
    "rho",
    "u",
    "v",
    "p",
    "total_energy",
}


@dataclass
class EntropyResult:
    input_directory: str
    source: str
    time: float
    ranks: int
    degree: int
    postprocessing_degree: int
    radial_elements: int
    angular_elements: int
    global_elements: int
    resolution_scale: float
    entropy_inf: float
    domain_area: float
    run_mode: str
    stop_reason: str
    reached_residual_tolerance: bool
    density_residual_ratio: float
    cell_mean_l1_error: float
    cell_rms_l2_error: float
    cell_linf_error: float
    area_mean_l1_error: float
    area_rms_l2_error: float
    area_linf_error: float
    raw_cell_mean_l1_error: float
    raw_cell_rms_l2_error: float
    raw_cell_linf_error: float
    cell_l1_order: float = math.nan
    cell_l2_order: float = math.nan
    cell_linf_order: float = math.nan
    area_l1_order: float = math.nan
    area_l2_order: float = math.nan
    area_linf_order: float = math.nan


def read_single_row_csv(path: Path, label: str) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise RuntimeError(f"{label} must contain exactly one data row: {path}")
    return frame.iloc[0]


def gll_nodes_weights(degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree < 1:
        raise ValueError("GLL construction requires degree >= 1.")
    polynomial = Legendre.basis(degree)
    interior = polynomial.deriv().roots()
    nodes = np.concatenate(([-1.0], np.sort(interior), [1.0]))
    values = polynomial(nodes)
    weights = 2.0 / (degree * (degree + 1) * values * values)
    return nodes, weights


def interpolation_matrices(
    solution_degree: int, postprocessing_degree: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_nodes, _ = gll_nodes_weights(solution_degree)
    post_nodes, post_weights = gll_nodes_weights(postprocessing_degree)
    source_vandermonde = legvander(source_nodes, solution_degree)
    inverse_source_vandermonde = np.linalg.inv(source_vandermonde)
    post_vandermonde = legvander(post_nodes, solution_degree)
    post_vandermonde_derivative = np.column_stack(
        [Legendre.basis(mode).deriv()(post_nodes) for mode in range(solution_degree + 1)]
    )
    interpolation = post_vandermonde @ inverse_source_vandermonde
    derivative = post_vandermonde_derivative @ inverse_source_vandermonde
    return interpolation, derivative, post_weights


def tensor_transform(
    values: np.ndarray, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    return np.einsum("ai,eij,bj->eab", left, values, right, optimize=True)


def load_solution(input_dir: Path, metadata: pd.Series) -> pd.DataFrame:
    paths = sorted(input_dir.glob(SOLUTION_PATTERN))
    if not paths:
        raise FileNotFoundError(
            f"No solution files matching {SOLUTION_PATTERN!r} in {input_dir}"
        )
    expected_ranks = int(metadata["ranks"])
    if len(paths) != expected_ranks:
        raise RuntimeError(
            f"Found {len(paths)} solution files in {input_dir}; "
            f"metadata expects {expected_ranks}."
        )

    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        missing = REQUIRED_SOLUTION_COLUMNS.difference(frame.columns)
        if missing:
            raise RuntimeError(
                f"{path} is missing columns: {', '.join(sorted(missing))}"
            )
        frames.append(frame[list(sorted(REQUIRED_SOLUTION_COLUMNS))])
    solution = pd.concat(frames, ignore_index=True)
    if solution.empty:
        raise RuntimeError(f"Merged solution is empty: {input_dir}")
    return solution


def reshape_element_field(
    ordered: pd.DataFrame, column: str, nodes_1d: int
) -> np.ndarray:
    return ordered[column].to_numpy(dtype=float).reshape(-1, nodes_1d, nodes_1d)


def compute_from_solution_csv(input_dir: Path, metadata: pd.Series) -> EntropyResult:
    degree = int(metadata["degree"])
    if degree < 1:
        raise RuntimeError("Cylinder entropy postprocessing requires degree >= 1.")
    nodes_1d = degree + 1
    nodes_per_element = nodes_1d * nodes_1d
    global_elements = int(metadata["global_elements"])
    solution = load_solution(input_dir, metadata)
    expected_rows = global_elements * nodes_per_element
    if len(solution) != expected_rows:
        raise RuntimeError(
            f"Merged solution has {len(solution)} rows; expected {expected_rows}."
        )

    ordered = solution.sort_values(["global_element", "node"]).reset_index(drop=True)
    grouped = ordered.groupby("global_element", sort=True)["node"]
    counts = grouped.size().to_numpy()
    if len(counts) != global_elements or not np.all(counts == nodes_per_element):
        raise RuntimeError("Solution does not contain a complete node set per element.")
    expected_nodes = np.tile(np.arange(nodes_per_element), global_elements)
    if not np.array_equal(ordered["node"].to_numpy(dtype=int), expected_nodes):
        raise RuntimeError("Solution node numbering is incomplete or duplicated.")

    times = ordered["time"].to_numpy(dtype=float)
    time = float(times[0])
    time_tolerance = 1.0e-12 * max(1.0, abs(time))
    if not np.all(np.abs(times - time) <= time_tolerance):
        raise RuntimeError("Rank solution files do not contain one common time.")

    postprocessing_degree = 2 * degree + 3
    interpolation, derivative, post_weights = interpolation_matrices(
        degree, postprocessing_degree
    )

    x = reshape_element_field(ordered, "x", nodes_1d)
    y = reshape_element_field(ordered, "y", nodes_1d)
    x_r = tensor_transform(x, interpolation, derivative)
    x_s = tensor_transform(x, derivative, interpolation)
    y_r = tensor_transform(y, interpolation, derivative)
    y_s = tensor_transform(y, derivative, interpolation)
    jacobian = x_r * y_s - x_s * y_r
    if not np.all(np.isfinite(jacobian)) or np.any(jacobian <= 0.0):
        minimum = float(np.nanmin(jacobian))
        raise RuntimeError(f"Postprocessed geometry has non-positive J (min={minimum}).")

    rho = reshape_element_field(ordered, "rho", nodes_1d)
    velocity_x = reshape_element_field(ordered, "u", nodes_1d)
    velocity_y = reshape_element_field(ordered, "v", nodes_1d)
    total_energy = reshape_element_field(ordered, "total_energy", nodes_1d)
    conservative_density = tensor_transform(rho, interpolation, interpolation)
    momentum_x = tensor_transform(rho * velocity_x, interpolation, interpolation)
    momentum_y = tensor_transform(rho * velocity_y, interpolation, interpolation)
    energy = tensor_transform(total_energy, interpolation, interpolation)

    gamma = float(metadata["gamma"])
    density_inf = float(metadata["rho_inf"])
    pressure_inf = float(metadata["p_inf"])
    pressure = (gamma - 1.0) * (
        energy
        - 0.5
        * (momentum_x * momentum_x + momentum_y * momentum_y)
        / conservative_density
    )
    if (
        not np.all(np.isfinite(conservative_density))
        or not np.all(np.isfinite(pressure))
        or np.any(conservative_density <= 0.0)
        or np.any(pressure <= 0.0)
    ):
        raise RuntimeError("Postprocessed solution contains non-positive rho or p.")

    entropy_inf = pressure_inf / density_inf**gamma
    entropy_error = (
        (pressure / pressure_inf) / (conservative_density / density_inf) ** gamma
        - 1.0
    )
    tensor_weights = np.outer(post_weights, post_weights)
    physical_weights = jacobian * tensor_weights[np.newaxis, :, :]
    element_areas = np.sum(physical_weights, axis=(1, 2))
    if np.any(element_areas <= 0.0):
        raise RuntimeError("Postprocessing produced a non-positive element area.")
    cell_mean_error = (
        np.sum(physical_weights * entropy_error, axis=(1, 2)) / element_areas
    )
    domain_area = float(np.sum(element_areas))

    cell_l1 = float(np.mean(np.abs(cell_mean_error)))
    cell_l2 = float(np.sqrt(np.mean(cell_mean_error * cell_mean_error)))
    cell_linf = float(np.max(np.abs(cell_mean_error)))
    area_l1 = float(np.sum(physical_weights * np.abs(entropy_error)) / domain_area)
    area_l2 = float(
        np.sqrt(np.sum(physical_weights * entropy_error * entropy_error) / domain_area)
    )
    area_linf = float(np.max(np.abs(entropy_error)))
    radial_elements = int(metadata["radial_elements"])
    angular_elements = int(metadata["angular_elements"])

    return EntropyResult(
        input_directory=str(input_dir),
        source="solution_csv_postprocessed",
        time=time,
        ranks=int(metadata["ranks"]),
        degree=degree,
        postprocessing_degree=postprocessing_degree,
        radial_elements=radial_elements,
        angular_elements=angular_elements,
        global_elements=global_elements,
        resolution_scale=math.sqrt(radial_elements * angular_elements),
        entropy_inf=entropy_inf,
        domain_area=domain_area,
        run_mode=str(metadata.get("mode", "unknown")),
        stop_reason=str(metadata.get("stop_reason", "unknown")),
        reached_residual_tolerance=bool(
            int(metadata.get("reached_residual_tolerance", 0))
        ),
        density_residual_ratio=float(
            metadata.get("density_residual_ratio", math.nan)
        ),
        cell_mean_l1_error=cell_l1,
        cell_rms_l2_error=cell_l2,
        cell_linf_error=cell_linf,
        area_mean_l1_error=area_l1,
        area_rms_l2_error=area_l2,
        area_linf_error=area_linf,
        raw_cell_mean_l1_error=entropy_inf * cell_l1,
        raw_cell_rms_l2_error=entropy_inf * cell_l2,
        raw_cell_linf_error=entropy_inf * cell_linf,
    )


def read_solver_entropy_summary(
    input_dir: Path, metadata: pd.Series
) -> EntropyResult:
    row = read_single_row_csv(input_dir / ENTROPY_NORMS_NAME, "entropy norm")
    radial_elements = int(row["radial_elements"])
    angular_elements = int(row["angular_elements"])
    if int(row["degree"]) != int(metadata["degree"]):
        raise RuntimeError(f"Entropy summary and metadata disagree in {input_dir}.")
    return EntropyResult(
        input_directory=str(input_dir),
        source="in_solver_postprocessed",
        time=float(row["time"]),
        ranks=int(row["ranks"]),
        degree=int(row["degree"]),
        postprocessing_degree=int(row["postprocessing_degree"]),
        radial_elements=radial_elements,
        angular_elements=angular_elements,
        global_elements=int(row["global_elements"]),
        resolution_scale=math.sqrt(radial_elements * angular_elements),
        entropy_inf=float(row["entropy_inf"]),
        domain_area=float(row["domain_area"]),
        run_mode=str(metadata.get("mode", "unknown")),
        stop_reason=str(metadata.get("stop_reason", "unknown")),
        reached_residual_tolerance=bool(
            int(metadata.get("reached_residual_tolerance", 0))
        ),
        density_residual_ratio=float(
            metadata.get("density_residual_ratio", math.nan)
        ),
        cell_mean_l1_error=float(row["cell_mean_l1_error"]),
        cell_rms_l2_error=float(row["cell_rms_l2_error"]),
        cell_linf_error=float(row["cell_linf_error"]),
        area_mean_l1_error=float(row["area_mean_l1_error"]),
        area_rms_l2_error=float(row["area_rms_l2_error"]),
        area_linf_error=float(row["area_linf_error"]),
        raw_cell_mean_l1_error=float(row["raw_cell_mean_l1_error"]),
        raw_cell_rms_l2_error=float(row["raw_cell_rms_l2_error"]),
        raw_cell_linf_error=float(row["raw_cell_linf_error"]),
    )


def analyze_run(
    input_dir: Path, recompute: bool, allow_incomplete: bool
) -> EntropyResult:
    input_dir = input_dir.expanduser().resolve()
    metadata = read_single_row_csv(input_dir / METADATA_NAME, "metadata")
    run_mode = str(metadata.get("mode", "unknown"))
    reached_tolerance = bool(
        int(metadata.get("reached_residual_tolerance", 0))
    )
    if run_mode == "steady" and not reached_tolerance and not allow_incomplete:
        stop_reason = str(metadata.get("stop_reason", "unknown"))
        residual_ratio = float(metadata.get("density_residual_ratio", math.nan))
        raise RuntimeError(
            f"Steady run did not reach its residual tolerance: {input_dir} "
            f"(stop_reason={stop_reason}, residual_ratio={residual_ratio:.6e}). "
            "Use --allow-incomplete only for a clearly labeled provisional table."
        )
    summary_path = input_dir / ENTROPY_NORMS_NAME
    if summary_path.exists() and not recompute:
        return read_solver_entropy_summary(input_dir, metadata)
    return compute_from_solution_csv(input_dir, metadata)


def observed_order(
    previous_error: float,
    current_error: float,
    previous_resolution: float,
    current_resolution: float,
) -> float:
    if (
        previous_error <= 0.0
        or current_error <= 0.0
        or current_resolution <= previous_resolution
    ):
        return math.nan
    return math.log(previous_error / current_error) / math.log(
        current_resolution / previous_resolution
    )


def add_observed_orders(results: list[EntropyResult]) -> None:
    by_degree: dict[int, list[EntropyResult]] = {}
    for result in results:
        by_degree.setdefault(result.degree, []).append(result)
    for degree_results in by_degree.values():
        degree_results.sort(key=lambda item: item.resolution_scale)
        for previous, current in zip(degree_results, degree_results[1:]):
            current.cell_l1_order = observed_order(
                previous.cell_mean_l1_error,
                current.cell_mean_l1_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.cell_l2_order = observed_order(
                previous.cell_rms_l2_error,
                current.cell_rms_l2_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.cell_linf_order = observed_order(
                previous.cell_linf_error,
                current.cell_linf_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.area_l1_order = observed_order(
                previous.area_mean_l1_error,
                current.area_mean_l1_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.area_linf_order = observed_order(
                previous.area_linf_error,
                current.area_linf_error,
                previous.resolution_scale,
                current.resolution_scale,
            )
            current.area_l2_order = observed_order(
                previous.area_rms_l2_error,
                current.area_rms_l2_error,
                previous.resolution_scale,
                current.resolution_scale,
            )


def format_order(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the isentropic error of one or more DGSEM subsonic-cylinder "
            "runs and report grid-convergence orders."
        )
    )
    parser.add_argument(
        "input_dirs",
        metavar="RUN_DIR",
        type=Path,
        nargs="+",
        help="Run directories containing metadata and MPI rank solution CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output convergence CSV (default: ./{PREFIX}_entropy_convergence.csv).",
    )
    parser.add_argument(
        "--weighted-output",
        type=Path,
        default=None,
        help=(
            "Optional DG quadrature-weighted convergence CSV containing only "
            "the formal L1, L2, and Linf norms and their observed orders."
        ),
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute from rank solution CSV files even when an in-solver summary exists.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help=(
            "Include steady runs that stopped before reaching the residual "
            "tolerance. Such convergence orders are provisional."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = [
        analyze_run(path, args.recompute, args.allow_incomplete)
        for path in args.input_dirs
    ]
    add_observed_orders(results)
    results.sort(key=lambda item: (item.degree, item.resolution_scale))

    output = (
        args.output.expanduser()
        if args.output is not None
        else Path.cwd() / f"{PREFIX}_entropy_convergence.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame([asdict(result) for result in results])
    result_frame.to_csv(output, index=False)

    if args.weighted_output is not None:
        weighted_output = args.weighted_output.expanduser()
        weighted_output.parent.mkdir(parents=True, exist_ok=True)
        weighted_columns = [
            "input_directory",
            "time",
            "ranks",
            "degree",
            "postprocessing_degree",
            "radial_elements",
            "angular_elements",
            "global_elements",
            "resolution_scale",
            "domain_area",
            "run_mode",
            "stop_reason",
            "reached_residual_tolerance",
            "density_residual_ratio",
            "area_mean_l1_error",
            "area_l1_order",
            "area_rms_l2_error",
            "area_l2_order",
            "area_linf_error",
            "area_linf_order",
        ]
        weighted_frame = result_frame.loc[:, weighted_columns].rename(
            columns={
                "area_mean_l1_error": "weighted_l1_error",
                "area_l1_order": "weighted_l1_order",
                "area_rms_l2_error": "weighted_l2_error",
                "area_l2_order": "weighted_l2_order",
                "area_linf_error": "weighted_linf_error",
                "area_linf_order": "weighted_linf_order",
            }
        )
        weighted_frame.to_csv(weighted_output, index=False)

    incomplete_results = [
        result
        for result in results
        if result.run_mode == "steady"
        and not result.reached_residual_tolerance
    ]
    if incomplete_results:
        print(
            "WARNING: provisional convergence result includes steady runs "
            "that did not reach the residual tolerance:"
        )
        for result in incomplete_results:
            print(
                f"  {result.radial_elements}x{result.angular_elements}: "
                f"stop_reason={result.stop_reason}, "
                f"residual_ratio={result.density_residual_ratio:.6e}"
            )
        print()
        heading = "DG quadrature-weighted entropy norms (provisional)"
    else:
        heading = "DG quadrature-weighted entropy norms (formal convergence result)"
    print(heading)
    print(
        "degree  nr x ntheta   weighted L1    order   weighted L2    order"
        " weighted Linf    order"
    )
    for result in results:
        print(
            f"{result.degree:6d}  {result.radial_elements:4d} x"
            f" {result.angular_elements:<6d}  {result.area_mean_l1_error:11.4e}"
            f"  {format_order(result.area_l1_order):>5s}  "
            f"{result.area_rms_l2_error:11.4e}  "
            f"{format_order(result.area_l2_order):>5s}  "
            f"{result.area_linf_error:11.4e}  "
            f"{format_order(result.area_linf_order):>5s}"
        )
    print()
    print(
        "Cell-average diagnostic (FV-style comparison only; not a DG norm)"
    )
    print(
        "degree  nr x ntheta       cell L1    order       cell L2    order"
        "     cell Linf    order"
    )
    for result in results:
        print(
            f"{result.degree:6d}  {result.radial_elements:4d} x"
            f" {result.angular_elements:<6d}  {result.cell_mean_l1_error:11.4e}"
            f"  {format_order(result.cell_l1_order):>5s}  "
            f"{result.cell_rms_l2_error:11.4e}  "
            f"{format_order(result.cell_l2_order):>5s}  "
            f"{result.cell_linf_error:11.4e}  "
            f"{format_order(result.cell_linf_order):>5s}"
        )
    print(f"wrote={output}")
    if args.weighted_output is not None:
        print(f"wrote_weighted={weighted_output}")


if __name__ == "__main__":
    main()
