#!/usr/bin/env python3
"""Compare an AMR shear-layer snapshot with a uniform reference snapshot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from plot_2d_navier_stokes_shear_layer_amr_mpi import (
    Snapshot,
    barycentric_weights,
    load_snapshot,
    reference_nodes_from_first_leaf,
)


COMPARISON_FIELDS = (
    "rho",
    "u",
    "v",
    "p",
    "momentum_x",
    "momentum_y",
    "total_energy",
    "speed",
    "vorticity",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amr-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path for the machine-readable comparison summary.",
    )
    return parser.parse_args()


def leaf_starts(snapshot: Snapshot) -> np.ndarray:
    nodes_per_leaf = snapshot.nodes_per_leaf
    leaves = int(snapshot.manifest["num_global_leaves"])
    expected = np.arange(leaves, dtype=np.int64)
    starts = np.arange(leaves, dtype=np.int64) * nodes_per_leaf
    if not np.array_equal(
        snapshot.arrays["global_leaf_index"][starts], expected
    ):
        raise RuntimeError(
            "Snapshot global leaf indices are not contiguous and ordered."
        )
    return starts


def add_derived_fields(snapshot: Snapshot) -> None:
    arrays = snapshot.arrays
    arrays["momentum_x"] = arrays["rho"] * arrays["u"]
    arrays["momentum_y"] = arrays["rho"] * arrays["v"]


def interpolatory_quadrature_weights(nodes: np.ndarray) -> np.ndarray:
    powers = np.arange(len(nodes), dtype=int)
    vandermonde = nodes[:, None] ** powers[None, :]
    moments = np.asarray(
        [2.0 / (power + 1) if power % 2 == 0 else 0.0 for power in powers]
    )
    return np.linalg.solve(vandermonde.T, moments)


def lagrange_values(
    nodes: np.ndarray, weights: np.ndarray, coordinate: float
) -> np.ndarray:
    difference = coordinate - nodes
    nearest = int(np.argmin(np.abs(difference)))
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(coordinate))
    if abs(difference[nearest]) <= tolerance:
        result = np.zeros_like(nodes)
        result[nearest] = 1.0
        return result
    scaled = weights / difference
    return scaled / np.sum(scaled)


def validate_pair(amr: Snapshot, reference: Snapshot) -> tuple[int, int]:
    if amr.degree != reference.degree:
        raise RuntimeError(
            f"Polynomial degrees differ: AMR P{amr.degree}, "
            f"reference P{reference.degree}."
        )
    if not math.isclose(
        float(amr.manifest["time"]),
        float(reference.manifest["time"]),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise RuntimeError(
            f"Snapshot times differ: AMR {amr.manifest['time']}, "
            f"reference {reference.manifest['time']}."
        )

    reference_starts = leaf_starts(reference)
    reference_levels = reference.arrays["level"][reference_starts]
    unique_reference_levels = np.unique(reference_levels)
    if unique_reference_levels.size != 1:
        raise RuntimeError(
            "Reference snapshot must use one uniform refinement level."
        )
    reference_level = int(unique_reference_levels[0])
    amr_starts = leaf_starts(amr)
    maximum_amr_level = int(np.max(amr.arrays["level"][amr_starts]))
    if maximum_amr_level > reference_level:
        raise RuntimeError(
            f"AMR maximum level L{maximum_amr_level} exceeds uniform "
            f"reference level L{reference_level}."
        )
    return reference_level, maximum_amr_level


def compare_snapshots(amr: Snapshot, reference: Snapshot) -> dict[str, object]:
    reference_level, maximum_amr_level = validate_pair(amr, reference)
    add_derived_fields(amr)
    add_derived_fields(reference)

    nodes_1d = amr.degree + 1
    nodes_per_leaf = amr.nodes_per_leaf
    reference_nodes = reference_nodes_from_first_leaf(reference)
    barycentric = barycentric_weights(reference_nodes)
    quadrature = interpolatory_quadrature_weights(reference_nodes)
    tensor_weights = np.outer(quadrature, quadrature).reshape(nodes_per_leaf)

    amr_starts = leaf_starts(amr)
    reference_starts = leaf_starts(reference)
    amr_lookup: dict[tuple[int, int, int], int] = {}
    for start in amr_starts:
        key = (
            int(amr.arrays["root_id"][start]),
            int(amr.arrays["level"][start]),
            int(amr.arrays["morton_path"][start]),
        )
        if key in amr_lookup:
            raise RuntimeError(f"Duplicate AMR leaf identity: {key}")
        amr_lookup[key] = int(start)

    error_squared = {field: 0.0 for field in COMPARISON_FIELDS}
    reference_squared = {field: 0.0 for field in COMPARISON_FIELDS}
    error_maximum = {field: 0.0 for field in COMPARISON_FIELDS}
    reference_maximum = {field: 0.0 for field in COMPARISON_FIELDS}
    sampled_level_counts: dict[int, int] = {}
    total_volume = 0.0

    for reference_start in reference_starts:
        root_id = int(reference.arrays["root_id"][reference_start])
        reference_path = int(
            reference.arrays["morton_path"][reference_start]
        )
        amr_start = None
        sampled_level = None
        for level in range(reference_level, -1, -1):
            ancestor_path = reference_path >> (
                2 * (reference_level - level)
            )
            candidate = amr_lookup.get((root_id, level, ancestor_path))
            if candidate is not None:
                amr_start = candidate
                sampled_level = level
                break
        if amr_start is None or sampled_level is None:
            raise RuntimeError(
                "Uniform reference leaf is not covered by an AMR ancestor: "
                f"root={root_id}, path={reference_path}, "
                f"level={reference_level}."
            )
        sampled_level_counts[sampled_level] = (
            sampled_level_counts.get(sampled_level, 0) + 1
        )

        reference_end = reference_start + nodes_per_leaf
        amr_end = amr_start + nodes_per_leaf
        x_reference = reference.arrays["x"][reference_start:reference_end]
        y_reference = reference.arrays["y"][reference_start:reference_end]
        x_amr = amr.arrays["x"][amr_start:amr_end]
        y_amr = amr.arrays["y"][amr_start:amr_end]
        x_min = float(np.min(x_amr))
        x_max = float(np.max(x_amr))
        y_min = float(np.min(y_amr))
        y_max = float(np.max(y_amr))
        width = x_max - x_min
        height = y_max - y_min
        if width <= 0.0 or height <= 0.0:
            raise RuntimeError("AMR leaf has non-positive physical extent.")

        xi = 2.0 * (x_reference - x_min) / width - 1.0
        eta = 2.0 * (y_reference - y_min) / height - 1.0
        interpolation_x = np.vstack(
            [
                lagrange_values(reference_nodes, barycentric, coordinate)
                for coordinate in xi
            ]
        )
        interpolation_y = np.vstack(
            [
                lagrange_values(reference_nodes, barycentric, coordinate)
                for coordinate in eta
            ]
        )

        reference_width = float(np.max(x_reference) - np.min(x_reference))
        reference_height = float(np.max(y_reference) - np.min(y_reference))
        jacobian = 0.25 * reference_width * reference_height
        weighted_volume = jacobian * tensor_weights
        total_volume += float(np.sum(weighted_volume))

        for field in COMPARISON_FIELDS:
            amr_nodal = amr.arrays[field][amr_start:amr_end].reshape(
                nodes_1d, nodes_1d
            )
            amr_sampled = np.einsum(
                "ni,ij,nj->n",
                interpolation_y,
                amr_nodal,
                interpolation_x,
                optimize=True,
            )
            reference_values = reference.arrays[field][
                reference_start:reference_end
            ]
            difference = amr_sampled - reference_values
            error_squared[field] += float(
                np.sum(weighted_volume * difference * difference)
            )
            reference_squared[field] += float(
                np.sum(
                    weighted_volume
                    * reference_values
                    * reference_values
                )
            )
            error_maximum[field] = max(
                error_maximum[field], float(np.max(np.abs(difference)))
            )
            reference_maximum[field] = max(
                reference_maximum[field],
                float(np.max(np.abs(reference_values))),
            )

    if total_volume <= 0.0:
        raise RuntimeError("Comparison quadrature has non-positive volume.")

    norms: dict[str, dict[str, float]] = {}
    for field in COMPARISON_FIELDS:
        l2 = math.sqrt(error_squared[field] / total_volume)
        reference_l2 = math.sqrt(reference_squared[field] / total_volume)
        linf = error_maximum[field]
        reference_linf = reference_maximum[field]
        norms[field] = {
            "l2": l2,
            "linf": linf,
            "reference_l2": reference_l2,
            "reference_linf": reference_linf,
            "relative_l2": l2 / reference_l2 if reference_l2 > 0.0 else l2,
            "relative_linf": (
                linf / reference_linf if reference_linf > 0.0 else linf
            ),
        }

    return {
        "format_version": 1,
        "time": float(amr.manifest["time"]),
        "degree": amr.degree,
        "amr_leaves": int(amr.manifest["num_global_leaves"]),
        "reference_leaves": int(reference.manifest["num_global_leaves"]),
        "reference_level": reference_level,
        "maximum_amr_level": maximum_amr_level,
        "leaf_reduction_fraction": (
            1.0
            - float(amr.manifest["num_global_leaves"])
            / float(reference.manifest["num_global_leaves"])
        ),
        "sampled_uniform_cells_by_amr_level": {
            str(level): count
            for level, count in sorted(sampled_level_counts.items())
        },
        "norms": norms,
    }


def main() -> None:
    args = parse_arguments()
    amr = load_snapshot(args.amr_dir)
    reference = load_snapshot(args.reference_dir)
    result = compare_snapshots(amr, reference)

    print(
        f"Compared AMR {result['amr_leaves']} leaves with uniform "
        f"L{result['reference_level']} {result['reference_leaves']} leaves "
        f"at t={result['time']:.16g}."
    )
    print(
        "field              L2            Linf          rel-L2        rel-Linf"
    )
    for field in COMPARISON_FIELDS:
        values = result["norms"][field]
        print(
            f"{field:16s} "
            f"{values['l2']:12.5e} "
            f"{values['linf']:12.5e} "
            f"{values['relative_l2']:12.5e} "
            f"{values['relative_linf']:12.5e}"
        )
    print(
        "leaf reduction: "
        f"{100.0 * result['leaf_reduction_fraction']:.3f}%"
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
