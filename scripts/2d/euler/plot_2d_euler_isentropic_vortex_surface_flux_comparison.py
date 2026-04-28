#!/usr/bin/env python3
"""Plot density error comparison for 2D Euler isentropic vortex surface fluxes."""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLE = {
    "Rusanov": {"linestyle": "-", "marker": "s"},
    "HLL": {"linestyle": "--", "marker": "o"},
    "HLLC": {"linestyle": "-.", "marker": "^"},
}


def read_rows(path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, float | str] = {"flux": row["flux"]}
            for key, value in row.items():
                if key == "flux":
                    continue
                if value == "nan":
                    parsed[key] = math.nan
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    if not rows:
        raise RuntimeError(f"comparison CSV is empty: {path}")
    return rows


def scaled_reference(mesh_sizes: list[float], errors: list[float], order: float) -> list[float]:
    anchor_h = mesh_sizes[0]
    anchor_error = errors[0]
    return [anchor_error * (h / anchor_h) ** order for h in mesh_sizes]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D Euler isentropic vortex surface-flux comparison."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(
            "docs/results/2d/euler/isentropic_vortex_surface_flux_comparison/"
            "euler_isentropic_vortex_2d_surface_flux_comparison.csv"
        ),
        help="CSV produced by compare_2d_euler_isentropic_vortex_surface_fluxes.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/euler/isentropic_vortex_surface_flux_comparison/"
            "euler_isentropic_vortex_2d_surface_flux_comparison.png"
        ),
        help="Output PNG path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.csv)

    grouped: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["flux"])].append(row)
    for entries in grouped.values():
        entries.sort(key=lambda item: float(item["num_elements_x"]))

    expected_order = float(rows[0]["expected_order"])
    reference_source = grouped["Rusanov"]
    reference_mesh_sizes = [float(row["mesh_size"]) for row in reference_source]
    reference_l2 = scaled_reference(
        reference_mesh_sizes,
        [float(row["density_l2_error"]) for row in reference_source],
        expected_order,
    )
    reference_linf = scaled_reference(
        reference_mesh_sizes,
        [float(row["density_linf_error"]) for row in reference_source],
        expected_order,
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=220, sharex=True)
    panel_config = [
        (axes[0], "density_l2_error", reference_l2, r"density $L_2$ error"),
        (axes[1], "density_linf_error", reference_linf, r"density $L_\infty$ error"),
    ]

    for ax, key, reference_errors, ylabel in panel_config:
        num_elements = [float(row["num_elements_x"]) for row in reference_source]
        ax.loglog(
            num_elements,
            reference_errors,
            color="black",
            linestyle=":",
            linewidth=1.0,
            marker=None,
            label=f"reference {expected_order:.0f}th order",
        )

        for flux_name in ["Rusanov", "HLL", "HLLC"]:
            entries = grouped[flux_name]
            style = STYLE[flux_name]
            ax.loglog(
                [float(row["num_elements_x"]) for row in entries],
                [float(row[key]) for row in entries],
                color="black",
                linestyle=style["linestyle"],
                linewidth=1.15,
                marker=style["marker"],
                markersize=5.0,
                markerfacecolor="white",
                markeredgecolor="black",
                label=flux_name,
            )

        ax.set_xlabel(r"$K_x = K_y$", fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
        ax.grid(False)
        ax.set_xticks(num_elements)
        ax.set_xticklabels([str(int(value)) for value in num_elements])
        ax.legend(frameon=False, fontsize=8.0, loc="lower left")

    fig.suptitle("2D Euler isentropic vortex surface-flux comparison", fontsize=13)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
