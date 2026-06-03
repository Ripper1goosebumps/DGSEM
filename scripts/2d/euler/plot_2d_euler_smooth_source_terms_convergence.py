#!/usr/bin/env python3
"""Plot density convergence for the 2D Euler smooth source-terms MMS case."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if value == "nan":
                    parsed[key] = math.nan
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    if not rows:
        raise RuntimeError(f"convergence CSV is empty: {path}")
    return rows


def scaled_reference(mesh_sizes: list[float], errors: list[float], order: float) -> list[float]:
    anchor_h = mesh_sizes[0]
    anchor_error = errors[0]
    return [anchor_error * (h / anchor_h) ** order for h in mesh_sizes]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D Euler smooth source-terms density convergence."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(
            "docs/results/2d/euler/smooth_source_terms_convergence/"
            "euler_smooth_source_terms_2d_density_convergence.csv"
        ),
        help="CSV produced by convergence_study_2d_euler_smooth_source_terms.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/euler/smooth_source_terms_convergence/"
            "euler_smooth_source_terms_2d_density_convergence_loglog.png"
        ),
        help="Output PNG path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.csv)
    rows.sort(key=lambda item: item["num_elements_x"])

    num_elements = [row["num_elements_x"] for row in rows]
    mesh_sizes = [row["mesh_size"] for row in rows]
    l2_errors = [row["density_l2_error"] for row in rows]
    linf_errors = [row["density_linf_error"] for row in rows]
    expected_order = rows[0]["expected_order"]

    reference_l2 = scaled_reference(mesh_sizes, l2_errors, expected_order)
    reference_linf = scaled_reference(mesh_sizes, linf_errors, expected_order)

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

    fig, ax = plt.subplots(figsize=(5.2, 4.1), dpi=220)

    ax.loglog(
        num_elements,
        reference_l2,
        color="black",
        linestyle="-",
        linewidth=1.0,
        marker="s",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor="black",
        label=f"reference {expected_order:.0f}th order (L2)",
    )
    ax.loglog(
        num_elements,
        reference_linf,
        color="black",
        linestyle="-",
        linewidth=1.0,
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor="black",
        label=f"reference {expected_order:.0f}th order (Linf)",
    )
    ax.loglog(
        num_elements,
        l2_errors,
        color="black",
        linestyle="--",
        linewidth=1.15,
        marker="s",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor="black",
        label="density L2",
    )
    ax.loglog(
        num_elements,
        linf_errors,
        color="black",
        linestyle="-.",
        linewidth=1.15,
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgecolor="black",
        label="density Linf",
    )

    ax.set_xlabel(r"$K_x = K_y$", fontsize=12, fontweight="bold")
    ax.set_ylabel("density error", fontsize=12, fontweight="bold")
    ax.set_title("2D Euler smooth MMS convergence", fontsize=13)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_xticks(num_elements)
    ax.set_xticklabels([str(int(value)) for value in num_elements])

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
