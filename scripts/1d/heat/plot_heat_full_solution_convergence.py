from __future__ import annotations

import argparse
import os
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def reference_curve(h: np.ndarray, h_ref: float, e_ref: float, order: float) -> np.ndarray:
    return e_ref * (h / h_ref) ** order


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot log-log convergence curves for the full heat-solution study."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/results/1d/heat/convergence_full_solution/heat_full_solution_convergence.csv"),
        help="CSV file produced by examples/1d/heat/convergence_study_heat_full.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/heat/convergence_full_solution/heat_full_solution_convergence_loglog.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    table = pd.read_csv(args.input)
    if table.empty:
        raise RuntimeError("Heat full-solution convergence CSV is empty.")

    table["h"] = np.nan
    sine_mask = table["case"] == "heat_sine_full_solution"
    gaussian_mask = table["case"] == "heat_gaussian_full_solution"
    table.loc[sine_mask, "h"] = 2.0 / table.loc[sine_mask, "num_elements"]
    table.loc[gaussian_mask, "h"] = 8.0 / table.loc[gaussian_mask, "num_elements"]

    sine = table[sine_mask].sort_values("h", ascending=False)
    gaussian = table[gaussian_mask].sort_values("h", ascending=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=180)

    ax.loglog(
        sine["h"],
        sine["weighted_l2_error"],
        color="#2563eb",
        linewidth=1.6,
        marker="s",
        markersize=6.4,
        markerfacecolor="none",
        markeredgewidth=1.1,
        label="Sine-wave exact solution (N = 4)",
    )
    ax.loglog(
        gaussian["h"],
        gaussian["weighted_l2_error"],
        color="#dc2626",
        linewidth=1.6,
        marker="o",
        markersize=6.4,
        markerfacecolor="none",
        markeredgewidth=1.1,
        label="Gaussian pulse exact solution (N = 4)",
    )

    sine_ref = reference_curve(
        sine["h"].to_numpy(),
        sine["h"].iloc[-1],
        sine["weighted_l2_error"].iloc[-1] * 2.0,
        5.0,
    )
    gaussian_ref = reference_curve(
        gaussian["h"].to_numpy(),
        gaussian["h"].iloc[-1],
        gaussian["weighted_l2_error"].iloc[-1] * 3.0,
        5.0,
    )

    ax.loglog(
        sine["h"],
        sine_ref,
        color="#2563eb",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label=r"Reference $O(h^5)$ (sine)",
    )
    ax.loglog(
        gaussian["h"],
        gaussian_ref,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label=r"Reference $O(h^5)$ (Gaussian)",
    )

    ax.set_xlabel(r"Mesh size $h$", fontsize=14)
    ax.set_ylabel(r"Weighted $L^2$ error", fontsize=14)
    ax.set_title("DGSEM Full-Solution Convergence for 1D Heat Conduction", fontsize=15)
    ax.tick_params(axis="both", which="both", labelsize=11, direction="in")
    ax.grid(True, which="major", color="#d1d5db", linewidth=0.8, alpha=0.75)
    ax.grid(True, which="minor", color="#e5e7eb", linewidth=0.5, alpha=0.55)
    ax.invert_xaxis()

    legend = ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        fontsize=10,
        borderpad=0.65,
        handlelength=3.0,
    )
    legend.get_frame().set_edgecolor("#111827")
    legend.get_frame().set_linewidth(0.8)

    sine_order = sine["observed_order"].dropna().iloc[-1]
    gaussian_order = gaussian["observed_order"].dropna().iloc[-1]
    caption = (
        f"Finest-level observed order: sine ≈ {sine_order:.3f}, "
        f"Gaussian ≈ {gaussian_order:.3f}"
    )
    fig.text(0.12, 0.02, caption, ha="left", va="bottom", fontsize=10.5, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
