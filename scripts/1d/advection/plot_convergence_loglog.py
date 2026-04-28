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
        description="Plot log-log convergence curves from the DGSEM convergence CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/results/1d/advection/convergence/convergence_study.csv"),
        help="CSV file from the convergence study.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/advection/convergence/convergence_loglog.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    table = pd.read_csv(args.input)
    if table.empty:
        raise RuntimeError("Convergence CSV is empty.")

    table["h"] = 1.0 / table["num_elements"]

    sine = table[table["case"] == "sine_wave"].sort_values("h")
    square = table[table["case"] == "square_wave"].sort_values("h")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=180)

    ax.loglog(
        sine["h"],
        sine["weighted_l2_error"],
        color="#2563eb",
        linewidth=1.5,
        marker="s",
        markersize=6.2,
        markerfacecolor="none",
        markeredgewidth=1.0,
        label="Sine wave (N = 4)",
    )
    ax.loglog(
        square["h"],
        square["weighted_l2_error"],
        color="#dc2626",
        linewidth=1.5,
        marker="o",
        markersize=6.2,
        markerfacecolor="none",
        markeredgewidth=1.0,
        label="Square wave (N = 3)",
    )

    sine_ref = reference_curve(
        sine["h"].to_numpy(),
        sine["h"].iloc[-1],
        sine["weighted_l2_error"].iloc[-1] * 1.5,
        5.0,
    )
    square_ref = reference_curve(
        square["h"].to_numpy(),
        square["h"].iloc[-1],
        square["weighted_l2_error"].iloc[-1] * 1.2,
        0.5,
    )

    ax.loglog(
        sine["h"],
        sine_ref,
        color="#2563eb",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label=r"Reference $O(h^5)$",
    )
    ax.loglog(
        square["h"],
        square_ref,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        label=r"Reference $O(h^{1/2})$",
    )

    ax.set_xlabel(r"Mesh size $h$", fontsize=14)
    ax.set_ylabel(r"Weighted $L^2$ error", fontsize=14)
    ax.set_title("DGSEM Convergence on Smooth and Discontinuous Advection Tests", fontsize=15)
    ax.tick_params(axis="both", which="both", labelsize=11, direction="in")
    ax.grid(True, which="major", color="#d1d5db", linewidth=0.8, alpha=0.7)
    ax.grid(True, which="minor", color="#e5e7eb", linewidth=0.5, alpha=0.5)
    ax.invert_xaxis()

    legend = ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.95,
        fontsize=10,
        borderpad=0.7,
        handlelength=2.9,
    )
    legend.get_frame().set_edgecolor("#111827")
    legend.get_frame().set_linewidth(0.8)

    sine_order = sine["observed_order"].dropna().iloc[-1]
    square_order = square["observed_order"].dropna().iloc[-1]
    caption = (
        f"Observed order at finest levels: sine ≈ {sine_order:.3f}, "
        f"square ≈ {square_order:.3f}"
    )
    fig.text(0.12, 0.02, caption, ha="left", va="bottom", fontsize=10.5, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
