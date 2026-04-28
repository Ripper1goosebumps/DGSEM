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
import pandas as pd


def load_metadata(path: Path) -> dict[str, float]:
    table = pd.read_csv(path)
    return {str(row["parameter"]): float(row["value"]) for _, row in table.iterrows()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM Gaussian heat-kernel results from CSV files."
    )
    parser.add_argument(
        "--numerical",
        type=Path,
        default=Path("docs/results/1d/heat/gaussian_pulse/dgsem_heat_gaussian_numerical.csv"),
        help="CSV file containing numerical solution samples.",
    )
    parser.add_argument(
        "--exact",
        type=Path,
        default=Path("docs/results/1d/heat/gaussian_pulse/dgsem_heat_gaussian_exact.csv"),
        help="CSV file containing exact solution samples.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("docs/results/1d/heat/gaussian_pulse/dgsem_heat_gaussian_metadata.csv"),
        help="CSV file containing metadata values.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/heat/gaussian_pulse/dgsem_heat_gaussian_matplotlib.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    numerical = pd.read_csv(args.numerical)
    exact = pd.read_csv(args.exact)
    meta = load_metadata(args.metadata)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=180)

    ax.plot(
        numerical["x"],
        numerical["u_numerical"],
        color="#2563eb",
        linewidth=1.35,
        marker="s",
        markersize=3.6,
        markerfacecolor="none",
        markeredgecolor="#2563eb",
        markeredgewidth=0.9,
        label=f"DGSEM solution at t = {meta['time']:.3f}",
        zorder=3,
    )
    ax.plot(
        exact["x"],
        exact["u_exact"],
        color="#111827",
        linewidth=1.5,
        linestyle=(0, (6, 3)),
        label="Gaussian fundamental solution",
        zorder=2,
    )

    ax.set_xlim(meta["x_left"], meta["x_right"])
    ax.set_xlabel(r"$x$", fontsize=14)
    ax.set_ylabel(r"$u(x,t)$", fontsize=14)
    ax.set_title("Heat Conduction of a Gaussian Pulse", fontsize=15, pad=10)

    ax.tick_params(axis="both", labelsize=11, direction="in")
    ax.grid(True, color="#d1d5db", linewidth=0.7, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        framealpha=0.94,
        fontsize=9.5,
        handlelength=2.8,
        borderpad=0.55,
        labelspacing=0.35,
        handletextpad=0.8,
    )
    legend.get_frame().set_edgecolor("#111827")
    legend.get_frame().set_linewidth(0.8)

    caption = (
        f"k = {meta['conductivity']:.3f}, x0 = {meta['center']:.3f}, "
        f"tau0 = {meta['initial_kernel_time']:.3f}, "
        f"N = {int(meta['degree'])}, K = {int(meta['num_elements'])}, "
        f"dt = {meta['dt_used']:.6e}, weighted L2 error = {meta['weighted_l2_error']:.6e}"
    )
    fig.text(0.12, 0.02, caption, ha="left", va="bottom", fontsize=10.5, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
