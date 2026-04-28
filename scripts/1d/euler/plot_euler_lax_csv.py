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
from matplotlib.ticker import AutoMinorLocator
import pandas as pd


def load_metadata(path: Path) -> dict[str, str]:
    table = pd.read_csv(path)
    return {str(row["parameter"]): str(row["value"]) for _, row in table.iterrows()}


def style_axis(ax, ylabel: str, x_left: float, x_right: float) -> None:
    ax.set_xlim(x_left, x_right)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=10, direction="in", length=4.5, width=0.85)
    ax.tick_params(axis="both", which="minor", direction="in", length=2.8, width=0.65)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM Lax shock-tube results with exact solution."
    )
    parser.add_argument(
        "--numerical",
        type=Path,
        default=Path("docs/results/1d/euler/lax_shock_tube/dgsem_euler_lax_numerical.csv"),
        help="CSV file containing numerical solution samples.",
    )
    parser.add_argument(
        "--exact",
        type=Path,
        default=Path("docs/results/1d/euler/lax_shock_tube/dgsem_euler_lax_exact.csv"),
        help="CSV file containing the exact Lax solution.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("docs/results/1d/euler/lax_shock_tube/dgsem_euler_lax_metadata.csv"),
        help="CSV file containing metadata values.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/euler/lax_shock_tube/dgsem_euler_lax_matplotlib.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    numerical = pd.read_csv(args.numerical)
    exact = pd.read_csv(args.exact)
    meta = load_metadata(args.metadata)

    flux_order = ["Rusanov", "HLL", "HLLC"]
    flux_styles = {
        "Rusanov": {"marker": "s", "color": "#4b5563"},
        "HLL": {"marker": "^", "color": "#6b7280"},
        "HLLC": {"marker": "o", "color": "#9ca3af"},
    }
    variables = [
        ("density", r"$\rho$", "Density"),
        ("velocity", r"$u$", "Velocity"),
        ("pressure", r"$p$", "Pressure"),
    ]

    x_left = float(meta["x_left"])
    x_right = float(meta["x_right"])

    fig, axes = plt.subplots(3, 1, figsize=(6.2, 10.2), dpi=220, sharex=True)

    for ax, (variable, ylabel, title) in zip(axes, variables):
        ax.plot(
            exact["x"],
            exact[variable],
            color="#000000",
            linewidth=1.35,
            linestyle="-",
            label="exact",
            zorder=4,
        )

        for flux_name in flux_order:
            subset = numerical[numerical["flux"] == flux_name]
            style = flux_styles[flux_name]
            ax.plot(
                subset["x"],
                subset[variable],
                color=style["color"],
                linewidth=1.0,
                linestyle=(0, (4, 3)),
                marker=style["marker"],
                markersize=3.0,
                markerfacecolor="white",
                markeredgecolor=style["color"],
                markeredgewidth=0.8,
                label=flux_name,
                zorder=3,
            )

        style_axis(ax, ylabel, x_left, x_right)
        ax.set_title(title, fontsize=12.5, pad=7)
        ax.legend(
            loc="upper right",
            frameon=False,
            fontsize=9,
            handlelength=2.8,
            labelspacing=0.25,
        )

    axes[-1].set_xlabel(r"$x$", fontsize=12)

    caption = (
        f"Lax shock tube at t = {float(meta['time']):.3f}, "
        f"N = {int(float(meta['degree']))}, K = {int(float(meta['num_elements']))}, "
        f"CFL = {float(meta['cfl']):.3f}"
    )
    fig.text(0.12, 0.014, caption, ha="left", va="bottom", fontsize=10, color="#111827")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
