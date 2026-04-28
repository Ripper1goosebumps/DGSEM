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


def style_axis(ax, x_left: float, x_right: float, ylabel: str | None) -> None:
    ax.set_xlim(x_left, x_right)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=11.5)
    ax.tick_params(axis="both", which="major", labelsize=9.5, direction="in", length=4.2, width=0.8)
    ax.tick_params(axis="both", which="minor", direction="in", length=2.5, width=0.6)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(4))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.grid(False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot limited Sod shock-tube results for multiple polynomial degrees."
    )
    parser.add_argument(
        "--numerical",
        type=Path,
        default=Path("docs/results/1d/euler/sod_limited_orders/dgsem_euler_sod_limited_orders_numerical.csv"),
        help="CSV file containing numerical solution samples.",
    )
    parser.add_argument(
        "--exact",
        type=Path,
        default=Path("docs/results/1d/euler/sod_limited_orders/dgsem_euler_sod_limited_orders_exact.csv"),
        help="CSV file containing exact solution samples.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("docs/results/1d/euler/sod_limited_orders/dgsem_euler_sod_limited_orders_metadata.csv"),
        help="CSV file containing metadata values.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/euler/sod_limited_orders/dgsem_euler_sod_limited_orders.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    numerical = pd.read_csv(args.numerical)
    exact = pd.read_csv(args.exact)
    meta = load_metadata(args.metadata)

    degrees = sorted(numerical["degree"].unique())
    variables = [
        ("density", "Density"),
        ("velocity", "Velocity"),
        ("pressure", "Pressure"),
    ]
    markers = {0: "s", 1: "^", 2: "o", 3: "D", 4: "v"}

    x_left = float(meta["x_left"])
    x_right = float(meta["x_right"])

    fig, axes = plt.subplots(
        len(degrees), 3, figsize=(10.4, 11.6), dpi=220, sharex=True
    )

    if len(degrees) == 1:
        axes = [axes]

    for row_index, degree in enumerate(degrees):
        degree_data = numerical[numerical["degree"] == degree]
        for col_index, (variable, title) in enumerate(variables):
            ax = axes[row_index][col_index]
            ax.plot(
                exact["x"],
                exact[variable],
                color="#000000",
                linewidth=1.2,
                linestyle="-",
                label="exact",
                zorder=4,
            )
            ax.plot(
                degree_data["x"],
                degree_data[variable],
                color="#4b5563",
                linewidth=0.95,
                linestyle=(0, (4, 3)),
                marker=markers.get(int(degree), "o"),
                markersize=2.8,
                markerfacecolor="white",
                markeredgecolor="#4b5563",
                markeredgewidth=0.75,
                label=f"DGSEM N={int(degree)}",
                zorder=3,
            )

            style_axis(ax, x_left, x_right, ylabel=f"N={int(degree)}" if col_index == 0 else None)
            if row_index == 0:
                ax.set_title(title, fontsize=12.5, pad=6)
            if row_index == len(degrees) - 1:
                ax.set_xlabel(r"$x$", fontsize=11.5)
            if col_index == 0:
                ax.legend(
                    loc="upper right",
                    frameon=False,
                    fontsize=8.5,
                    handlelength=2.6,
                    labelspacing=0.25,
                )

    caption = (
        f"Limited Sod shock tube at t = {float(meta['time']):.3f}, "
        f"K = {int(float(meta['num_elements']))}, CFL = {float(meta['cfl']):.3f}, "
        "HLLC flux with TVB/minmod + positivity."
    )
    fig.text(0.085, 0.012, caption, ha="left", va="bottom", fontsize=9.6, color="#111827")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
