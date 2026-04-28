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


def style_axis(ax, x_left: float, x_right: float) -> None:
    ax.set_xlim(x_left, x_right)
    ax.set_ylabel(r"$p$", fontsize=12)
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
        description="Plot Euler aerodynamic noise wave-packet pressure profiles."
    )
    parser.add_argument(
        "--numerical",
        type=Path,
        default=Path("docs/results/1d/euler/noise_wave_packet/dgsem_euler_noise_wave_packet_numerical.csv"),
        help="CSV containing numerical primitive variables.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("docs/results/1d/euler/noise_wave_packet/dgsem_euler_noise_wave_packet_reference.csv"),
        help="CSV containing reference primitive variables.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("docs/results/1d/euler/noise_wave_packet/dgsem_euler_noise_wave_packet_metadata.csv"),
        help="CSV containing run metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/euler/noise_wave_packet/dgsem_euler_noise_wave_packet_pressure.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    numerical = pd.read_csv(args.numerical)
    reference = pd.read_csv(args.reference)
    meta = load_metadata(args.metadata)

    k0_values = sorted(numerical["k0"].unique())
    x_left = float(meta["x_left"])
    x_right = float(meta["x_right"])

    fig, axes = plt.subplots(
        len(k0_values), 1, figsize=(7.2, 8.0), dpi=220, sharex=True
    )
    if len(k0_values) == 1:
        axes = [axes]

    for ax, k0 in zip(axes, k0_values):
        numerical_case = numerical[numerical["k0"] == k0]
        reference_case = reference[reference["k0"] == k0]

        ax.plot(
            reference_case["x"],
            reference_case["pressure"],
            color="#000000",
            linewidth=1.15,
            linestyle="-",
            label="reference",
            zorder=4,
        )
        ax.plot(
            numerical_case["x"],
            numerical_case["pressure"],
            color="#4b5563",
            linewidth=0.85,
            linestyle=(0, (4, 3)),
            marker="s",
            markersize=2.1,
            markerfacecolor="white",
            markeredgecolor="#4b5563",
            markeredgewidth=0.65,
            label="DGSEM",
            zorder=3,
        )

        style_axis(ax, x_left, x_right)
        ax.text(
            0.015,
            0.88,
            rf"$k_0={k0:g}$",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=11,
        )
        ax.legend(
            loc="upper right",
            frameon=False,
            fontsize=9.2,
            handlelength=2.8,
            labelspacing=0.25,
        )

    axes[-1].set_xlabel(r"$x$", fontsize=12)

    caption = (
        f"Euler aerodynamic noise propagation, "
        f"N={int(float(meta['degree']))}, K={int(float(meta['num_elements']))}, "
        f"t={float(meta['time']):.4f}, CFL={float(meta['cfl']):.2f}, "
        f"epsilon={float(meta['epsilon']):.1e}."
    )
    fig.text(0.105, 0.012, caption, ha="left", va="bottom", fontsize=9.4, color="#111827")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
