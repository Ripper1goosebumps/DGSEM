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
        description="Plot log-log convergence curves for the smooth Euler entropy-wave study."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/results/1d/euler/entropy_wave_convergence/euler_entropy_wave_convergence.csv"),
        help="CSV file produced by examples/1d/euler/convergence_study_euler_entropy_wave.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/1d/euler/entropy_wave_convergence/euler_entropy_wave_convergence_loglog.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    table = pd.read_csv(args.input)
    if table.empty:
        raise RuntimeError("Euler entropy-wave convergence CSV is empty.")

    table["h"] = 1.0 / table["num_elements"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.9, 6.3), dpi=180)

    styles = {
        1: {"color": "#1d4ed8", "marker": "s"},
        2: {"color": "#b91c1c", "marker": "o"},
        3: {"color": "#047857", "marker": "^"},
        4: {"color": "#7c3aed", "marker": "D"},
    }

    finest_orders: list[str] = []

    for degree in sorted(table["degree"].unique()):
        degree_table = table[table["degree"] == degree].sort_values("h", ascending=False)
        style = styles.get(int(degree), {"color": "#374151", "marker": "o"})

        ax.loglog(
            degree_table["h"],
            degree_table["density_l2_error"],
            color=style["color"],
            linewidth=1.6,
            marker=style["marker"],
            markersize=6.3,
            markerfacecolor="none",
            markeredgewidth=1.0,
            label=fr"$N={int(degree)}$ numerical",
        )

        expected_order = float(degree_table["expected_order"].iloc[-1])
        ref = reference_curve(
            degree_table["h"].to_numpy(),
            degree_table["h"].iloc[-1],
            degree_table["density_l2_error"].iloc[-1] * 2.0,
            expected_order,
        )
        ax.loglog(
            degree_table["h"],
            ref,
            color=style["color"],
            linestyle="--",
            linewidth=1.05,
            alpha=0.85,
            label=fr"Reference $O(h^{int(expected_order)})$ for $N={int(degree)}$",
        )

        observed = degree_table["observed_order"].dropna()
        if not observed.empty:
            finest_orders.append(fr"$N={int(degree)}$: {observed.iloc[-1]:.3f}")

    ax.set_xlabel(r"Mesh size $h$", fontsize=14)
    ax.set_ylabel(r"Density $L^2$ error", fontsize=14)
    ax.set_title("DGSEM Euler Smooth Entropy-Wave Convergence", fontsize=15)
    ax.tick_params(axis="both", which="both", labelsize=11, direction="in")
    ax.grid(True, which="major", color="#d1d5db", linewidth=0.8, alpha=0.75)
    ax.grid(True, which="minor", color="#e5e7eb", linewidth=0.5, alpha=0.55)
    ax.invert_xaxis()

    legend = ax.legend(
        loc="lower right",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=9.2,
        borderpad=0.65,
        handlelength=2.9,
        columnspacing=1.0,
    )
    legend.get_frame().set_edgecolor("#111827")
    legend.get_frame().set_linewidth(0.8)

    caption = "Finest observed orders: " + ", ".join(finest_orders)
    fig.text(0.11, 0.02, caption, ha="left", va="bottom", fontsize=10.3, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
