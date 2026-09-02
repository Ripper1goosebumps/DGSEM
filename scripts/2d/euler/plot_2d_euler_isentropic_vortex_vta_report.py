#!/usr/bin/env python3
"""Create a report-ready comparison with the VTA isentropic-vortex results."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-vta-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter


MESH = np.asarray([16, 32, 64, 128, 256, 512, 1024], dtype=float)
PAPER_MESH = MESH[:5]

# Trixi-compatible GLL(7) error analysis from the MPI reproduction run.
OURS = {
    "weak": {
        "l2": np.asarray(
            [
                1.6295292e-3,
                1.8642094e-4,
                1.5452863e-5,
                9.9025859e-7,
                5.8050450e-8,
                3.3767176e-9,
                2.2538396e-10,
            ]
        ),
        "linf": np.asarray(
            [
                1.7808462e-2,
                2.4331759e-3,
                3.8424850e-4,
                2.4931867e-5,
                2.0598605e-6,
                1.9802146e-7,
                2.0996518e-8,
            ]
        ),
    },
    "fd": {
        "l2": np.asarray(
            [
                4.4368551e-4,
                3.9037529e-5,
                3.7977875e-6,
                2.6284202e-7,
                1.6855946e-8,
                1.0110534e-9,
                6.7544542e-11,
            ]
        ),
        "linf": np.asarray(
            [
                6.1823356e-3,
                7.5834291e-4,
                1.1812037e-4,
                8.1009356e-6,
                8.1947551e-7,
                7.8605434e-8,
                7.6977267e-9,
            ]
        ),
    },
}

# Rounded values distributed with the VTA paper's plotting material.
PAPER = {
    "weak": {
        "l2": np.asarray([1.63e-3, 1.86e-4, 1.55e-5, 9.90e-7, 5.81e-8]),
        "linf": np.asarray([1.78e-2, 2.43e-3, 3.84e-4, 2.49e-5, 2.06e-6]),
    },
    "fd": {
        "l2": np.asarray([4.44e-4, 3.90e-5, 3.80e-6, 2.63e-7, 1.69e-8]),
        "linf": np.asarray([6.18e-3, 7.58e-4, 1.18e-4, 8.10e-6, 8.19e-7]),
    },
}

SCHEMES = {
    "weak": {"label": "Weak form", "color": "#D97706", "marker": "s"},
    "fd": {"label": "Flux differencing", "color": "#1769AA", "marker": "o"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the VTA paper reproduction and the 512/1024 extensions."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/midterm/isentropic_vortex_vta_comparison"),
    )
    return parser.parse_args()


def relative_difference_percent(scheme: str, norm: str) -> np.ndarray:
    return (OURS[scheme][norm][:5] / PAPER[scheme][norm] - 1.0) * 100.0


def observed_order(errors: np.ndarray) -> np.ndarray:
    return np.log(errors[:-1] / errors[1:]) / math.log(2.0)


def configure_convergence_axis(
    ax: plt.Axes,
    *,
    norm: str,
    title: str,
    y_limits: tuple[float, float],
    reference_anchor: float,
) -> None:
    extension_boundary = math.sqrt(256.0 * 512.0)
    ax.axvspan(
        extension_boundary,
        1300.0,
        color="#E5E7EB",
        alpha=0.55,
        linewidth=0.0,
        zorder=0,
    )
    ax.axvline(
        extension_boundary,
        color="#6B7280",
        linewidth=0.8,
        linestyle=(0, (2.0, 2.5)),
        zorder=1,
    )

    for scheme, style in SCHEMES.items():
        # Plot the larger open paper markers first. The smaller reproduction
        # markers remain visible inside them when the values coincide.
        ax.plot(
            PAPER_MESH,
            PAPER[scheme][norm],
            linestyle="none",
            marker=style["marker"],
            markersize=8.6,
            markerfacecolor="white",
            markeredgecolor=style["color"],
            markeredgewidth=1.35,
            zorder=3,
        )
        ax.plot(
            MESH,
            OURS[scheme][norm],
            color=style["color"],
            linewidth=1.65,
            marker=style["marker"],
            markersize=4.2,
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.35,
            zorder=4,
        )

    reference_x = np.asarray([32.0, 256.0])
    reference_y = reference_anchor * (reference_x / reference_x[0]) ** (-4.0)
    ax.plot(
        reference_x,
        reference_y,
        color="#111827",
        linewidth=1.05,
        linestyle=(0, (4.0, 2.8)),
        zorder=2,
    )
    ax.text(
        39.0,
        reference_anchor * 1.05,
        r"$\mathcal{O}(K^{-4})$",
        fontsize=9.4,
        color="#111827",
        ha="left",
        va="top",
    )

    ax.text(
        math.sqrt(512.0 * 1024.0),
        y_limits[1] / 2.2,
        "Additional\nmeshes",
        fontsize=8.8,
        color="#4B5563",
        ha="center",
        va="top",
    )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(13.5, 1250.0)
    ax.set_ylim(*y_limits)
    ax.set_xticks(MESH)
    ax.set_xticklabels([str(int(value)) for value in MESH])
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.75)
    ax.grid(which="minor", axis="y", color="#E5E7EB", linewidth=0.42, alpha=0.5)
    ax.set_title(title, loc="left", fontsize=11.2, fontweight="bold", pad=8.0)
    ax.set_xlabel(r"Elements per direction, $K_x=K_y$")
    ax.set_ylabel("Density error")
    ax.tick_params(which="both", direction="in", top=True, right=True)


def write_data_csv(path: Path) -> None:
    fieldnames = [
        "scheme",
        "mesh",
        "ours_l2",
        "ours_linf",
        "paper_l2",
        "paper_linf",
        "ours_l2_order",
        "ours_linf_order",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scheme in SCHEMES:
            l2_orders = observed_order(OURS[scheme]["l2"])
            linf_orders = observed_order(OURS[scheme]["linf"])
            for index, mesh in enumerate(MESH.astype(int)):
                writer.writerow(
                    {
                        "scheme": SCHEMES[scheme]["label"],
                        "mesh": mesh,
                        "ours_l2": f"{OURS[scheme]['l2'][index]:.10e}",
                        "ours_linf": f"{OURS[scheme]['linf'][index]:.10e}",
                        "paper_l2": (
                            f"{PAPER[scheme]['l2'][index]:.10e}" if index < 5 else ""
                        ),
                        "paper_linf": (
                            f"{PAPER[scheme]['linf'][index]:.10e}"
                            if index < 5
                            else ""
                        ),
                        "ours_l2_order": (
                            f"{l2_orders[index - 1]:.6f}" if index > 0 else ""
                        ),
                        "ours_linf_order": (
                            f"{linf_orders[index - 1]:.6f}" if index > 0 else ""
                        ),
                    }
                )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "font.size": 9.6,
            "axes.linewidth": 0.85,
            "axes.edgecolor": "#111827",
            "axes.labelcolor": "#111827",
            "text.color": "#111827",
            "xtick.color": "#111827",
            "ytick.color": "#111827",
            "savefig.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(11.2, 7.25))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(3.15, 1.2),
        left=0.075,
        right=0.985,
        bottom=0.095,
        top=0.80,
        wspace=0.22,
        hspace=0.48,
    )
    ax_l2 = fig.add_subplot(grid[0, 0])
    ax_linf = fig.add_subplot(grid[0, 1])
    ax_difference = fig.add_subplot(grid[1, :])

    configure_convergence_axis(
        ax_l2,
        norm="l2",
        title=r"(a) Domain-normalized RMS $L^2$ error",
        y_limits=(3.0e-11, 3.5e-3),
        reference_anchor=8.0e-4,
    )
    configure_convergence_axis(
        ax_linf,
        norm="linf",
        title=r"(b) Pointwise $L^\infty$ error",
        y_limits=(3.0e-9, 4.0e-2),
        reference_anchor=1.35e-2,
    )

    difference_styles = {
        ("weak", "l2"): {"marker": "s", "linestyle": "-"},
        ("weak", "linf"): {"marker": "^", "linestyle": (0, (3.0, 2.0))},
        ("fd", "l2"): {"marker": "o", "linestyle": "-"},
        ("fd", "linf"): {"marker": "D", "linestyle": (0, (3.0, 2.0))},
    }
    max_difference = 0.0
    for (scheme, norm), line_style in difference_styles.items():
        values = relative_difference_percent(scheme, norm)
        max_difference = max(max_difference, float(np.max(np.abs(values))))
        ax_difference.plot(
            PAPER_MESH,
            values,
            color=SCHEMES[scheme]["color"],
            linewidth=1.2,
            linestyle=line_style["linestyle"],
            marker=line_style["marker"],
            markersize=4.3,
            markerfacecolor="white" if norm == "linf" else SCHEMES[scheme]["color"],
            markeredgecolor=SCHEMES[scheme]["color"],
            markeredgewidth=0.9,
            label=f"{SCHEMES[scheme]['label']}, " + (r"$L^2$" if norm == "l2" else r"$L^\infty$"),
        )

    ax_difference.axhline(0.0, color="#374151", linewidth=0.8)
    ax_difference.set_xscale("log", base=2)
    ax_difference.set_xlim(13.5, 300.0)
    ax_difference.set_ylim(-0.36, 0.38)
    ax_difference.set_xticks(PAPER_MESH)
    ax_difference.set_xticklabels([str(int(value)) for value in PAPER_MESH])
    ax_difference.set_yticks([-0.3, -0.15, 0.0, 0.15, 0.3])
    ax_difference.grid(axis="y", color="#D1D5DB", linewidth=0.65, alpha=0.8)
    ax_difference.set_title(
        "(c) Relative difference on common meshes; paper values are rounded",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=7.0,
    )
    ax_difference.set_xlabel(r"Elements per direction, $K_x=K_y$")
    ax_difference.set_ylabel("Relative difference [%]")
    ax_difference.tick_params(which="both", direction="in", top=True, right=True)
    ax_difference.legend(
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=7.9,
        handlelength=2.5,
        columnspacing=1.2,
        borderaxespad=0.35,
    )
    ax_difference.text(
        0.018,
        0.84,
        rf"max $|\delta|$ = {max_difference:.3f}%",
        transform=ax_difference.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color="#374151",
    )

    scheme_and_source_legend = [
        Line2D(
            [0],
            [0],
            color=SCHEMES["weak"]["color"],
            linewidth=1.7,
            marker="s",
            markersize=5.0,
            label="Weak form",
        ),
        Line2D(
            [0],
            [0],
            color=SCHEMES["fd"]["color"],
            linewidth=1.7,
            marker="o",
            markersize=5.0,
            label="Flux differencing",
        ),
        Line2D(
            [0],
            [0],
            color="#111827",
            linewidth=1.5,
            marker="o",
            markerfacecolor="#111827",
            markersize=4.3,
            label="This work: filled marker + line",
        ),
        Line2D(
            [0],
            [0],
            color="#111827",
            linewidth=0.0,
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.3,
            markersize=8.0,
            label="Paper: open marker",
        ),
    ]

    fig.suptitle(
        r"DGSEM isentropic-vortex density-error convergence ($p=3$)",
        fontsize=15.0,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.932,
        r"Reproduction on $K=16$-$256$ and extension to $K=512,1024$",
        ha="center",
        va="center",
        fontsize=10.3,
        color="#4B5563",
    )
    fig.legend(
        handles=scheme_and_source_legend,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9.0,
        handlelength=2.6,
        columnspacing=1.8,
        bbox_to_anchor=(0.5, 0.895),
    )

    stem = "isentropic_vortex_vta_reproduction_and_extension"
    png_path = args.output_dir / f"{stem}.png"
    svg_path = args.output_dir / f"{stem}.svg"
    csv_path = args.output_dir / f"{stem}_data.csv"
    fig.savefig(png_path, dpi=360, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    write_data_csv(csv_path)

    print(png_path)
    print(svg_path)
    print(csv_path)
    print(f"max_abs_relative_difference_percent={max_difference:.9f}")


if __name__ == "__main__":
    main()
