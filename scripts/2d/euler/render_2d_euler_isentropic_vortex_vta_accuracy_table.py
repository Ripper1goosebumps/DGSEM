#!/usr/bin/env python3
"""Render a report-ready side-by-side accuracy table for the VTA comparison."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dgsem-vta-table-mpl-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/dgsem-vta-table-xdg-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_2d_euler_isentropic_vortex_vta_report import MESH, OURS, PAPER


SCHEMES = (
    ("weak", "Weak Form"),
    ("fd", "Flux Differencing"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the isentropic-vortex reproduction as a three-line table."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/midterm/isentropic_vortex_vta_comparison"),
    )
    return parser.parse_args()


def observed_orders(errors: np.ndarray) -> list[float | None]:
    values: list[float | None] = [None]
    values.extend(
        float(math.log(errors[index - 1] / errors[index], 2.0))
        for index in range(1, len(errors))
    )
    return values


def format_error(value: float, *, paper: bool) -> str:
    return f"{value:.2E}" if paper else f"{value:.5E}"


def format_order(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": ["Songti SC", "Arial Unicode MS", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11.5,
            "text.color": "#111111",
            "savefig.facecolor": "white",
        }
    )

    # Column widths in drawing units: method, K, then four columns for each source.
    widths = [1.55, 0.82, 1.38, 0.82, 1.38, 0.82, 1.25, 0.82, 1.25, 0.82]
    edges = np.concatenate(([0.0], np.cumsum(widths)))
    centers = (edges[:-1] + edges[1:]) / 2.0
    table_width = float(edges[-1])

    fig, ax = plt.subplots(figsize=(14.2, 8.7))
    ax.set_xlim(0.0, table_width)
    ax.set_ylim(-1.35, 16.8)
    ax.axis("off")

    # Booktabs-style horizontal rules.
    ax.plot([0.0, table_width], [16.2, 16.2], color="#111111", linewidth=2.15)
    ax.plot([0.0, table_width], [14.0, 14.0], color="#111111", linewidth=1.05)
    ax.plot([0.0, table_width], [7.0, 7.0], color="#6B7280", linewidth=0.72)
    ax.plot([0.0, table_width], [0.0, 0.0], color="#111111", linewidth=2.15)

    # Group headers and partial rules beneath them.
    ax.text(centers[0], 15.15, "体积项", ha="center", va="center", fontsize=13.2)
    ax.text(centers[1], 15.15, r"网格 $K$", ha="center", va="center", fontsize=13.2)
    ax.text(
        (edges[2] + edges[6]) / 2.0,
        15.62,
        "本文计算（GLL(7)）",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
    )
    ax.text(
        (edges[6] + edges[10]) / 2.0,
        15.62,
        "VTA 论文结果",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
    )
    ax.plot(
        [edges[2] + 0.13, edges[6] - 0.13],
        [15.05, 15.05],
        color="#111111",
        linewidth=0.78,
    )
    ax.plot(
        [edges[6] + 0.13, edges[10] - 0.13],
        [15.05, 15.05],
        color="#111111",
        linewidth=0.78,
    )

    subheaders = (
        r"$L^2$ 误差",
        "阶数",
        r"$L^\infty$ 误差",
        "阶数",
        r"$L^2$ 误差",
        "阶数",
        r"$L^\infty$ 误差",
        "阶数",
    )
    for column, label in enumerate(subheaders, start=2):
        ax.text(centers[column], 14.50, label, ha="center", va="center", fontsize=11.8)

    row_index = 0
    for scheme_key, scheme_label in SCHEMES:
        ours_l2_orders = observed_orders(OURS[scheme_key]["l2"])
        ours_linf_orders = observed_orders(OURS[scheme_key]["linf"])
        paper_l2_orders = observed_orders(PAPER[scheme_key]["l2"])
        paper_linf_orders = observed_orders(PAPER[scheme_key]["linf"])

        for mesh_index, mesh in enumerate(MESH.astype(int)):
            y = 13.5 - row_index
            is_extension = mesh > 256
            weight = "bold" if is_extension else "normal"
            if mesh_index == 0:
                ax.text(
                    centers[0],
                    y,
                    scheme_label,
                    ha="center",
                    va="center",
                    fontsize=11.8,
                    fontweight="bold",
                )
            ax.text(
                centers[1],
                y,
                str(mesh),
                ha="center",
                va="center",
                fontsize=11.6,
                fontweight=weight,
            )

            ours_values = (
                format_error(float(OURS[scheme_key]["l2"][mesh_index]), paper=False),
                format_order(ours_l2_orders[mesh_index]),
                format_error(float(OURS[scheme_key]["linf"][mesh_index]), paper=False),
                format_order(ours_linf_orders[mesh_index]),
            )
            for offset, value in enumerate(ours_values, start=2):
                ax.text(
                    centers[offset],
                    y,
                    value,
                    ha="center",
                    va="center",
                    fontsize=10.9,
                    fontweight=weight,
                    family="DejaVu Serif",
                )

            if mesh_index < len(PAPER[scheme_key]["l2"]):
                paper_values = (
                    format_error(float(PAPER[scheme_key]["l2"][mesh_index]), paper=True),
                    format_order(paper_l2_orders[mesh_index]),
                    format_error(float(PAPER[scheme_key]["linf"][mesh_index]), paper=True),
                    format_order(paper_linf_orders[mesh_index]),
                )
                paper_color = "#111111"
            else:
                paper_values = ("--", "--", "--", "--")
                paper_color = "#777777"
            for offset, value in enumerate(paper_values, start=6):
                ax.text(
                    centers[offset],
                    y,
                    value,
                    ha="center",
                    va="center",
                    fontsize=10.9,
                    color=paper_color,
                    family="DejaVu Serif",
                )
            row_index += 1

    ax.text(
        0.0,
        -0.75,
        "注：K=512、1024 为本文新增密网格；论文数据截止于 K=256。",
        ha="left",
        va="center",
        fontsize=10.5,
        color="#444444",
    )

    stem = "isentropic_vortex_vta_accuracy_comparison_table"
    png_path = args.output_dir / f"{stem}.png"
    svg_path = args.output_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=360, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(png_path)
    print(svg_path)


if __name__ == "__main__":
    main()
