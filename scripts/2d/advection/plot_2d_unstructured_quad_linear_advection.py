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
import matplotlib.tri as mtri
import numpy as np
import pandas as pd


def load_metadata(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def unique_nodes(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.assign(x_key=frame["x"].round(13), y_key=frame["y"].round(13))
        .groupby(["x_key", "y_key"], as_index=False)
        .agg(
            {
                "x": "mean",
                "y": "mean",
                "u_numerical": "mean",
                "u_exact": "mean",
                "error": "mean",
            }
        )
    )
    return grouped


def draw_edges(ax: plt.Axes, edges: pd.DataFrame, color: str = "0.15") -> None:
    for _, edge in edges.iterrows():
        ax.plot(
            [edge["x0"], edge["x1"]],
            [edge["y0"], edge["y1"]],
            color=color,
            linewidth=0.35,
            alpha=0.72,
            zorder=4,
        )


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label(label, fontsize=9)


def tricontour_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    triangulation: mtri.Triangulation,
    values: np.ndarray,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    colorbar_label: str,
) -> None:
    levels = np.linspace(vmin, vmax, 41)
    artist = ax.tricontourf(triangulation, values, levels=levels, cmap=cmap, extend="both")
    add_colorbar(fig, ax, artist, colorbar_label)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot the 2D unstructured-quad linear-advection DGSEM example."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "docs/results/2d/advection/unstructured_quad_linear_advection/solution.csv"
        ),
        help="Solution CSV produced by the C++ unstructured quad example.",
    )
    parser.add_argument(
        "--edges",
        type=Path,
        default=Path(
            "docs/results/2d/advection/unstructured_quad_linear_advection/mesh_edges.csv"
        ),
        help="Mesh-edge CSV produced by the C++ unstructured quad example.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "docs/results/2d/advection/unstructured_quad_linear_advection/metadata.csv"
        ),
        help="Metadata CSV produced by the C++ unstructured quad example.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/advection/unstructured_quad_linear_advection/solution.png"
        ),
        help="Output image path.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    edges = pd.read_csv(args.edges)
    metadata = load_metadata(args.metadata)
    nodes = unique_nodes(frame)

    x = nodes["x"].to_numpy()
    y = nodes["y"].to_numpy()
    triangulation = mtri.Triangulation(x, y)

    u_numerical = nodes["u_numerical"].to_numpy()
    u_exact = nodes["u_exact"].to_numpy()
    error = nodes["error"].to_numpy()

    field_min = min(float(u_numerical.min()), float(u_exact.min()))
    field_max = max(float(u_numerical.max()), float(u_exact.max()))
    error_max = max(float(np.max(np.abs(error))), 1.0e-14)

    plt.style.use("seaborn-v0_8-white")
    fig, axes = plt.subplots(
        2, 2, figsize=(11.0, 8.5), dpi=220, constrained_layout=True
    )
    axes = axes.ravel()

    draw_edges(axes[0], edges)
    axes[0].scatter(x, y, s=3.0, facecolors="none", edgecolors="#1d4ed8", linewidths=0.25)
    axes[0].set_title("Unstructured quadrilateral mesh", fontsize=11)
    axes[0].set_xlabel("x", fontsize=10)
    axes[0].set_ylabel("y", fontsize=10)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].tick_params(axis="both", labelsize=8)
    axes[0].grid(False)

    tricontour_panel(
        fig,
        axes[1],
        triangulation,
        u_numerical,
        "Numerical solution",
        "viridis",
        field_min,
        field_max,
        "u",
    )
    tricontour_panel(
        fig,
        axes[2],
        triangulation,
        u_exact,
        "Exact solution",
        "viridis",
        field_min,
        field_max,
        "u",
    )
    tricontour_panel(
        fig,
        axes[3],
        triangulation,
        error,
        "Pointwise error",
        "coolwarm",
        -error_max,
        error_max,
        "u_num - u_exact",
    )

    for ax in axes[1:]:
        draw_edges(ax, edges, color="0.22")

    title = "DGSEM 2D linear advection on an unstructured quadrilateral mesh"
    if metadata is not None:
        subtitle = (
            f"N={int(metadata['degree'])}, "
            f"Kx={int(metadata['num_elements_x'])}, Ky={int(metadata['num_elements_y'])}, "
            f"t={metadata['time_end']:.3f}, CFL={metadata['cfl']:.3f}, "
            f"L2={metadata['weighted_l2_error']:.3e}, "
            f"Linf={metadata['linf_error']:.3e}"
        )
        fig.suptitle(title + "\n" + subtitle, fontsize=12, y=1.03)
    else:
        fig.suptitle(title, fontsize=12, y=1.03)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
