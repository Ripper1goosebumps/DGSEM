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


VARIABLES = [
    ("rho", "Density"),
    ("u", "Velocity x"),
    ("v", "Velocity y"),
    ("p", "Pressure"),
]


def load_metadata(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def build_structured_fields(frame: pd.DataFrame, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grouped = (
        frame.assign(
            x_key=frame["x"].round(12),
            y_key=frame["y"].round(12),
        )
        .groupby(["x_key", "y_key"], as_index=False)
        .agg(
            {
                "x": "mean",
                "y": "mean",
                f"{prefix}_numerical": "mean",
                f"{prefix}_exact": "mean",
                f"{prefix}_error": "mean",
            }
        )
    )

    xs = np.sort(grouped["x"].unique())
    ys = np.sort(grouped["y"].unique())
    x_grid, y_grid = np.meshgrid(xs, ys)

    def pivot(name: str) -> np.ndarray:
        table = grouped.pivot_table(index="y", columns="x", values=name, aggfunc="mean")
        table = table.reindex(index=ys, columns=xs)
        return table.to_numpy()

    return (
        x_grid,
        y_grid,
        pivot(f"{prefix}_numerical"),
        pivot(f"{prefix}_exact"),
        pivot(f"{prefix}_error"),
    )


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label(label, fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D Euler isentropic-vortex numerical, exact, and error fields."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "docs/results/2d/euler/isentropic_vortex/"
            "dgsem2d_euler_isentropic_vortex_solution.csv"
        ),
        help="CSV file produced by examples/2d/euler/main_2d_euler_isentropic_vortex.cpp.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "docs/results/2d/euler/isentropic_vortex/"
            "dgsem2d_euler_isentropic_vortex_metadata.csv"
        ),
        help="Metadata CSV produced by examples/2d/euler/main_2d_euler_isentropic_vortex.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/euler/isentropic_vortex/"
            "dgsem2d_euler_isentropic_vortex_fields.png"
        ),
        help="Output image path.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if frame.empty:
        raise RuntimeError("2D Euler isentropic-vortex solution CSV is empty.")

    metadata = load_metadata(args.metadata)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    fig, axes = plt.subplots(4, 3, figsize=(12.5, 14.0), dpi=220, constrained_layout=True)

    for row, (prefix, label) in enumerate(VARIABLES):
        x_grid, y_grid, numerical, exact, error = build_structured_fields(frame, prefix)
        field_min = min(numerical.min(), exact.min())
        field_max = max(numerical.max(), exact.max())
        error_max = np.max(np.abs(error))
        if error_max == 0.0:
            error_max = 1.0e-16

        numerical_plot = axes[row, 0].pcolormesh(
            x_grid,
            y_grid,
            numerical,
            shading="auto",
            cmap="viridis",
            vmin=field_min,
            vmax=field_max,
        )
        exact_plot = axes[row, 1].pcolormesh(
            x_grid,
            y_grid,
            exact,
            shading="auto",
            cmap="viridis",
            vmin=field_min,
            vmax=field_max,
        )
        error_plot = axes[row, 2].pcolormesh(
            x_grid,
            y_grid,
            error,
            shading="auto",
            cmap="coolwarm",
            vmin=-error_max,
            vmax=error_max,
        )

        axes[row, 0].set_title(f"{label}: numerical", fontsize=11)
        axes[row, 1].set_title(f"{label}: exact", fontsize=11)
        axes[row, 2].set_title(f"{label}: error", fontsize=11)

        for column in range(3):
            ax = axes[row, column]
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(axis="both", labelsize=8)
            ax.grid(False)
            if row == len(VARIABLES) - 1:
                ax.set_xlabel("x", fontsize=10)
            if column == 0:
                ax.set_ylabel("y", fontsize=10)

        add_colorbar(fig, axes[row, 0], numerical_plot, prefix)
        add_colorbar(fig, axes[row, 1], exact_plot, prefix)
        add_colorbar(fig, axes[row, 2], error_plot, f"{prefix}_num - {prefix}_exact")

    fig.suptitle("DGSEM 2D Euler isentropic vortex", fontsize=15, y=1.01)

    if metadata is not None:
        caption = (
            f"N={int(metadata['degree'])}, "
            f"Nx={int(metadata['num_elements_x'])}, Ny={int(metadata['num_elements_y'])}, "
            f"t={metadata['time_end']:.3f}, "
            f"gamma={metadata['gamma']:.2f}, "
            f"chi={metadata['vortex_strength']:.2f}, "
            f"density L2={metadata['density_l2_error']:.3e}"
        )
        fig.text(0.5, -0.01, caption, ha="center", va="top", fontsize=10, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
