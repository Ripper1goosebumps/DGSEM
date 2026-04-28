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


def load_metadata(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def build_structured_fields(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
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
                "u_numerical": "mean",
                "u_exact": "mean",
                "error": "mean",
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

    return x_grid, y_grid, {
        "u_numerical": pivot("u_numerical"),
        "u_exact": pivot("u_exact"),
        "error": pivot("error"),
    }


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=9)
    colorbar.set_label(label, fontsize=10)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D linear-advection numerical, exact, and error fields."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/results/2d/advection/linear_advection/dgsem2d_linear_advection_solution.csv"),
        help="CSV file produced by examples/2d/advection/main_2d_linear_advection.cpp.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("docs/results/2d/advection/linear_advection/dgsem2d_linear_advection_metadata.csv"),
        help="Metadata CSV produced by examples/2d/advection/main_2d_linear_advection.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results/2d/advection/linear_advection/dgsem2d_linear_advection_solution.png"),
        help="Output image path.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if frame.empty:
        raise RuntimeError("2D linear-advection solution CSV is empty.")

    metadata = load_metadata(args.metadata)
    x_grid, y_grid, fields = build_structured_fields(frame)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=180, constrained_layout=True)

    field_min = min(fields["u_numerical"].min(), fields["u_exact"].min())
    field_max = max(fields["u_numerical"].max(), fields["u_exact"].max())
    error_max = np.max(np.abs(fields["error"]))

    numerical_plot = axes[0].pcolormesh(
        x_grid,
        y_grid,
        fields["u_numerical"],
        shading="auto",
        cmap="viridis",
        vmin=field_min,
        vmax=field_max,
    )
    exact_plot = axes[1].pcolormesh(
        x_grid,
        y_grid,
        fields["u_exact"],
        shading="auto",
        cmap="viridis",
        vmin=field_min,
        vmax=field_max,
    )
    error_plot = axes[2].pcolormesh(
        x_grid,
        y_grid,
        fields["error"],
        shading="auto",
        cmap="coolwarm",
        vmin=-error_max,
        vmax=error_max,
    )

    titles = ["Numerical solution", "Exact solution", "Error"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("x", fontsize=11)
        ax.set_ylabel("y", fontsize=11)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(False)

    add_colorbar(fig, axes[0], numerical_plot, "u")
    add_colorbar(fig, axes[1], exact_plot, "u")
    add_colorbar(fig, axes[2], error_plot, "u_num - u_exact")

    if metadata is not None:
        caption = (
            f"N={int(metadata['degree'])}, "
            f"Nx={int(metadata['num_elements_x'])}, Ny={int(metadata['num_elements_y'])}, "
            f"t={metadata['time_end']:.3f}, "
            f"velocity=({metadata['velocity_x']:.3f}, {metadata['velocity_y']:.3f}), "
            f"weighted L2={metadata['weighted_l2_error']:.3e}"
        )
        fig.suptitle("DGSEM 2D linear advection", fontsize=14, y=1.02)
        fig.text(0.5, -0.02, caption, ha="center", va="top", fontsize=10.0, color="#374151")
    else:
        fig.suptitle("DGSEM 2D linear advection", fontsize=14, y=1.02)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
