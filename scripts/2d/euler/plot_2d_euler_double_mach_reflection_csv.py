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


def build_structured_field(frame: pd.DataFrame, field_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped = (
        frame.assign(
            x_key=frame["x"].round(12),
            y_key=frame["y"].round(12),
        )
        .groupby(["x_key", "y_key"], as_index=False)
        .agg({"x": "mean", "y": "mean", field_name: "mean"})
    )

    xs = np.sort(grouped["x"].unique())
    ys = np.sort(grouped["y"].unique())
    x_grid, y_grid = np.meshgrid(xs, ys)

    table = grouped.pivot_table(index="y", columns="x", values=field_name, aggfunc="mean")
    table = table.reindex(index=ys, columns=xs)
    values = table.to_numpy()
    return x_grid, y_grid, values


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    weights = np.ones_like(nodes, dtype=float)
    for j in range(len(nodes)):
        diff = nodes[j] - np.delete(nodes, j)
        weights[j] = 1.0 / np.prod(diff)
    return weights


def barycentric_interpolation_matrix(nodes: np.ndarray, samples: np.ndarray) -> np.ndarray:
    weights = barycentric_weights(nodes)
    matrix = np.empty((len(samples), len(nodes)), dtype=float)

    for row, sample in enumerate(samples):
        exact_index = np.where(np.isclose(sample, nodes, rtol=0.0, atol=1.0e-14))[0]
        if exact_index.size > 0:
            matrix[row, :] = 0.0
            matrix[row, exact_index[0]] = 1.0
            continue

        terms = weights / (sample - nodes)
        matrix[row, :] = terms / np.sum(terms)

    return matrix


def reconstruct_interpolated_density(
    frame: pd.DataFrame,
    num_elements_x: int,
    num_elements_y: int,
    samples_per_element: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if samples_per_element < 1:
        raise ValueError("samples_per_element must be >= 1")

    sample_points_per_axis = samples_per_element + 1
    nx_total = num_elements_x * samples_per_element + 1
    ny_total = num_elements_y * samples_per_element + 1
    x_grid = np.zeros((ny_total, nx_total))
    y_grid = np.zeros((ny_total, nx_total))
    density_grid = np.zeros((ny_total, nx_total))

    grouped = {int(element): table.copy() for element, table in frame.groupby("element")}

    for element in range(num_elements_x * num_elements_y):
        local = grouped[element]
        x_nodes = np.sort(local["x"].unique())
        y_nodes = np.sort(local["y"].unique())
        nx_local = len(x_nodes)
        ny_local = len(y_nodes)

        table = local.pivot_table(index="y", columns="x", values="rho", aggfunc="mean")
        table = table.reindex(index=y_nodes, columns=x_nodes)
        nodal_density = table.to_numpy()

        sample_x = np.linspace(float(x_nodes[0]), float(x_nodes[-1]), sample_points_per_axis)
        sample_y = np.linspace(float(y_nodes[0]), float(y_nodes[-1]), sample_points_per_axis)
        interp_x = barycentric_interpolation_matrix(x_nodes, sample_x)
        interp_y = barycentric_interpolation_matrix(y_nodes, sample_y)
        dense_density = interp_y @ nodal_density @ interp_x.T
        dense_x, dense_y = np.meshgrid(sample_x, sample_y)

        ex = element % num_elements_x
        ey = element // num_elements_x
        x_slice = slice(ex * samples_per_element, ex * samples_per_element + sample_points_per_axis)
        y_slice = slice(ey * samples_per_element, ey * samples_per_element + sample_points_per_axis)

        x_grid[y_slice, x_slice] = dense_x
        y_grid[y_slice, x_slice] = dense_y
        density_grid[y_slice, x_slice] = dense_density

    return x_grid, y_grid, density_grid


def compute_schlieren(density: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    gradient_y, gradient_x = np.gradient(density, ys, xs, edge_order=2)
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    max_value = float(np.max(magnitude))
    if max_value <= 0.0:
        return np.ones_like(magnitude)
    normalized = magnitude / max_value
    return np.exp(-18.0 * normalized)


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.02)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label(label, fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D Euler double-Mach-reflection density and schlieren fields."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection/"
            "dgsem2d_euler_double_mach_reflection_solution.csv"
        ),
        help="CSV file produced by main_2d_euler_double_mach_reflection.cpp.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection/"
            "dgsem2d_euler_double_mach_reflection_metadata.csv"
        ),
        help="Metadata CSV produced by main_2d_euler_double_mach_reflection.cpp.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/results/2d/euler/double_mach_reflection/"
            "dgsem2d_euler_double_mach_reflection_overview.png"
        ),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--samples-per-element",
        type=int,
        default=12,
        help="Interpolated samples per element edge used for visualization.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if frame.empty:
        raise RuntimeError("2D Euler double-Mach-reflection solution CSV is empty.")

    metadata = load_metadata(args.metadata)
    if metadata is not None:
        num_elements_x = int(metadata["num_elements_x"])
        num_elements_y = int(metadata["num_elements_y"])
    else:
        num_elements_x = int(np.sqrt(frame["element"].nunique()))
        num_elements_y = frame["element"].nunique() // num_elements_x

    x_grid, y_grid, density = reconstruct_interpolated_density(
        frame, num_elements_x, num_elements_y, args.samples_per_element
    )
    xs = x_grid[0, :]
    ys = y_grid[:, 0]
    schlieren = compute_schlieren(density, xs, ys)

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

    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.3), dpi=220, constrained_layout=True)

    density_plot = axes[0].pcolormesh(
        x_grid,
        y_grid,
        density,
        shading="auto",
        cmap="turbo",
    )
    schlieren_plot = axes[1].pcolormesh(
        x_grid,
        y_grid,
        schlieren,
        shading="auto",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )

    titles = ["Density", "Schlieren-like density-gradient field"]
    colorbar_labels = [r"$\rho$", r"$\exp(-18 |\nabla \rho| / |\nabla \rho|_{\max})$"]

    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12)
        ax.set_xlim(float(xs[0]), float(xs[-1]))
        ax.set_ylim(float(ys[0]), float(ys[-1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x", fontsize=11)
        ax.set_ylabel("y", fontsize=11)
        ax.tick_params(axis="both", labelsize=9)
        ax.axvline(1.0 / 6.0, color="white" if ax is axes[1] else "black", linestyle="--", linewidth=0.9, alpha=0.9)

    add_colorbar(fig, axes[0], density_plot, colorbar_labels[0])
    add_colorbar(fig, axes[1], schlieren_plot, colorbar_labels[1])

    fig.suptitle("DGSEM 2D Euler double Mach reflection", fontsize=15)

    if metadata is not None:
        caption = (
            f"N={int(metadata['degree'])}, "
            f"Nx={int(metadata['num_elements_x'])}, Ny={int(metadata['num_elements_y'])}, "
            f"t={metadata['end_time']:.3f}, CFL={metadata['cfl']:.2f}, "
            f"steps={int(metadata['num_steps'])}, "
            f"min(rho)={metadata['min_density']:.3e}, "
            f"min(p)={metadata['min_pressure']:.3e}"
        )
        fig.text(0.5, -0.01, caption, ha="center", va="top", fontsize=10, color="#374151")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
