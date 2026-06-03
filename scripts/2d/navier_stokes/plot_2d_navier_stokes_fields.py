from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

cache_dir = Path.cwd() / ".matplotlib-cache"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PlotCase:
    title: str
    solution: Path
    metadata: Path
    output: Path


CASES = {
    "periodic_viscous_vortex": PlotCase(
        title="Periodic viscous vortex",
        solution=Path(
            "docs/results/2d/navier_stokes/periodic_viscous_vortex/"
            "dgsem2d_navier_stokes_periodic_viscous_vortex_solution.csv"
        ),
        metadata=Path(
            "docs/results/2d/navier_stokes/periodic_viscous_vortex/"
            "dgsem2d_navier_stokes_periodic_viscous_vortex_metadata.csv"
        ),
        output=Path(
            "docs/results/2d/navier_stokes/periodic_viscous_vortex/"
            "dgsem2d_navier_stokes_periodic_viscous_vortex_fields.png"
        ),
    ),
    "taylor_green_vortex": PlotCase(
        title="Taylor-Green vortex",
        solution=Path(
            "docs/results/2d/navier_stokes/taylor_green_vortex/"
            "dgsem2d_navier_stokes_taylor_green_vortex_solution.csv"
        ),
        metadata=Path(
            "docs/results/2d/navier_stokes/taylor_green_vortex/"
            "dgsem2d_navier_stokes_taylor_green_vortex_metadata.csv"
        ),
        output=Path(
            "docs/results/2d/navier_stokes/taylor_green_vortex/"
            "dgsem2d_navier_stokes_taylor_green_vortex_fields.png"
        ),
    ),
}


FIELDS = [
    ("rho", "Density", "viridis"),
    ("p", "Pressure", "magma"),
    ("speed", "Velocity magnitude", "plasma"),
    ("mach", "Mach number", "cividis"),
]


def load_metadata(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def build_structured_fields(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    grouped = (
        frame.assign(
            speed=np.hypot(frame["u"], frame["v"]),
            x_key=frame["x"].round(13),
            y_key=frame["y"].round(13),
        )
        .groupby(["x_key", "y_key"], as_index=False)
        .agg(
            {
                "x": "mean",
                "y": "mean",
                "rho": "mean",
                "p": "mean",
                "speed": "mean",
                "mach": "mean",
            }
        )
    )

    x_keys = np.sort(grouped["x_key"].unique())
    y_keys = np.sort(grouped["y_key"].unique())

    def pivot(name: str) -> np.ndarray:
        table = grouped.pivot_table(
            index="y_key", columns="x_key", values=name, aggfunc="mean"
        )
        table = table.reindex(index=y_keys, columns=x_keys)
        if table.isna().any().any():
            raise RuntimeError(f"Missing nodes while building {name} grid.")
        return table.to_numpy()

    fields = {name: pivot(name) for name, _, _ in FIELDS}
    fields["x"] = pivot("x")
    fields["y"] = pivot("y")
    return fields


def add_colorbar(fig: plt.Figure, ax: plt.Axes, artist, label: str) -> None:
    colorbar = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.025)
    formatter = ScalarFormatter(useOffset=False, useMathText=False)
    formatter.set_powerlimits((-4, 5))
    colorbar.formatter = formatter
    colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label(label, fontsize=9)


def levels_for(values: np.ndarray) -> np.ndarray:
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if np.isclose(vmin, vmax):
        width = max(abs(vmin), 1.0) * 1.0e-12
        vmin -= width
        vmax += width
    return np.linspace(vmin, vmax, 48)


def subtitle(metadata: pd.Series | None, frame: pd.DataFrame) -> str:
    time_value = float(frame["time"].iloc[0])
    if metadata is None:
        return f"t={time_value:.4g}"
    return (
        f"N={int(metadata['degree'])}, "
        f"Nx={int(metadata['num_elements_x'])}, "
        f"Ny={int(metadata['num_elements_y'])}, "
        f"t={time_value:.4g}, "
        f"mu={metadata['dynamic_viscosity']:.3g}, "
        f"Pr={metadata['prandtl']:.3g}"
    )


def plot_case(case: PlotCase) -> Path:
    frame = pd.read_csv(case.solution)
    if frame.empty:
        raise RuntimeError(f"{case.solution} is empty.")

    fields = build_structured_fields(frame)
    metadata = load_metadata(case.metadata)
    x_grid = fields["x"]
    y_grid = fields["y"]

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
    plt.style.use("seaborn-v0_8-white")

    fig, axes = plt.subplots(
        2, 2, figsize=(10.6, 8.4), dpi=220, constrained_layout=True
    )
    axes = axes.ravel()

    for ax, (field_name, label, cmap) in zip(axes, FIELDS):
        values = fields[field_name]
        levels = levels_for(values)
        artist = ax.contourf(
            x_grid, y_grid, values, levels=levels, cmap=cmap, extend="both"
        )
        ax.contour(
            x_grid,
            y_grid,
            values,
            levels=levels[::4],
            colors="black",
            linewidths=0.22,
            alpha=0.35,
        )
        add_colorbar(fig, ax, artist, label)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("x", fontsize=10)
        ax.set_ylabel("y", fontsize=10)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(False)

    fig.suptitle(
        f"DGSEM 2D Navier-Stokes: {case.title}\n{subtitle(metadata, frame)}",
        fontsize=13,
        y=1.02,
    )

    case.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(case.output, bbox_inches="tight")
    plt.close(fig)
    return case.output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot DGSEM 2D Navier-Stokes example fields."
    )
    parser.add_argument(
        "--case",
        choices=["all", *CASES.keys()],
        default="all",
        help="Which built-in Navier-Stokes example to plot.",
    )
    args = parser.parse_args()

    selected_cases = CASES.values() if args.case == "all" else [CASES[args.case]]
    for case in selected_cases:
        print(plot_case(case))


if __name__ == "__main__":
    main()
