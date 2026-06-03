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
from matplotlib.ticker import AutoMinorLocator
import pandas as pd


@dataclass(frozen=True)
class ProfileCase:
    title: str
    solution: Path
    metadata: Path
    output: Path
    numerical_color: str
    error_color: str


CASES = {
    "couette": ProfileCase(
        title="Couette flow",
        solution=Path(
            "docs/results/2d/navier_stokes/couette_flow/"
            "dgsem2d_navier_stokes_couette_flow_solution.csv"
        ),
        metadata=Path(
            "docs/results/2d/navier_stokes/couette_flow/"
            "dgsem2d_navier_stokes_couette_flow_metadata.csv"
        ),
        output=Path(
            "docs/results/2d/navier_stokes/couette_flow/"
            "dgsem2d_navier_stokes_couette_flow_profile.png"
        ),
        numerical_color="#1d4ed8",
        error_color="#be123c",
    ),
    "poiseuille": ProfileCase(
        title="Body-force Poiseuille flow",
        solution=Path(
            "docs/results/2d/navier_stokes/poiseuille_flow/"
            "dgsem2d_navier_stokes_poiseuille_flow_solution.csv"
        ),
        metadata=Path(
            "docs/results/2d/navier_stokes/poiseuille_flow/"
            "dgsem2d_navier_stokes_poiseuille_flow_metadata.csv"
        ),
        output=Path(
            "docs/results/2d/navier_stokes/poiseuille_flow/"
            "dgsem2d_navier_stokes_poiseuille_flow_profile.png"
        ),
        numerical_color="#047857",
        error_color="#b45309",
    ),
}


def load_metadata(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def channel_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.assign(y_key=frame["y"].round(13))
        .groupby("y_key", as_index=False)
        .agg(
            {
                "y": "mean",
                "u": "mean",
                "u_exact": "mean",
                "u_error": "mean",
            }
        )
        .sort_values("y")
    )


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
        f"L2={metadata['velocity_x_l2_error']:.3e}, "
        f"Linf={metadata['velocity_x_linf_error']:.3e}"
    )


def configure_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=9)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major", color="#d1d5db", linewidth=0.55)
    ax.grid(True, which="minor", color="#e5e7eb", linewidth=0.35, alpha=0.75)


def plot_case(case: ProfileCase) -> Path:
    frame = pd.read_csv(case.solution)
    if frame.empty:
        raise RuntimeError(f"{case.solution} is empty.")
    profile = channel_profile(frame)
    metadata = load_metadata(case.metadata)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 1.0,
        }
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(10.2, 4.6), dpi=220, constrained_layout=True
    )

    axes[0].scatter(
        frame["u"],
        frame["y"],
        s=8.0,
        color=case.numerical_color,
        alpha=0.16,
        linewidths=0.0,
        label="nodal numerical",
    )
    axes[0].plot(
        profile["u"],
        profile["y"],
        color=case.numerical_color,
        linewidth=2.0,
        label="numerical mean over x",
    )
    axes[0].plot(
        profile["u_exact"],
        profile["y"],
        color="#111827",
        linewidth=1.45,
        linestyle="--",
        label="exact",
    )
    axes[0].set_xlabel("u", fontsize=10)
    axes[0].set_ylabel("y", fontsize=10)
    axes[0].set_title("Velocity profile", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8, loc="best")

    axes[1].scatter(
        frame["u_error"],
        frame["y"],
        s=8.0,
        color=case.error_color,
        alpha=0.16,
        linewidths=0.0,
        label="nodal error",
    )
    axes[1].plot(
        profile["u_error"],
        profile["y"],
        color=case.error_color,
        linewidth=2.0,
        label="mean over x",
    )
    axes[1].axvline(0.0, color="#111827", linewidth=0.9, linestyle="--")
    axes[1].set_xlabel("u - u_exact", fontsize=10)
    axes[1].set_ylabel("y", fontsize=10)
    axes[1].set_title("Velocity error", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8, loc="best")

    for ax in axes:
        configure_axis(ax)
        ax.set_ylim(frame["y"].min(), frame["y"].max())

    fig.suptitle(
        f"DGSEM 2D Navier-Stokes: {case.title}\n{subtitle(metadata, frame)}",
        fontsize=13,
        y=1.05,
    )

    case.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(case.output, bbox_inches="tight")
    plt.close(fig)
    return case.output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Couette/Poiseuille velocity profile comparisons."
    )
    parser.add_argument(
        "--case",
        choices=["all", *CASES.keys()],
        default="all",
        help="Which channel-flow profile to plot.",
    )
    args = parser.parse_args()

    selected_cases = CASES.values() if args.case == "all" else [CASES[args.case]]
    for case in selected_cases:
        print(plot_case(case))


if __name__ == "__main__":
    main()
