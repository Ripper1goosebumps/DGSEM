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
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = (
    Path.home()
    / "Desktop/dgsem_runs/flat_plate_boundary_layer_mpi/flat_plate_boundary_layer_mpi_t25"
)
DEFAULT_SOLUTION_PATTERN = "dgsem2d_navier_stokes_flat_plate_mpi_solution_rank*.csv"
DEFAULT_WALL_PATTERN = "dgsem2d_navier_stokes_flat_plate_mpi_wall_rank*.csv"
DEFAULT_PREFIX = "dgsem2d_navier_stokes_flat_plate_mpi"


def load_metadata(path: Path | None) -> pd.Series | None:
    if path is None or not path.exists():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def infer_metadata_path(input_dir: Path) -> Path | None:
    candidates = sorted(input_dir.glob("*_metadata.csv"))
    if len(candidates) == 1:
        return candidates[0]
    return None


def require_columns(frame: pd.DataFrame, names: list[str], label: str) -> None:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise RuntimeError(f"{label} is missing columns: {', '.join(missing)}.")


def read_rank_csvs(
    input_dir: Path, pattern: str, *, allow_empty_files: bool
) -> tuple[pd.DataFrame, list[Path], int]:
    paths = sorted(input_dir.glob(pattern))
    if not paths:
        raise RuntimeError(f"No rank CSV files matched {input_dir / pattern}.")

    frames: list[pd.DataFrame] = []
    reference_columns: list[str] | None = None
    nonempty_count = 0
    for path in paths:
        frame = pd.read_csv(path)
        columns = list(frame.columns)
        if reference_columns is None:
            reference_columns = columns
        elif columns != reference_columns:
            raise RuntimeError(
                "Rank CSV files have different columns.\n"
                f"Expected from {paths[0]}:\n  {reference_columns}\n"
                f"Found in {path}:\n  {columns}"
            )

        if frame.empty:
            if not allow_empty_files:
                raise RuntimeError(f"{path} is empty.")
            continue
        nonempty_count += 1
        frames.append(frame)

    if not frames:
        raise RuntimeError(f"All rank CSV files matched {pattern} are empty.")

    return pd.concat(frames, ignore_index=True), paths, nonempty_count


def x_profile(frame: pd.DataFrame, target_x: float) -> tuple[float, pd.DataFrame]:
    data = frame.assign(x_key=frame["x"].round(12), y_key=frame["y"].round(12))
    x_values = np.sort(data["x_key"].unique())
    selected_x = float(x_values[np.argmin(np.abs(x_values - target_x))])
    profile = (
        data[data["x_key"] == selected_x]
        .groupby("y_key", as_index=False)
        .agg(
            {
                "x": "mean",
                "y": "mean",
                "eta": "mean",
                "u": "mean",
                "u_blasius": "mean",
                "v": "mean",
                "v_blasius": "mean",
            }
        )
        .sort_values("eta")
    )
    return selected_x, profile


def wall_curve(frame: pd.DataFrame, metadata: pd.Series | None) -> pd.DataFrame:
    data = (
        frame.assign(x_key=frame["x"].round(12))
        .groupby("x_key", as_index=False)
        .agg({"x": "mean", "re_x": "mean", "cf": "mean", "cf_blasius": "mean"})
        .sort_values("x")
    )

    leading_edge_x = 0.0
    if metadata is not None and "leading_edge_x" in metadata.index:
        leading_edge_x = float(metadata["leading_edge_x"])

    min_x = leading_edge_x + 0.05
    data = data[
        (data["x"] >= min_x)
        & (data["re_x"] > 0.0)
        & (data["cf"] > 0.0)
        & (data["cf_blasius"] > 0.0)
    ]
    if data.empty:
        raise RuntimeError("No positive wall-friction samples remain after filtering.")
    return data


def blasius_markers(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    if len(frame) <= count:
        return frame
    indices = np.linspace(0, len(frame) - 1, count, dtype=int)
    return frame.iloc[np.unique(indices)]


def configure_profile_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(axis="both", which="major", direction="in", length=7, width=1.1)
    ax.tick_params(axis="both", which="minor", direction="in", length=3.5, width=0.75)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def configure_log_axis(ax: plt.Axes) -> None:
    configure_profile_axis(ax)
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=np.arange(1, 10)))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1, 10) + 0.5))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))


def save_u_profile(profile: pd.DataFrame, markers: pd.DataFrame, output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3.55), dpi=260)
    line_kwargs = {"color": "black", "linewidth": 0.95}
    marker_kwargs = {
        "facecolors": "white",
        "edgecolors": "black",
        "s": 22,
        "linewidths": 0.45,
        "marker": "s",
    }

    ax.plot(profile["eta"], profile["u_plus"], label="DGSEM MPI", **line_kwargs)
    ax.scatter(
        markers["eta"],
        markers["u_blasius_plus"],
        label="Blasius",
        **marker_kwargs,
    )
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$\eta$", fontsize=11)
    ax.set_ylabel(r"$u^+$", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="center right", fontsize=9, handlelength=3.6)
    configure_profile_axis(ax)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def save_v_profile(profile: pd.DataFrame, markers: pd.DataFrame, output: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3.55), dpi=260)
    line_kwargs = {"color": "black", "linewidth": 0.95}
    marker_kwargs = {
        "facecolors": "white",
        "edgecolors": "black",
        "s": 22,
        "linewidths": 0.45,
        "marker": "s",
    }

    ax.plot(profile["eta"], profile["v_plus"], label="DGSEM MPI", **line_kwargs)
    ax.scatter(
        markers["eta"],
        markers["v_blasius_plus"],
        label="Blasius",
        **marker_kwargs,
    )
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, max(0.9, 1.08 * float(profile["v_blasius_plus"].max())))
    ax.set_xlabel(r"$\eta$", fontsize=11)
    ax.set_ylabel(r"$v^+$", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="center right", fontsize=9, handlelength=3.6)
    configure_profile_axis(ax)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def save_cf_curve(
    wall_profile: pd.DataFrame, markers: pd.DataFrame, output: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 3.55), dpi=260)
    line_kwargs = {"color": "black", "linewidth": 0.95}
    marker_kwargs = {
        "facecolors": "white",
        "edgecolors": "black",
        "s": 22,
        "linewidths": 0.45,
        "marker": "s",
    }

    ax.loglog(
        wall_profile["re_x"],
        wall_profile["cf"],
        label="DGSEM MPI",
        **line_kwargs,
    )
    ax.scatter(
        markers["re_x"],
        markers["cf_blasius"],
        label="Blasius",
        **marker_kwargs,
    )
    ax.set_xlabel(r"$\log(Re_x)$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"$\log(C_f)$", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9, handlelength=3.6)
    configure_log_axis(ax)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot u+, v+, and C_f for MPI flat-plate boundary-layer rank CSVs."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--solution-pattern", default=DEFAULT_SOLUTION_PATTERN)
    parser.add_argument("--wall-pattern", default=DEFAULT_WALL_PATTERN)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--x-profile", type=float, default=0.5)
    parser.add_argument(
        "--plot",
        choices=["all", "u", "v", "cf"],
        default="all",
        help="Which figure to generate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    metadata_path = args.metadata or infer_metadata_path(input_dir)
    metadata = load_metadata(metadata_path)

    plt.rcParams.update(
        {
            "font.family": ["Songti SC", "serif"],
            "font.weight": "normal",
            "mathtext.fontset": "dejavuserif",
            "axes.unicode_minus": False,
            "axes.linewidth": 1.15,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    outputs: list[Path] = []
    if args.plot in {"all", "u", "v"}:
        solution, solution_paths, _ = read_rank_csvs(
            input_dir, args.solution_pattern, allow_empty_files=False
        )
        require_columns(
            solution,
            ["x", "y", "eta", "u", "u_blasius", "v", "v_blasius"],
            "solution rank output",
        )

        velocity_inf = 1.0
        density_inf = 1.0
        dynamic_viscosity = 1.0
        leading_edge_x = 0.0
        if metadata is not None:
            velocity_inf = float(metadata.get("velocity_inf", velocity_inf))
            density_inf = float(metadata.get("density_inf", density_inf))
            dynamic_viscosity = float(
                metadata.get("dynamic_viscosity", dynamic_viscosity)
            )
            leading_edge_x = float(metadata.get("leading_edge_x", leading_edge_x))

        selected_x, profile = x_profile(solution, args.x_profile)
        effective_x = max(selected_x - leading_edge_x, 1.0e-12)
        re_x_profile = density_inf * velocity_inf * effective_x / dynamic_viscosity
        v_scale = np.sqrt(re_x_profile) / velocity_inf

        profile = profile[profile["eta"] <= 10.0].copy()
        profile["u_plus"] = profile["u"] / velocity_inf
        profile["u_blasius_plus"] = profile["u_blasius"] / velocity_inf
        profile["v_plus"] = profile["v"] * v_scale
        profile["v_blasius_plus"] = profile["v_blasius"] * v_scale
        markers = blasius_markers(profile, 22)

        print(f"solution_rank_files={len(solution_paths)}")
        print(f"profile_x={selected_x:g}")
        if args.plot in {"all", "u"}:
            outputs.append(
                save_u_profile(
                    profile, markers, output_dir / f"{args.prefix}_u_plus_profile.png"
                )
            )
        if args.plot in {"all", "v"}:
            outputs.append(
                save_v_profile(
                    profile, markers, output_dir / f"{args.prefix}_v_plus_profile.png"
                )
            )

    if args.plot in {"all", "cf"}:
        wall, wall_paths, nonempty_wall_count = read_rank_csvs(
            input_dir, args.wall_pattern, allow_empty_files=True
        )
        require_columns(wall, ["x", "re_x", "cf", "cf_blasius"], "wall rank output")
        wall_profile = wall_curve(wall, metadata)
        cf_markers = blasius_markers(wall_profile, 18)
        print(f"wall_rank_files={len(wall_paths)}")
        print(f"nonempty_wall_rank_files={nonempty_wall_count}")
        outputs.append(
            save_cf_curve(
                wall_profile,
                cf_markers,
                output_dir / f"{args.prefix}_cf_curve.png",
            )
        )

    if metadata_path is not None:
        print(f"metadata={metadata_path}")
    for output in outputs:
        print(f"output={output}")


if __name__ == "__main__":
    main()
