from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


RANK_STEM_PATTERN = re.compile(r"_rank\d+$")


def infer_output_path(rank_files: list[Path]) -> Path:
    if not rank_files:
        raise RuntimeError("Cannot infer output path without rank files.")

    first = rank_files[0]
    stem = RANK_STEM_PATTERN.sub("", first.stem)
    if stem == first.stem:
        raise RuntimeError(
            "Cannot infer merged output name. Pass --output explicitly."
        )
    return first.with_name(f"{stem}{first.suffix}")


def validate_matching_columns(frames: list[pd.DataFrame],
                              rank_files: list[Path]) -> None:
    reference_columns = list(frames[0].columns)
    for frame, path in zip(frames[1:], rank_files[1:]):
        columns = list(frame.columns)
        if columns != reference_columns:
            raise RuntimeError(
                "Rank boundary files have different columns.\n"
                f"Expected from {rank_files[0]}:\n  {reference_columns}\n"
                f"Found in {path}:\n  {columns}"
            )


def duplicate_preview(frame: pd.DataFrame) -> str:
    columns = [
        name
        for name in ["rank", "local_element", "global_element", "node", "x", "y"]
        if name in frame.columns
    ]
    if not columns:
        return frame.head(12).to_string(index=False)
    return frame.loc[:, columns].head(12).to_string(index=False)


def validate_unique_rows(frame: pd.DataFrame, unique_by: str) -> None:
    if unique_by == "none" or frame.empty:
        return

    if unique_by == "element-node":
        columns = ["global_element", "node"]
    elif unique_by == "element-node-rank":
        columns = ["rank", "global_element", "node"]
    else:
        raise RuntimeError(f"Unknown unique mode: {unique_by}")

    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise RuntimeError(
            f"Unique check '{unique_by}' requires columns: "
            + ", ".join(missing)
        )

    duplicates = frame.duplicated(columns, keep=False)
    if duplicates.any():
        raise RuntimeError(
            "Duplicate boundary entries found:\n"
            + duplicate_preview(frame.loc[duplicates])
        )


def read_rank_boundary_files(
    input_dir: Path, pattern: str
) -> tuple[pd.DataFrame, list[Path], int]:
    rank_files = sorted(input_dir.glob(pattern))
    if not rank_files:
        raise RuntimeError(f"No rank boundary files matched {input_dir / pattern}.")

    frames = [pd.read_csv(path) for path in rank_files]
    validate_matching_columns(frames, rank_files)
    nonempty_rank_files = sum(not frame.empty for frame in frames)
    merged = pd.concat(frames, ignore_index=True)
    return merged, rank_files, nonempty_rank_files


def sorted_boundary(frame: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    if frame.empty:
        return frame

    if sort_by == "spatial":
        columns = ["x", "y"]
    elif sort_by == "element":
        columns = ["global_element", "node"]
    elif sort_by == "rank":
        columns = ["rank", "local_element", "node"]
    else:
        raise RuntimeError(f"Unknown sort mode: {sort_by}")

    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise RuntimeError(
            f"Sort mode '{sort_by}' requires columns: " + ", ".join(missing)
        )

    for optional in ["global_element", "node", "rank", "local_element"]:
        if optional in frame.columns and optional not in columns:
            columns.append(optional)
    return frame.sort_values(columns).reset_index(drop=True)


def rank_summary(rank_files: list[Path], frame: pd.DataFrame) -> str:
    if "rank" not in frame.columns or frame.empty:
        return f"{len(rank_files)} rank files"
    ranks = sorted(int(rank) for rank in frame["rank"].unique())
    return ",".join(str(rank) for rank in ranks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge DGSEM 2D MPI per-rank boundary/wall CSV files. "
            "Ranks with header-only CSV files are allowed."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing per-rank boundary CSV files.",
    )
    parser.add_argument(
        "--rank-pattern",
        default="*_wall_rank*.csv",
        help="Glob pattern for per-rank boundary files inside --input-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Merged CSV path. If omitted, infer by removing _rankXXXX from "
            "the first rank filename."
        ),
    )
    parser.add_argument(
        "--sort-by",
        choices=["spatial", "element", "rank"],
        default="spatial",
        help="Sort merged rows by coordinates, global element/node, or rank.",
    )
    parser.add_argument(
        "--unique-by",
        choices=["element-node", "element-node-rank", "none"],
        default="element-node",
        help="Duplicate check to apply after merging.",
    )
    args = parser.parse_args()

    frame, rank_files, nonempty_rank_files = read_rank_boundary_files(
        args.input_dir, args.rank_pattern
    )
    validate_unique_rows(frame, args.unique_by)
    merged = sorted_boundary(frame, args.sort_by)

    output = args.output or infer_output_path(rank_files)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)

    print(f"rank_files={len(rank_files)}")
    print(f"nonempty_rank_files={nonempty_rank_files}")
    print(f"ranks_with_data={rank_summary(rank_files, merged)}")
    print(f"rows={len(merged)}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
