from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


RANK_STEM_PATTERN = re.compile(r"_rank\d+$")


def read_metadata(path: Path | None) -> pd.Series | None:
    if path is None or not path.exists():
        return None
    metadata = pd.read_csv(path)
    if metadata.empty:
        return None
    return metadata.iloc[0]


def infer_metadata_path(input_dir: Path) -> Path | None:
    candidates = sorted(input_dir.glob("*_metadata.csv"))
    if len(candidates) == 1:
        return candidates[0]
    return None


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
                "Rank solution files have different columns.\n"
                f"Expected from {rank_files[0]}:\n  {reference_columns}\n"
                f"Found in {path}:\n  {columns}"
            )


def duplicate_preview(frame: pd.DataFrame) -> str:
    columns = [
        name
        for name in ["rank", "local_element", "global_element", "node", "x", "y"]
        if name in frame.columns
    ]
    return frame.loc[:, columns].head(12).to_string(index=False)


def validate_required_columns(frame: pd.DataFrame) -> None:
    required = {"global_element", "node"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise RuntimeError(
            "Merged MPI rank solution is missing required columns: "
            + ", ".join(missing)
        )


def expected_node_count(metadata: pd.Series | None) -> int | None:
    if metadata is None:
        return None
    if "global_elements" not in metadata or "degree" not in metadata:
        return None
    degree = int(metadata["degree"])
    elements = int(metadata["global_elements"])
    return elements * (degree + 1) * (degree + 1)


def validate_solution_size(frame: pd.DataFrame,
                           metadata: pd.Series | None) -> None:
    expected = expected_node_count(metadata)
    if expected is None:
        return
    if len(frame) != expected:
        raise RuntimeError(
            f"Expected {expected} solution nodes from metadata, found {len(frame)}."
        )


def read_rank_solutions(input_dir: Path, pattern: str) -> tuple[pd.DataFrame, list[Path]]:
    rank_files = sorted(input_dir.glob(pattern))
    if not rank_files:
        raise RuntimeError(f"No rank solution files matched {input_dir / pattern}.")

    frames = []
    for path in rank_files:
        frame = pd.read_csv(path)
        if frame.empty:
            raise RuntimeError(f"{path} is empty.")
        frames.append(frame)

    validate_matching_columns(frames, rank_files)
    merged = pd.concat(frames, ignore_index=True)
    validate_required_columns(merged)

    duplicate_nodes = merged.duplicated(["global_element", "node"], keep=False)
    if duplicate_nodes.any():
        raise RuntimeError(
            "Duplicate global element/node entries found in rank output:\n"
            + duplicate_preview(merged.loc[duplicate_nodes])
        )

    return merged, rank_files


def sorted_solution(frame: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    if sort_by == "spatial":
        missing = [name for name in ["x", "y"] if name not in frame.columns]
        if missing:
            raise RuntimeError(
                "Spatial sorting requires columns: " + ", ".join(missing)
            )
        columns = ["x", "y", "global_element", "node"]
    else:
        columns = ["global_element", "node"]

    for optional in ["rank", "local_element"]:
        if optional in frame.columns and optional not in columns:
            columns.append(optional)
    return frame.sort_values(columns).reset_index(drop=True)


def rank_summary(frame: pd.DataFrame) -> str:
    if "rank" not in frame.columns:
        return "rank column not present"
    ranks = sorted(int(rank) for rank in frame["rank"].unique())
    return ",".join(str(rank) for rank in ranks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge DGSEM 2D MPI per-rank solution CSV files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing per-rank solution CSV files.",
    )
    parser.add_argument(
        "--rank-pattern",
        default="*_solution_rank*.csv",
        help="Glob pattern for per-rank solution files inside --input-dir.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help=(
            "Optional metadata CSV. If omitted, the script uses the only "
            "*_metadata.csv file in --input-dir when there is exactly one."
        ),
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
        choices=["element", "spatial"],
        default="element",
        help="Sort merged rows by global element/node or by x/y coordinates.",
    )
    args = parser.parse_args()

    frame, rank_files = read_rank_solutions(args.input_dir, args.rank_pattern)
    metadata_path = args.metadata or infer_metadata_path(args.input_dir)
    metadata = read_metadata(metadata_path)
    validate_solution_size(frame, metadata)

    merged = sorted_solution(frame, args.sort_by)
    output = args.output or infer_output_path(rank_files)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, index=False)

    print(f"rank_files={len(rank_files)}")
    print(f"ranks={rank_summary(merged)}")
    print(f"rows={len(merged)}")
    if metadata_path is not None:
        print(f"metadata={metadata_path}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
