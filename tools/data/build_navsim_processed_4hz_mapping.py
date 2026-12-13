from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

import yaml


MAPPING_VERSION = 2
SEQUENCE_INDEX_VERSION = 1


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    navsim_data_root = _env_path("NAVSIM_DATA_ROOT")
    processed_root = _env_path("NUPLAN_PROCESSED_ROOT")
    parser = argparse.ArgumentParser(
        description=(
            "Build an exact NAVSIM-token to processed NuPlan sequence/frame mapping."
        )
    )
    parser.add_argument(
        "--navsim-data-root",
        type=Path,
        default=navsim_data_root / "dataset" if navsim_data_root else None,
        required=navsim_data_root is None,
    )
    parser.add_argument(
        "--navsim-root",
        type=Path,
        default=project_root / "evaluation" / "navsim-v1",
    )
    parser.add_argument("--navsim-split", default="navtrain")
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=processed_root,
        required=processed_root is None,
    )
    parser.add_argument(
        "--processed-split",
        nargs="+",
        default=["train"],
        help="One or more processed_4hz splits to search, for example: train val.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--match-policy",
        choices=("full_navsim_window", "wm_window"),
        default="wm_window",
    )
    parser.add_argument("--wm-history-frames", type=int, default=4)
    parser.add_argument("--wm-subsequence-length", type=int, default=16)
    parser.add_argument("--wm-action-lookahead-frames", type=int, default=8)
    parser.add_argument("--wm-frame-stride", type=int, default=1)
    parser.add_argument("--processed-fps", type=float, default=4.0)
    parser.add_argument("--max-anchor-time-error-us", type=int, default=0)
    parser.add_argument("--max-frame-interval-error-us", type=int, default=50_000)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail without writing when any eligible NAVSIM token is unmatched.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _load_navsim_split(
    navsim_root: Path, split: str
) -> tuple[dict[str, Any], str]:
    config_root = (
        navsim_root
        / "navsim"
        / "planning"
        / "script"
        / "config"
        / "common"
        / "train_test_split"
    )
    split_config = _load_yaml(config_root / f"{split}.yaml")
    scene_filter = _load_yaml(config_root / "scene_filter" / f"{split}.yaml")
    data_split = str(split_config.get("data_split", split))
    return scene_filter, data_split


def _load_sequence_index(processed_split_root: Path) -> list[dict[str, Any]]:
    index_path = processed_split_root / "sequence_index.pkl"
    with open(index_path, "rb") as file:
        index = pickle.load(file)
    if not isinstance(index, dict) or index.get("version") != SEQUENCE_INDEX_VERSION:
        raise ValueError(f"Unsupported sequence index: {index_path}")
    if index.get("split") != processed_split_root.name:
        raise ValueError(
            f"Sequence index split mismatch: {index.get('split')} != "
            f"{processed_split_root.name}"
        )
    entries = index.get("sequences")
    if not isinstance(entries, list):
        raise ValueError(f"Missing sequence list in {index_path}")
    return entries


def _load_processed_sequence(
    processed_split_root: Path, index_entry: dict[str, Any]
) -> dict[str, Any]:
    sequence_path = index_entry.get("sequence_path")
    if not isinstance(sequence_path, str) or not sequence_path:
        raise ValueError(f"Invalid sequence index entry: {index_entry}")
    metadata_path = processed_split_root / sequence_path / "metadata.pkl"
    with open(metadata_path, "rb") as file:
        metadata = pickle.load(file)
    frame_tokens = metadata.get("frame_tokens")
    timestamps = metadata.get("timestamps")
    if not isinstance(frame_tokens, list) or not isinstance(timestamps, list):
        raise ValueError(f"Missing frame tokens or timestamps: {metadata_path}")
    if len(frame_tokens) != len(timestamps):
        raise ValueError(f"Frame token/timestamp length mismatch: {metadata_path}")
    if len(set(frame_tokens)) != len(frame_tokens):
        raise ValueError(f"Duplicate frame token in {metadata_path}")
    return {
        "processed_split": processed_split_root.name,
        "sequence_path": sequence_path,
        "scene_token": str(metadata["scene_token"]),
        "sequence_length": int(metadata["sequence_length"]),
        "timestamps": [int(timestamp) for timestamp in timestamps],
        "frame_index_by_token": {
            str(frame_token): index for index, frame_token in enumerate(frame_tokens)
        },
    }


def _index_processed_sequences(
    processed_root: Path, processed_splits: list[str], workers: int
) -> dict[str, list[dict[str, Any]]]:
    indexed_entries = []
    for processed_split in processed_splits:
        processed_split_root = processed_root / processed_split
        indexed_entries.extend(
            (processed_split_root, entry)
            for entry in _load_sequence_index(processed_split_root)
        )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        sequences = list(
            executor.map(
                lambda item: _load_processed_sequence(item[0], item[1]),
                indexed_entries,
            )
        )
    by_scene_token: dict[str, list[dict[str, Any]]] = {}
    for sequence in sequences:
        by_scene_token.setdefault(sequence["scene_token"], []).append(sequence)
    return by_scene_token


def _iter_navsim_windows(
    log_root: Path, scene_filter: dict[str, Any]
):
    num_history_frames = int(scene_filter["num_history_frames"])
    num_future_frames = int(scene_filter["num_future_frames"])
    num_frames = num_history_frames + num_future_frames
    frame_interval = scene_filter.get("frame_interval")
    frame_interval = num_frames if frame_interval is None else int(frame_interval)
    has_route = bool(scene_filter.get("has_route", True))
    log_names = scene_filter.get("log_names")
    filter_tokens = scene_filter.get("tokens")
    filter_tokens = set(filter_tokens) if filter_tokens is not None else None
    if log_names is None:
        log_paths = sorted(log_root.glob("*.pkl"))
    else:
        log_paths = [log_root / f"{log_name}.pkl" for log_name in log_names]

    for log_path in log_paths:
        if not log_path.exists():
            yield None, "missing_navsim_log", log_path.name
            continue
        with open(log_path, "rb") as file:
            frames = pickle.load(file)
        for start in range(0, len(frames), frame_interval):
            window = frames[start : start + num_frames]
            if len(window) < num_frames:
                continue
            anchor = window[num_history_frames - 1]
            if has_route and not anchor.get("roadblock_ids"):
                continue
            if filter_tokens is not None and str(anchor["token"]) not in filter_tokens:
                continue
            yield window, None, log_path.name


def _match_window(
    window: list[dict[str, Any]],
    processed_by_scene: dict[str, list[dict[str, Any]]],
    num_history_frames: int,
) -> tuple[dict[str, Any] | None, str | None]:
    anchor = window[num_history_frames - 1]
    scene_token = str(anchor["scene_token"])
    candidates = processed_by_scene.get(scene_token, [])
    if not candidates:
        return None, "missing_processed_scene"
    matches = []
    anchor_matches = 0
    incomplete_windows = 0
    timestamp_mismatches = 0
    for sequence in candidates:
        index_by_token = sequence["frame_index_by_token"]
        if str(anchor["token"]) not in index_by_token:
            continue
        anchor_matches += 1
        indices = [index_by_token.get(str(frame["token"])) for frame in window]
        if any(index is None for index in indices):
            incomplete_windows += 1
            continue
        typed_indices = [int(index) for index in indices]
        timestamps = sequence["timestamps"]
        if any(
            timestamps[index] != int(frame["timestamp"])
            for index, frame in zip(typed_indices, window)
        ):
            timestamp_mismatches += 1
            continue
        if any(right <= left for left, right in zip(typed_indices, typed_indices[1:])):
            continue
        matches.append((sequence, typed_indices))

    if not matches:
        if anchor_matches == 0:
            return None, "missing_processed_anchor"
        if incomplete_windows:
            return None, "processed_window_out_of_bounds"
        if timestamp_mismatches:
            return None, "processed_timestamp_mismatch"
        return None, "no_processed_window"
    if len(matches) > 1:
        return None, "ambiguous_processed_window"

    sequence, indices = matches[0]
    strides = [right - left for left, right in zip(indices, indices[1:])]
    if len(set(strides)) != 1:
        return None, "nonuniform_processed_stride"
    anchor_index = indices[num_history_frames - 1]
    token = str(anchor["token"])
    return {
        "navsim_token": token,
        "navsim_log_name": str(anchor["log_name"]),
        "scene_token": str(anchor["scene_token"]),
        "processed_split": sequence["processed_split"],
        "sequence_path": sequence["sequence_path"],
        "anchor_frame_index": anchor_index,
        "anchor_timestamp": int(anchor["timestamp"]),
        "frame_range": [indices[0], indices[-1] + 1],
        "navsim_stride_in_processed": strides[0],
    }, None


def _nearest_timestamp_index(
    timestamps: list[int], target: int
) -> tuple[int, int]:
    insertion = bisect_left(timestamps, target)
    candidates = []
    if insertion < len(timestamps):
        candidates.append(insertion)
    if insertion > 0:
        candidates.append(insertion - 1)
    index = min(candidates, key=lambda item: abs(timestamps[item] - target))
    return index, int(timestamps[index] - target)


def _match_wm_window(
    window: list[dict[str, Any]],
    processed_by_scene: dict[str, list[dict[str, Any]]],
    navsim_history_frames: int,
    wm_history_frames: int,
    wm_subsequence_length: int,
    wm_action_lookahead_frames: int,
    wm_frame_stride: int,
    processed_fps: float,
    max_anchor_time_error_us: int,
    max_frame_interval_error_us: int,
) -> tuple[dict[str, Any] | None, str | None]:
    anchor = window[navsim_history_frames - 1]
    scene_token = str(anchor["scene_token"])
    candidates = processed_by_scene.get(scene_token, [])
    if not candidates:
        return None, "missing_processed_scene"

    condition_length = wm_subsequence_length + wm_action_lookahead_frames
    required_span = 1 + (condition_length - 1) * wm_frame_stride
    expected_interval_us = round(1_000_000 / processed_fps) * wm_frame_stride
    matches = []
    found_anchor = False
    found_in_bounds = False
    for sequence in candidates:
        timestamps = sequence["timestamps"]
        index_by_token = sequence["frame_index_by_token"]
        anchor_index = index_by_token.get(str(anchor["token"]))
        if anchor_index is not None:
            anchor_index = int(anchor_index)
            anchor_time_error_us = int(
                timestamps[anchor_index] - int(anchor["timestamp"])
            )
            match_type = "exact_token"
        else:
            anchor_index, anchor_time_error_us = _nearest_timestamp_index(
                timestamps, int(anchor["timestamp"])
            )
            match_type = (
                "exact_timestamp"
                if anchor_time_error_us == 0
                else "nearest_timestamp"
            )
        if abs(anchor_time_error_us) > max_anchor_time_error_us:
            continue
        found_anchor = True

        mapped_start = anchor_index - (wm_history_frames - 1) * wm_frame_stride
        mapped_end = mapped_start + required_span
        if mapped_start < 0 or mapped_end > sequence["sequence_length"]:
            continue
        found_in_bounds = True

        selected_timestamps = timestamps[mapped_start:mapped_end:wm_frame_stride]
        if len(selected_timestamps) != condition_length:
            continue
        deltas = [
            right - left
            for left, right in zip(selected_timestamps, selected_timestamps[1:])
        ]
        if any(
            abs(delta - expected_interval_us) > max_frame_interval_error_us
            for delta in deltas
        ):
            continue
        matches.append(
            (
                sequence,
                anchor_index,
                anchor_time_error_us,
                match_type,
                mapped_start,
                mapped_end,
                deltas,
            )
        )

    if not matches:
        if not found_anchor:
            return None, "missing_processed_anchor"
        if not found_in_bounds:
            return None, "mapped_wm_window_out_of_bounds"
        return None, "processed_cadence_mismatch"
    matches.sort(key=lambda value: (abs(value[2]), value[0]["sequence_path"]))
    if len(matches) > 1 and abs(matches[0][2]) == abs(matches[1][2]):
        return None, "ambiguous_processed_window"

    (
        sequence,
        anchor_index,
        anchor_time_error_us,
        match_type,
        mapped_start,
        mapped_end,
        deltas,
    ) = matches[0]
    return {
        "navsim_token": str(anchor["token"]),
        "navsim_log_name": str(anchor["log_name"]),
        "scene_token": scene_token,
        "processed_split": sequence["processed_split"],
        "sequence_path": sequence["sequence_path"],
        "anchor_frame_index": anchor_index,
        "anchor_timestamp": int(anchor["timestamp"]),
        "anchor_time_error_us": anchor_time_error_us,
        "match_type": match_type,
        "frame_range": [mapped_start, mapped_end],
        "max_frame_interval_error_us": max(
            abs(delta - expected_interval_us) for delta in deltas
        ),
    }, None


def _atomic_pickle_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        pickle.dump(value, temporary, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, path)


def _atomic_json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(value, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
    os.replace(temporary_path, path)


def main() -> None:
    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.processed_fps <= 0:
        raise ValueError("--processed-fps must be positive")
    for name in (
        "wm_history_frames",
        "wm_subsequence_length",
        "wm_frame_stride",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.wm_action_lookahead_frames < 0:
        raise ValueError("--wm-action-lookahead-frames must be non-negative")

    scene_filter, data_split = _load_navsim_split(
        args.navsim_root, args.navsim_split
    )
    processed_by_scene = _index_processed_sequences(
        args.processed_root, args.processed_split, args.workers
    )

    num_history_frames = int(scene_filter["num_history_frames"])
    log_root = args.navsim_data_root / "navsim_logs" / data_split
    entries = []
    failures: dict[str, int] = {}
    seen_tokens: set[str] = set()
    for window, iteration_error, _ in _iter_navsim_windows(log_root, scene_filter):
        if iteration_error is not None:
            failures[iteration_error] = failures.get(iteration_error, 0) + 1
            continue
        if args.match_policy == "wm_window":
            entry, match_error = _match_wm_window(
                window=window,
                processed_by_scene=processed_by_scene,
                navsim_history_frames=num_history_frames,
                wm_history_frames=args.wm_history_frames,
                wm_subsequence_length=args.wm_subsequence_length,
                wm_action_lookahead_frames=args.wm_action_lookahead_frames,
                wm_frame_stride=args.wm_frame_stride,
                processed_fps=args.processed_fps,
                max_anchor_time_error_us=args.max_anchor_time_error_us,
                max_frame_interval_error_us=args.max_frame_interval_error_us,
            )
        else:
            entry, match_error = _match_window(
                window, processed_by_scene, num_history_frames
            )
        if match_error is not None:
            failures[match_error] = failures.get(match_error, 0) + 1
            continue
        token = entry["navsim_token"]
        if token in seen_tokens:
            failures["duplicate_navsim_token"] = (
                failures.get("duplicate_navsim_token", 0) + 1
            )
            continue
        seen_tokens.add(token)
        entries.append(entry)

    entries.sort(key=lambda entry: entry["navsim_token"])
    num_failed = sum(failures.values())
    summary = {
        "version": MAPPING_VERSION,
        "navsim_split": args.navsim_split,
        "navsim_data_split": data_split,
        "processed_splits": list(args.processed_split),
        "num_entries": len(entries),
        "num_failed": num_failed,
        "failures": failures,
        "num_history_frames": num_history_frames,
        "num_future_frames": int(scene_filter["num_future_frames"]),
        "frame_interval": scene_filter.get("frame_interval"),
        "match_policy": args.match_policy,
    }
    if args.match_policy == "wm_window":
        summary["wm_window"] = {
            "history_frames": args.wm_history_frames,
            "subsequence_length": args.wm_subsequence_length,
            "action_lookahead_frames": args.wm_action_lookahead_frames,
            "frame_stride": args.wm_frame_stride,
            "processed_fps": args.processed_fps,
            "max_anchor_time_error_us": args.max_anchor_time_error_us,
            "max_frame_interval_error_us": args.max_frame_interval_error_us,
        }
    if args.require_complete and num_failed:
        raise RuntimeError(f"Mapping is incomplete: {summary}")

    mapping = dict(summary)
    mapping["entries"] = entries
    _atomic_pickle_dump(mapping, args.output)
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    _atomic_json_dump(summary, summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Mapping: {args.output}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
