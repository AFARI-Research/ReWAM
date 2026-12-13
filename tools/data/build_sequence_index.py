from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
import pickle
from pathlib import Path
from typing import Any


SEQUENCE_INDEX_FILENAME = "sequence_index.pkl"
SEQUENCE_INDEX_VERSION = 1


def _discover_sequence_dirs(split_dir: Path) -> list[Path]:
    with os.scandir(split_dir) as entries:
        return sorted(Path(entry.path) for entry in entries if entry.is_dir())


def _build_entries(
    sequence_dirs: list[Path], split_dir: Path, num_workers: int
) -> list[dict[str, Any]]:
    def read_entry(sequence_dir: Path) -> dict[str, Any] | None:
        if not (sequence_dir / "metadata.pkl").is_file():
            return None
        return _build_sequence_entry(sequence_dir, split_dir)

    entries = []
    completed = 0
    paths = iter(sequence_dirs)
    # Bound pending futures on large datasets; preserve sorted sequence order.
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        while batch := list(islice(paths, num_workers * 64)):
            for entry in executor.map(read_entry, batch):
                completed += 1
                if entry is not None:
                    entries.append(entry)
                if completed % 1000 == 0 or completed == len(sequence_dirs):
                    print(
                        f"[{split_dir.name}] checked {completed}/{len(sequence_dirs)} "
                        f"directories, indexed {len(entries)} sequences",
                        flush=True,
                    )
    return entries


def _build_sequence_entry(sequence_dir: Path, split_dir: Path) -> dict[str, Any]:
    metadata_path = sequence_dir / "metadata.pkl"
    with open(metadata_path, "rb") as file:
        metadata = pickle.load(file)

    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata must be a dictionary: {metadata_path}")

    sequence_length = metadata.get("sequence_length")
    images = metadata.get("images")
    if not isinstance(sequence_length, int) or sequence_length < 0:
        raise ValueError(
            f"Invalid sequence_length in {metadata_path}: {sequence_length}"
        )
    if not isinstance(images, list):
        raise ValueError(f"Missing images list in {metadata_path}")
    if sequence_length != len(images):
        raise ValueError(
            f"sequence_length mismatch in {metadata_path}: "
            f"{sequence_length} != {len(images)}"
        )
    if sequence_length == 0:
        raise ValueError(f"Empty sequence: {metadata_path}")

    first_frame = images[0]
    if not isinstance(first_frame, dict) or not first_frame:
        raise ValueError(f"Invalid first-frame image mapping in {metadata_path}")
    available_cameras = sorted(first_frame)
    camera_set = set(available_cameras)
    for frame_index, frame_images in enumerate(images):
        if not isinstance(frame_images, dict) or set(frame_images) != camera_set:
            raise ValueError(
                f"Inconsistent cameras at frame {frame_index} in {metadata_path}"
            )
        for camera, image_path in frame_images.items():
            if not isinstance(image_path, str) or not image_path:
                raise ValueError(
                    f"Invalid image path for {camera} at frame {frame_index} "
                    f"in {metadata_path}"
                )

    images_dir = sequence_dir / "images"
    missing_camera_dirs = [
        camera
        for camera in available_cameras
        if not (images_dir / camera).is_dir()
    ]
    if missing_camera_dirs:
        raise ValueError(
            f"Missing image directories in {sequence_dir}: {missing_camera_dirs}"
        )

    sequence_path = sequence_dir.relative_to(split_dir).as_posix()
    entry = {
        "sequence_path": sequence_path,
        "sequence_length": sequence_length,
        "available_cameras": available_cameras,
    }
    if isinstance(metadata.get("map_location"), str) and metadata["map_location"]:
        entry["map_location"] = metadata["map_location"]
    return entry


def _validate_index(
    index: dict[str, Any], split_dir: Path, check_paths: bool = True
) -> None:
    if index.get("version") != SEQUENCE_INDEX_VERSION:
        raise ValueError("Invalid sequence index version")
    entries = index.get("sequences")
    if not isinstance(entries, list):
        raise ValueError("Sequence index is missing its sequence list")

    sequence_paths = [entry.get("sequence_path") for entry in entries]
    if len(sequence_paths) != len(set(sequence_paths)):
        raise ValueError(f"Duplicate sequence paths in index for {split_dir}")
    if sequence_paths != sorted(sequence_paths):
        raise ValueError(f"Sequence paths are not sorted in index for {split_dir}")

    for entry in entries:
        sequence_path = entry["sequence_path"]
        relative_path = Path(sequence_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid relative sequence path: {sequence_path}")
        sequence_dir = split_dir / relative_path
        if check_paths and (
            not sequence_dir.is_dir() or not (sequence_dir / "metadata.pkl").is_file()
        ):
            raise ValueError(f"Indexed sequence does not exist: {sequence_dir}")
        if not isinstance(entry["sequence_length"], int) or entry["sequence_length"] <= 0:
            raise ValueError(f"Invalid sequence length: {entry}")
        cameras = entry["available_cameras"]
        if (
            not isinstance(cameras, list)
            or not cameras
            or cameras != sorted(set(cameras))
        ):
            raise ValueError(f"Invalid camera list: {entry}")
        if "map_location" in entry and (
            not isinstance(entry["map_location"], str) or not entry["map_location"]
        ):
            raise ValueError(f"Invalid map_location for {sequence_path}")


def build_sequence_index(
    split_dir: Path, overwrite: bool = False, num_workers: int = 1
) -> Path:
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    split_dir = split_dir.resolve()
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

    index_path = split_dir / SEQUENCE_INDEX_FILENAME
    if index_path.exists() and not overwrite:
        raise FileExistsError(
            f"Sequence index already exists: {index_path}. Use --overwrite to replace it."
        )

    print(f"[{split_dir.name}] discovering sequence directories in {split_dir}", flush=True)
    sequence_dirs = _discover_sequence_dirs(split_dir)
    if not sequence_dirs:
        raise ValueError(f"No sequence directories found in {split_dir}")

    print(
        f"[{split_dir.name}] reading metadata with {num_workers} workers",
        flush=True,
    )
    entries = _build_entries(sequence_dirs, split_dir, num_workers)
    if not entries:
        raise ValueError(f"No sequence metadata found in {split_dir}")

    index = {
        "version": SEQUENCE_INDEX_VERSION,
        "split": split_dir.name,
        "sequences": entries,
    }
    # Entry construction already validated metadata and camera directories.
    _validate_index(index, split_dir, check_paths=False)

    temporary_path = index_path.with_name(f".{index_path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary_path, "wb") as file:
            pickle.dump(index, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, index_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    with open(index_path, "rb") as file:
        saved_index = pickle.load(file)
    _validate_index(saved_index, split_dir, check_paths=False)
    if saved_index != index:
        raise RuntimeError(f"Saved sequence index differs from source data: {index_path}")

    city_count = sum("map_location" in entry for entry in entries)
    print(
        f"[{split_dir.name}] wrote {len(entries)} sequences to {index_path}; "
        f"map_location cached for {city_count}/{len(entries)} sequences"
    )
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build sequence_index.pkl files for preprocessed sequence datasets."
    )
    parser.add_argument("--root", type=Path, required=True, help="Processed dataset root")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Concurrent metadata readers; use 16 for large shared-storage datasets",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Split directories below --root",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing sequence index",
    )
    args = parser.parse_args()

    for split in args.splits:
        build_sequence_index(
            args.root / split,
            overwrite=args.overwrite,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
