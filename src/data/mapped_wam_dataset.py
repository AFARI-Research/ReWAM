from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any

from .base_dataset import SEQUENCE_INDEX_FILENAME, SEQUENCE_INDEX_VERSION
from .city_filter import CityFilter
from .wam_dataset import WAMDataset


NAVSIM_PROCESSED_MAPPING_VERSIONS = {1, 2}


@dataclass(frozen=True, slots=True)
class MappedWindow:
    navsim_token: str
    navsim_log_name: str | None
    scene_token: str | None
    processed_split: str
    sequence_index: int
    anchor_frame_index: int
    anchor_timestamp: int
    frame_range: tuple[int, int]
    start: int


class MappedWAMDataset(WAMDataset):
    """NuPlan WAM data with each item anchored to a mapped NAVSIM token."""

    def __init__(
        self,
        mapping_file: str | Path,
        include_cities: list[str] | None = None,
        exclude_cities: list[str] | None = None,
        **kwargs,
    ) -> None:
        city_filter = CityFilter(include_cities, exclude_cities)
        self.mapping_file = Path(mapping_file)
        super().__init__(**kwargs)
        self._load_mapping()
        # Keep source indices intact: mappings may reference both train and val.
        if city_filter.enabled:
            self._warn_missing_city_index()
            self.mapped_windows = city_filter.filter(
                self.mapped_windows,
                lambda window: self._sequence_city(
                    self.sequence_metas[window.sequence_index]
                ),
                f"{self.mapping_file.name} windows",
            )

    def _load_mapping(self) -> None:
        with open(self.mapping_file, "rb") as file:
            mapping = pickle.load(file)
        if not isinstance(mapping, dict):
            raise ValueError(f"Invalid mapping format: {self.mapping_file}")
        mapping_version = mapping.get("version")
        if mapping_version not in NAVSIM_PROCESSED_MAPPING_VERSIONS:
            raise ValueError(
                f"Unsupported mapping version in {self.mapping_file}: "
                f"{mapping_version}"
            )
        if mapping_version == 1:
            processed_splits = [mapping.get("processed_split")]
        else:
            processed_splits = mapping.get("processed_splits")
        if (
            not isinstance(processed_splits, list)
            or not processed_splits
            or not all(isinstance(split, str) and split for split in processed_splits)
        ):
            raise ValueError(f"Invalid processed splits in {self.mapping_file}")
        if len(set(processed_splits)) != len(processed_splits):
            raise ValueError(f"Duplicate processed split in {self.mapping_file}")
        entries = mapping.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Mapping has no entries: {self.mapping_file}")

        sequence_metas_by_split = {self.split: list(self.sequence_metas)}
        for processed_split in processed_splits:
            if processed_split not in sequence_metas_by_split:
                sequence_metas_by_split[processed_split] = self._load_split_index(
                    processed_split
                )
        self.sequence_metas = []
        sequence_lookup = {}
        for processed_split in processed_splits:
            split_root = self.root / processed_split
            for sequence_meta in sequence_metas_by_split[processed_split]:
                sequence_index = len(self.sequence_metas)
                self.sequence_metas.append(sequence_meta)
                sequence_dir = Path(sequence_meta["sequence_dir"])
                relative_path = sequence_dir.relative_to(split_root).as_posix()
                sequence_lookup[(processed_split, relative_path)] = sequence_index
        self.sequence_dirs = [meta["sequence_dir"] for meta in self.sequence_metas]

        required_span = self._required_sequence_span()
        mapped_windows = []
        seen_tokens = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid mapping entry in {self.mapping_file}")
            token = entry.get("navsim_token")
            if not isinstance(token, str) or not token:
                raise ValueError(f"Invalid NAVSIM token in {self.mapping_file}")
            if token in seen_tokens:
                raise ValueError(f"Duplicate NAVSIM token in mapping: {token}")
            seen_tokens.add(token)

            sequence_path = entry.get("sequence_path")
            if not isinstance(sequence_path, str) or not sequence_path:
                raise ValueError(f"Invalid sequence path for NAVSIM token {token}")
            relative_path = Path(sequence_path)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Unsafe sequence path for NAVSIM token {token}")
            processed_split = (
                mapping.get("processed_split")
                if mapping_version == 1
                else entry.get("processed_split")
            )
            if processed_split not in processed_splits:
                raise ValueError(
                    f"Invalid processed split for NAVSIM token {token}: "
                    f"{processed_split}"
                )
            sequence_index = sequence_lookup.get(
                (processed_split, relative_path.as_posix())
            )
            if sequence_index is None:
                raise ValueError(
                    f"Mapped sequence is unavailable for NAVSIM token {token}: "
                    f"{sequence_path}"
                )
            source_meta = self.sequence_metas[sequence_index]

            anchor_frame_index = int(entry["anchor_frame_index"])
            frame_range = entry.get("frame_range")
            if (
                not isinstance(frame_range, (list, tuple))
                or len(frame_range) != 2
            ):
                raise ValueError(f"Invalid frame range for NAVSIM token {token}")
            range_start, range_end = (int(frame_range[0]), int(frame_range[1]))
            mapped_start = anchor_frame_index - (
                self.history_frames - 1
            ) * self.frame_stride
            mapped_end = mapped_start + required_span
            if not (
                0 <= range_start <= mapped_start
                and mapped_end <= range_end <= source_meta["sequence_length"]
            ):
                raise ValueError(
                    f"Mapped window is out of range for NAVSIM token {token}: "
                    f"window=[{mapped_start}, {mapped_end}), "
                    f"range=[{range_start}, {range_end}), "
                    f"length={source_meta['sequence_length']}"
                )

            mapped_windows.append(
                MappedWindow(
                    navsim_token=token,
                    navsim_log_name=entry.get("navsim_log_name"),
                    scene_token=entry.get("scene_token"),
                    processed_split=processed_split,
                    sequence_index=sequence_index,
                    anchor_frame_index=anchor_frame_index,
                    anchor_timestamp=int(entry["anchor_timestamp"]),
                    frame_range=(range_start, range_end),
                    start=mapped_start,
                )
            )

        self.mapped_windows = mapped_windows
        print(
            f"Loaded {len(self.mapped_windows)} NAVSIM-token mappings from "
            f"{self.mapping_file}"
        )

    def _load_split_index(self, processed_split: str) -> list[dict[str, Any]]:
        split_root = self.root / processed_split
        index_path = split_root / SEQUENCE_INDEX_FILENAME
        with open(index_path, "rb") as file:
            index = pickle.load(file)
        if not isinstance(index, dict) or index.get("version") != SEQUENCE_INDEX_VERSION:
            raise ValueError(f"Unsupported sequence index: {index_path}")
        if index.get("split") != processed_split:
            raise ValueError(
                f"Sequence index split mismatch in {index_path}: "
                f"{index.get('split')} != {processed_split}"
            )
        entries = index.get("sequences")
        if not isinstance(entries, list):
            raise ValueError(f"Missing sequence list in {index_path}")

        required_span = self._required_sequence_span()
        sequence_metas = []
        for entry in entries:
            sequence_path = entry.get("sequence_path")
            if not isinstance(sequence_path, str) or not sequence_path:
                raise ValueError(f"Invalid sequence path in {index_path}")
            relative_path = Path(sequence_path)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Invalid sequence path in {index_path}")
            sequence_length = int(entry["sequence_length"])
            if sequence_length < required_span:
                continue
            available_cameras = entry.get("available_cameras")
            if not isinstance(available_cameras, list) or not available_cameras:
                raise ValueError(
                    f"Invalid camera list for {sequence_path} in {index_path}"
                )
            sequence_meta = {
                "sequence_dir": split_root / relative_path,
                "sequence_length": sequence_length,
                "available_cameras": list(available_cameras),
            }
            if "map_location" in entry:
                sequence_meta["map_location"] = entry["map_location"]
            sequence_metas.append(sequence_meta)
        return sequence_metas

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.mapped_windows)

    def _sample_sequence_index(self, index: int, rng) -> int:
        del rng
        if not self.mapped_windows:
            raise ValueError("No mapped NAVSIM windows are available")
        return index % len(self.mapped_windows)

    def _get_sequence_meta(self, sequence_index: int) -> dict[str, Any]:
        window = self.mapped_windows[sequence_index]
        sequence_meta = dict(self.sequence_metas[window.sequence_index])
        sequence_meta.update(
            {
                "navsim_token": window.navsim_token,
                "navsim_log_name": window.navsim_log_name,
                "mapped_scene_token": window.scene_token,
                "mapped_processed_split": window.processed_split,
                "mapped_anchor_frame_index": window.anchor_frame_index,
                "mapped_anchor_timestamp": window.anchor_timestamp,
                "mapped_frame_range": window.frame_range,
                "mapped_start": window.start,
            }
        )
        return sequence_meta

    def _sample_start_index(
        self,
        sequence_meta: dict[str, Any],
        rng,
        max_start: int,
    ) -> int:
        del rng
        start = int(sequence_meta["mapped_start"])
        if start < 0 or start > max_start:
            raise ValueError(
                f"Mapped start {start} is invalid for sequence "
                f"{sequence_meta['sequence_dir']} with max_start={max_start}"
            )
        return start

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        window = self.mapped_windows[int(sample["sequence_index"])]
        sample["navsim_token"] = window.navsim_token
        sample["navsim_log_name"] = window.navsim_log_name
        sample["mapped_processed_split"] = window.processed_split
        sample["mapped_anchor_frame_index"] = window.anchor_frame_index
        sample["mapped_frame_range"] = window.frame_range
        return sample
