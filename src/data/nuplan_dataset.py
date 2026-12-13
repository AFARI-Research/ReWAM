from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pickle
import torch

from .base_dataset import BaseSequenceDataset


class NuPlanDataset(BaseSequenceDataset):
    """
    Dataset for sequence folders produced by tools/preprocess_nuplan.py.

    Each sample is a randomly selected sub-sequence. The return structure keeps
    the original multi-frame and multi-camera hierarchy to stay friendly to
    reconstruction, generation, and planning pipelines.
    """

    dataset_name = "nuplan"

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = self._make_rng(index)
        sequence_index = self._sample_sequence_index(index, rng)
        sequence_meta = self.sequence_metas[sequence_index]
        sequence_dir = Path(sequence_meta["sequence_dir"])
        with open(sequence_dir / "metadata.pkl", "rb") as f:
            meta_info = pickle.load(f)
        sequence_meta.update(meta_info)
        cameras = self._resolve_cameras(sequence_meta)
        frame_indices, start_index = self._sample_frame_indices(sequence_meta, rng)
        augmentation_params = self._sample_augmentation_params(rng)

        frames = []
        driving_commands = []
        ego_dynamic_states = []
        timestamps = []
        frame_tokens = []

        # use first-frame ego coordinate as reference
        if self.canonical_ego:
            ego2global_ref = sequence_meta["ego2globals"][0]
        else:
            ego2global_ref = None
        for subseq_idx, frame_index in enumerate(frame_indices):
            frame_item = self._build_frame_item(
                sequence_meta=sequence_meta,
                sequence_dir=sequence_dir,
                cameras=cameras,
                frame_index=frame_index,
                augmentation_params=augmentation_params,
                ego2global_ref=ego2global_ref,
            )
            frame_item["subsequence_idx"] = int(subseq_idx)
            frames.append(frame_item)
            driving_commands.append(np.asarray(sequence_meta["driving_commands"][frame_index], dtype=np.float32))
            ego_dynamic_states.append(sequence_meta["ego_dynamic_states"][frame_index])
            timestamps.append(sequence_meta["timestamps"][frame_index])
            frame_tokens.append(sequence_meta["frame_tokens"][frame_index])

        return {
            "dataset_name": self.dataset_name,
            "sequence_index": sequence_index,
            "sequence_name": sequence_meta["sequence_name"],
            "scene_token": sequence_meta["scene_token"],
            "map_location": sequence_meta["map_location"],
            "vehicle_name": sequence_meta["vehicle_name"],
            "roadblock_ids": sequence_meta["roadblock_ids"],
            "sequence_total_length": int(sequence_meta["sequence_length"]),
            "subsequence_length": len(frames),
            "subsequence_start_idx": int(start_index),
            "frame_indices": [int(frame_index) for frame_index in frame_indices],
            "camera_names": cameras,
            "frames": frames,
            "driving_command": torch.from_numpy(np.stack(driving_commands)),
            "planning": {
                "driving_command": driving_commands,
                "ego_dynamic_state": ego_dynamic_states,
                "timestamps": timestamps,
                "frame_tokens": frame_tokens,
            },
        }
