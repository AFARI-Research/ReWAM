"""WAM dataset: multi-frame images + relative actions + driving commands.

Extends the NuPlan sequence data to compute relative ego-motion (dx, dy, dyaw)
from consecutive 4×4 ego-to-global matrices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pickle
import torch

from .base_dataset import BaseSequenceDataset


def _rel_between(A: np.ndarray, B: np.ndarray) -> list[float]:
    """Compute (dx, dy, dyaw) from pose A to pose B, in A's local frame."""
    R_A, t_A = A[:3, :3], A[:3, 3]
    R_B, t_B = B[:3, :3], B[:3, 3]
    R_rel = R_A.T @ R_B
    t_rel = R_A.T @ (t_B - t_A)
    return [float(t_rel[0]), float(t_rel[1]),
            float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))]


def compute_rel_actions(ego2globals: list, mode: str = "offset", ref_frame: int = 0) -> torch.Tensor:
    """Compute relative (dx, dy, dyaw) from 4×4 ego-to-global matrices.

    Args:
        ego2globals: list of (4,4) arrays, length S.
        mode: ``"offset"`` — per-step (dx,dy,dyaw) from frame i-1 to i,
              action[0]=0.  ``"trajectory"`` — each action relative to
              ``ref_frame`` (default: first frame).
        ref_frame: index of the reference frame for trajectory mode.

    Returns:
        ``[S, 3]`` tensor.
    """
    S = len(ego2globals)
    if mode == "trajectory":
        ref = np.asarray(ego2globals[ref_frame], dtype=np.float64)
        return torch.tensor([_rel_between(ref, np.asarray(p, dtype=np.float64))
                             for p in ego2globals], dtype=torch.float32)

    actions = [[0.0, 0.0, 0.0]]
    for i in range(1, S):
        actions.append(_rel_between(
            np.asarray(ego2globals[i - 1], dtype=np.float64),
            np.asarray(ego2globals[i], dtype=np.float64)))
    return torch.tensor(actions, dtype=torch.float32)


class WAMDataset(BaseSequenceDataset):
    """Multi-frame dataset for World Action Model training.

    Returns S image frames and aligned relative actions (dx, dy, dyaw). Optional
    action lookahead extends only pose/condition metadata, without loading more
    images. The number of history frames is controlled by ``history_frames``.
    """

    dataset_name = "nuplan_wam"

    def __init__(
        self,
        history_frames: int = 4,
        action_mode: str = "offset",
        return_full_conditions: bool = False,
        action_lookahead_frames: int = 0,
        return_trajectory_calibration: bool = False,
        **kwargs,
    ):
        self.history_frames = int(history_frames)
        self.action_mode = action_mode
        self.return_full_conditions = bool(return_full_conditions)
        self.action_lookahead_frames = int(action_lookahead_frames)
        self.return_trajectory_calibration = bool(return_trajectory_calibration)
        if self.action_lookahead_frames < 0:
            raise ValueError("action_lookahead_frames must be non-negative")
        super().__init__(**kwargs)

    def _required_sequence_span(self) -> int:
        condition_length = self.subsequence_length + self.action_lookahead_frames
        return 1 + (condition_length - 1) * self.frame_stride

    def _sample_start_index(
        self,
        sequence_meta: dict[str, Any],
        rng,
        max_start: int,
    ) -> int:
        del sequence_meta
        return 0 if self.sample_mode == "ordered" else rng.randint(0, max_start)

    def _get_sequence_meta(self, sequence_index: int) -> dict[str, Any]:
        return self.sequence_metas[sequence_index]

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = self._make_rng(index)
        sequence_index = self._sample_sequence_index(index, rng)
        sequence_meta = self._get_sequence_meta(sequence_index)
        sequence_dir = Path(sequence_meta["sequence_dir"])
        with open(sequence_dir / "metadata.pkl", "rb") as f:
            meta_info = pickle.load(f)
        sequence_meta.update(meta_info)
        cameras = self._resolve_cameras(sequence_meta)
        required_span = self._required_sequence_span()
        total_frames = sequence_meta["sequence_length"]
        max_start = total_frames - required_span
        start = self._sample_start_index(sequence_meta, rng, max_start)

        frame_indices = [
            start + step * self.frame_stride
            for step in range(self.subsequence_length)
        ]
        condition_frame_indices = [
            start + step * self.frame_stride
            for step in range(self.subsequence_length + self.action_lookahead_frames)
        ]

        augmentation_params = self._sample_augmentation_params(rng)

        if self.canonical_ego:
            ego2global_ref = sequence_meta["ego2globals"][0]
        else:
            ego2global_ref = None

        frames = []
        ego_poses = []
        driving_commands = []
        ego_statuses = []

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
            ego_poses.append(
                np.asarray(sequence_meta["ego2globals"][frame_index], dtype=np.float32)
            )
            driving_commands.append(
                np.asarray(sequence_meta["driving_commands"][frame_index], dtype=np.float32)
            )
            if "ego_dynamic_states" in sequence_meta:
                ego_statuses.append(
                    np.asarray(sequence_meta["ego_dynamic_states"][frame_index], dtype=np.float32)
                )
            else:
                ego_statuses.append(np.zeros(4, dtype=np.float32))

        for frame_index in condition_frame_indices[len(frame_indices):]:
            ego_poses.append(
                np.asarray(sequence_meta["ego2globals"][frame_index], dtype=np.float32)
            )
            driving_commands.append(
                np.asarray(sequence_meta["driving_commands"][frame_index], dtype=np.float32)
            )
            if "ego_dynamic_states" in sequence_meta:
                ego_statuses.append(
                    np.asarray(sequence_meta["ego_dynamic_states"][frame_index], dtype=np.float32)
                )
            else:
                ego_statuses.append(np.zeros(4, dtype=np.float32))

        actions = compute_rel_actions(ego_poses, mode=self.action_mode,
                                        ref_frame=self.history_frames - 1)

        # Driving command: last history frame
        cmd = driving_commands[self.history_frames - 1]

        # Ego status [vx, vy, ax, ay] from last history frame
        ego_status = torch.from_numpy(ego_statuses[self.history_frames - 1])

        # Stack images [S, 3, H, W]
        images = torch.stack([f["cameras"][0]["image"] for f in frames], dim=0)

        output = {
            "dataset_name": self.dataset_name,
            "sequence_index": sequence_index,
            "sequence_name": sequence_meta["sequence_name"],
            "scene_token": sequence_meta["scene_token"],
            "map_location": sequence_meta["map_location"],
            "sequence_total_length": int(sequence_meta["sequence_length"]),
            "subsequence_length": len(frames),
            "subsequence_start_idx": int(start),
            "frame_indices": [int(i) for i in frame_indices],
            "camera_names": cameras,
            "images": images,
            "actions": actions,
            "driving_command": torch.from_numpy(cmd),
            "ego_status": ego_status,
            "ego_poses": torch.stack([torch.from_numpy(p) for p in ego_poses[:len(frames)]], dim=0),
            "planning": {
                "driving_command": driving_commands[:len(frames)],
            },
        }
        if self.return_full_conditions:
            output["driving_commands"] = torch.from_numpy(
                np.stack(driving_commands, axis=0)
            )
            output["ego_statuses"] = torch.from_numpy(
                np.stack(ego_statuses, axis=0)
            )
            if self.return_trajectory_calibration:
                history_frame_index = frame_indices[self.history_frames - 1]
                history_camera = frames[self.history_frames - 1]["cameras"][0]
                world_to_camera = np.asarray(
                    sequence_meta["extrinsics"][history_frame_index][cameras[0]],
                    dtype=np.float32,
                )
                history_ego_to_global = np.asarray(
                    sequence_meta["ego2globals"][history_frame_index],
                    dtype=np.float32,
                )
                output["history_camera_intrinsics"] = history_camera[
                    "intrinsics"
                ].clone()
                output["history_ego_to_camera"] = self.camera_param_transform(
                    world_to_camera @ history_ego_to_global
                )
        return output
