#!/usr/bin/env python3
"""Generate minute-long action-conditioned WM videos from stitched NuPlan logs."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import pickle
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from PIL import Image
import torch
import torch.distributed as dist
from torch.cuda.amp import autocast
from torchvision.io import write_video
from tqdm import tqdm

from data.wam_dataset import compute_rel_actions, _rel_between
from models.wam.world_model import build_rollout_conditions
from train_wm import build_world_model
from utils.dist_utils import cleanup_distributed, setup_distributed
from utils.trajectory_visualization import draw_future_trajectory
from utils.train_utils import get_autocast_scaler


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def _reapply_representation_checkpoint(model, train_cfg: DictConfig) -> str | None:
    legacy = train_cfg.get("codec", None) is None
    checkpoint_key = "rae_ckpt" if legacy else "codec_ckpt"
    configured_path = train_cfg.get(checkpoint_key, None)
    if configured_path is None:
        return None
    path = Path(str(configured_path))
    if not path.is_file():
        raise FileNotFoundError(f"Representation checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    incompatible = model.rae.load_state_dict(state, strict=legacy)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Representation checkpoint is incompatible: "
            f"missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )
    return str(path)


def _load_metadata(
    split_root: Path,
    sequence_path: str,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if sequence_path not in cache:
        with (split_root / sequence_path / "metadata.pkl").open("rb") as file:
            cache[sequence_path] = pickle.load(file)
    return cache[sequence_path]


def _resolve_token_window(
    split_root: Path, token: str, generation: dict, data_cfg: dict, cache: dict,
) -> dict:
    """Find the observed window ending at and following a processed frame token."""
    with (split_root / "sequence_index.pkl").open("rb") as file:
        paths = [str(entry["sequence_path"]) for entry in pickle.load(file)["sequences"]]

    token = token.strip().lower()
    for path in paths:
        sequence = _load_metadata(split_root, path, {})
        for frame_index, frame_token in enumerate(sequence["frame_tokens"]):
            if str(frame_token).lower() == token:
                break
        else:
            continue
        anchor_path, anchor_frame = path, frame_index
        cache[anchor_path] = anchor_sequence = sequence
        break
    else:
        raise ValueError(f"Token {token} is absent from processed NuPlan split: {split_root}")

    # Processed sequence names include a log prefix followed by the scene suffix.
    log_prefix = Path(anchor_path).name.partition("-scene-")[0]
    log_paths = [
        path for path in paths if Path(path).name.partition("-scene-")[0] == log_prefix
    ]
    sequences = {
        path: _load_metadata(split_root, path, cache) for path in log_paths
    }
    ordered_paths = sorted(log_paths, key=lambda path: sequences[path]["timestamps"][0])
    refs = []
    for path in ordered_paths:
        sequence = sequences[path]
        if (
            sequence["map_location"] != anchor_sequence["map_location"]
            or sequence["vehicle_name"] != anchor_sequence["vehicle_name"]
        ):
            continue
        if path == anchor_path:
            anchor = len(refs) + anchor_frame
        refs.extend(
            {"sequence_path": path, "frame_index": index}
            for index in range(len(sequence["timestamps"]))
        )

    history = int(generation["history_frames"])
    future = int(generation["future_frames"])
    start = max(0, anchor + 1 - history)
    end = min(len(refs), anchor + 1 + future)
    window = refs[start:end]
    anchor_offset = anchor - start
    timestamps = []
    positions = []
    for ref in window:
        sequence = sequences[ref["sequence_path"]]
        index = ref["frame_index"]
        timestamps.append(int(sequence["timestamps"][index]))
        positions.append(np.asarray(sequence["ego2globals"][index])[:2, 3])
    expected_interval = round(1_000_000 / float(generation["sample_fps"]))
    breaks = np.flatnonzero(
        (np.abs(np.diff(timestamps) - expected_interval) > int(data_cfg["timestamp_tolerance_us"]))
        | (np.linalg.norm(np.diff(positions, axis=0), axis=1) > float(data_cfg["max_pose_jump_m"]))
    )
    last_history_break = max(breaks[breaks < anchor_offset], default=-1)
    available_history = anchor_offset - last_history_break
    if available_history < history:
        raise ValueError(
            f"Token {token} has {available_history} contiguous history frames including "
            f"the anchor. The rollout needs {history}."
        )
    first_future_break = min(breaks[breaks >= anchor_offset], default=len(window) - 1)
    return {
        "sample_index": 0,
        "anchor_token": token,
        "nuplan_log_name": anchor_sequence.get("log_name"),
        "map_location": str(anchor_sequence["map_location"]),
        "anchor_sequence_path": anchor_path,
        "anchor_frame_index": anchor_frame,
        "frame_refs": window[:first_future_break + 1],
    }


def _load_window_metadata(split_root: Path, sample: dict, cache: dict):
    poses = []
    commands = []
    statuses = []
    timestamps = []
    frame_records = []
    for ref in sample["frame_refs"]:
        sequence_path = str(ref["sequence_path"])
        frame_index = int(ref["frame_index"])
        metadata = _load_metadata(split_root, sequence_path, cache)
        poses.append(np.asarray(metadata["ego2globals"][frame_index], dtype=np.float64))
        commands.append(
            np.asarray(metadata["driving_commands"][frame_index], dtype=np.float32)
        )
        statuses.append(
            np.asarray(metadata["ego_dynamic_states"][frame_index], dtype=np.float32)
        )
        timestamps.append(int(metadata["timestamps"][frame_index]))
        frame_records.append((sequence_path, frame_index, metadata))
    return (
        poses,
        np.stack(commands),
        np.stack(statuses),
        np.asarray(timestamps),
        frame_records,
    )


def _load_image(
    split_root: Path,
    record,
    camera: str,
    output_size: tuple[int, int],
) -> torch.Tensor:
    sequence_path, frame_index, metadata = record
    relative_image = metadata["images"][frame_index][camera]
    image_path = split_root / sequence_path / "images" / relative_image
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        target_height, target_width = output_size
        if image.size != (target_width, target_height):
            image = image.resize(
                (target_width, target_height), resample=Image.Resampling.BILINEAR
            )
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def _resized_calibration(
    record,
    camera: str,
    output_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    _, frame_index, metadata = record
    intrinsics = np.asarray(
        metadata["intrinsics"][frame_index][camera], dtype=np.float64
    ).copy()
    source_height = int(metadata["height"])
    source_width = int(metadata["width"])
    target_height, target_width = output_size
    intrinsics[0, 0] *= target_width / source_width
    intrinsics[0, 2] *= target_width / source_width
    intrinsics[1, 1] *= target_height / source_height
    intrinsics[1, 2] *= target_height / source_height
    world_to_camera = np.asarray(
        metadata["extrinsics"][frame_index][camera], dtype=np.float64
    )
    ego_to_global = np.asarray(
        metadata["ego2globals"][frame_index], dtype=np.float64
    )
    ego_to_camera = world_to_camera @ ego_to_global
    return (
        torch.from_numpy(intrinsics.astype(np.float32)),
        torch.from_numpy(ego_to_camera.astype(np.float32)),
    )


def _future_trajectory(
    poses: list[np.ndarray], reference_index: int, future_frames: int
) -> torch.Tensor:
    reference = np.asarray(poses[reference_index], dtype=np.float64)
    trajectory = [
        _rel_between(reference, np.asarray(poses[index], dtype=np.float64))
        for index in range(reference_index + 1, reference_index + 1 + future_frames)
    ]
    return torch.tensor(trajectory, dtype=torch.float32)


def _to_uint8_hwc(video: torch.Tensor) -> torch.Tensor:
    return (
        video.detach()
        .float()
        .clamp(0, 1)
        .mul(255)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
    )
