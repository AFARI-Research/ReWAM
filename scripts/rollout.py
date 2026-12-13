#!/usr/bin/env python3
"""Generate minute-long WM videos with a 2 Hz WAM closed-loop planner."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.distributed as dist
from torch.cuda.amp import autocast
from torchvision.io import write_video
from tqdm import tqdm

from data.wam_dataset import _rel_between, compute_rel_actions
from infer_wam import _build_wam_for_inference, _load_checkpoint, _load_wam_config
from rollout_io import (
    _barrier,
    _load_image,
    _load_window_metadata,
    _reapply_representation_checkpoint,
    _resolve_token_window,
    _resized_calibration,
    _to_uint8_hwc,
)
from models.wam.sampling import shift_t
from models.wam.wam_joint import WAMJoint
from train_wm import build_world_model
from utils.dist_utils import cleanup_distributed, setup_distributed
from utils.trajectory_visualization import draw_future_trajectory
from utils.train_utils import get_autocast_scaler


def _representation_signature(cfg: DictConfig) -> dict[str, Any]:
    config_key = "codec" if cfg.get("codec", None) is not None else "rae"
    representation = cfg.get(config_key, None)
    if representation is None:
        raise ValueError("Training config must define codec or rae")
    checkpoint_key = "codec_ckpt" if config_key == "codec" else "rae_ckpt"
    checkpoint = cfg.get(checkpoint_key, None)
    return {
        "config_key": config_key,
        "config": OmegaConf.to_container(representation, resolve=True),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "video_latent_patch_size": int(
            cfg.get("model", {}).get("video_latent_patch_size", 1)
        ),
    }


@torch.no_grad()
def _infer_wam_joint_from_history_latents(
    wam: WAMJoint,
    z_history: torch.Tensor,
    history_actions: torch.Tensor,
    num_future_steps: int,
    num_inference_steps: int,
    driving_command: torch.Tensor,
    ego_status: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match WAM.infer_joint while accepting normalized history latents."""
    if num_inference_steps < 2:
        raise ValueError("WAM num_inference_steps must be at least 2")
    batch_size, num_history_video, num_tokens, latent_dim = z_history.shape
    expected_history_video = wam.num_hist_frames // wam.video_tubelet_size
    if num_history_video != expected_history_video:
        raise ValueError(
            f"WAM expected {expected_history_video} history latent frames, "
            f"got {num_history_video}"
        )
    if history_actions.shape[1] != wam.num_hist_frames:
        raise ValueError(
            f"WAM expected {wam.num_hist_frames} history actions, "
            f"got {history_actions.shape[1]}"
        )
    if num_future_steps % wam.video_tubelet_size:
        raise ValueError("WAM future steps must be divisible by video tubelet size")

    device = z_history.device
    num_future_video = num_future_steps // wam.video_tubelet_size
    history_actions_normalized = wam._normalize_action(history_actions)
    z_future = torch.randn(
        batch_size,
        num_future_video,
        num_tokens,
        latent_dim,
        device=device,
        dtype=z_history.dtype,
    )
    action = torch.randn(
        batch_size,
        num_future_steps,
        wam.action_encoder.action_dim,
        device=device,
        dtype=history_actions_normalized.dtype,
    )
    timesteps = 1.0 - torch.linspace(0, 1, num_inference_steps, device=device)
    video_shift = wam.fm_video._time_dist_shift(
        wam.fm_video._get_num_noisy_tokens(num_future_video, num_tokens)
    )
    action_shift = wam.fm_action._time_dist_shift(
        wam.fm_action._get_num_noisy_tokens(num_future_steps, 1)
    )
    video_times = shift_t(timesteps, video_shift)
    action_times = shift_t(timesteps, action_shift)
    command_embedding = wam._encode_cmd(driving_command)
    ego_embedding = wam._encode_ego(ego_status)

    for index in range(num_inference_steps - 1):
        video_time = video_times[index]
        action_time = action_times[index]
        next_video_time = video_times[index + 1]
        next_action_time = action_times[index + 1]
        full_action = torch.cat([history_actions_normalized, action], dim=1)
        action_input = wam.action_encoder(full_action)
        video_time_batch = torch.full(
            (batch_size,), video_time, device=device, dtype=video_times.dtype
        )
        action_time_batch = torch.full(
            (batch_size,), action_time, device=device, dtype=action_times.dtype
        )
        video_output, action_output, video_output_base = wam.mot(
            torch.cat([z_history, z_future], dim=1),
            action_input,
            video_time_batch,
            action_time_batch,
            mask_type="wam_joint",
            cmd_emb=command_embedding,
            ego_emb=ego_embedding,
        )
        if video_output_base is not None and wam.ig_scale != 1.0:
            if wam.ig_t_min <= float(video_time) <= wam.ig_t_max:
                video_output = video_output_base + wam.ig_scale * (
                    video_output - video_output_base
                )
        if wam.video_prediction == "x":
            video_velocity = (z_future - video_output) / video_time
        else:
            video_velocity = video_output
        if wam.action_prediction == "x":
            action_velocity = (action - action_output) / action_time
        else:
            action_velocity = action_output
        z_future = z_future + (next_video_time - video_time) * video_velocity
        action = action + (next_action_time - action_time) * action_velocity
    return z_future, wam._denormalize_action(action)


def _relative_pose_matrix(action: np.ndarray) -> np.ndarray:
    x, y, yaw = (float(value) for value in action)
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    transform = np.eye(4, dtype=np.float64)
    transform[0, 0] = cosine
    transform[0, 1] = -sine
    transform[1, 0] = sine
    transform[1, 1] = cosine
    transform[0, 3] = x
    transform[1, 3] = y
    return transform


def _upsample_trajectory(
    actions_2hz: torch.Tensor,
    input_fps: int,
    output_fps: int,
) -> np.ndarray:
    actions = actions_2hz.detach().float().cpu().numpy()
    if actions.ndim != 2 or actions.shape[1] != 3:
        raise ValueError(f"Expected [T, 3] WAM actions, got {actions.shape}")
    ratio = output_fps // input_fps
    source_times = np.arange(actions.shape[0] + 1, dtype=np.float64) / input_fps
    target_times = np.arange(1, actions.shape[0] * ratio + 1, dtype=np.float64)
    target_times /= output_fps
    anchored = np.concatenate([np.zeros((1, 3)), actions], axis=0)
    anchored[:, 2] = np.unwrap(anchored[:, 2])
    output = np.stack(
        [np.interp(target_times, source_times, anchored[:, dim]) for dim in range(3)],
        axis=-1,
    )
    output[:, 2] = np.arctan2(np.sin(output[:, 2]), np.cos(output[:, 2]))
    return output.astype(np.float32)


def _compose_global_trajectory(
    current_pose: np.ndarray,
    local_trajectory: np.ndarray,
) -> list[np.ndarray]:
    return [
        np.asarray(current_pose, dtype=np.float64) @ _relative_pose_matrix(action)
        for action in local_trajectory
    ]


def _derive_ego_status(poses: list[np.ndarray], sample_fps: float) -> torch.Tensor:
    if len(poses) < 3:
        raise ValueError("At least three poses are required to derive ego status")
    delta_t = 1.0 / sample_fps
    positions = np.stack([pose[:2, 3] for pose in poses[-3:]])
    previous_velocity = (positions[1] - positions[0]) / delta_t
    current_velocity = (positions[2] - positions[1]) / delta_t
    acceleration = (current_velocity - previous_velocity) / delta_t
    current_pose = poses[-1]
    yaw = math.atan2(float(current_pose[1, 0]), float(current_pose[0, 0]))
    world_to_ego = np.array(
        [[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]],
        dtype=np.float64,
    )
    local_velocity = world_to_ego @ current_velocity
    local_acceleration = world_to_ego @ acceleration
    return torch.tensor(
        np.concatenate([local_velocity, local_acceleration]), dtype=torch.float32
    )


def _command_at(
    command_cfg: dict[str, Any],
    gt_commands: np.ndarray,
    frame_index: int,
) -> torch.Tensor:
    source = str(command_cfg["source"])
    if source == "gt":
        value = gt_commands[min(frame_index, len(gt_commands) - 1)]
    elif source == "straight":
        value = np.asarray(command_cfg["straight_value"], dtype=np.float32)
    else:
        raise ValueError(
            f"Unknown driving_command.source={source}; expected gt or straight"
        )
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (4,):
        raise ValueError(f"Driving command must have shape [4], got {value.shape}")
    return torch.from_numpy(value.copy())


def _draw_driving_command(
    frame: torch.Tensor,
    command: np.ndarray,
    *,
    enabled: bool = True,
) -> torch.Tensor:
    if not enabled:
        return frame
    command = np.asarray(command, dtype=np.float32)
    if command.shape != (4,) or not np.isfinite(command).all():
        raise ValueError(f"Driving command must be a finite [4] vector, got {command}")
    labels = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
    label = f"COMMAND: {labels[int(command.argmax())]}"
    image = Image.fromarray(frame.cpu().numpy())
    draw = ImageDraw.Draw(image)
    font_size = max(14, int(round(min(image.size) / 15)))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    bounds = draw.textbbox((0, 0), label, font=font)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    padding = max(3, font_size // 4)
    margin = max(4, font_size // 3)
    left = image.width - text_width - 2 * padding - margin
    top = margin
    draw.rectangle(
        (left, top, image.width - margin, top + text_height + 2 * padding),
        fill=(0, 0, 0),
    )
    draw.text(
        (left + padding, top + padding - bounds[1]),
        label,
        fill=(255, 255, 255),
        font=font,
    )
    return torch.from_numpy(np.asarray(image).copy())


def _seed(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _future_trajectory(
    poses: list[np.ndarray], reference_index: int, future_frames: int
) -> torch.Tensor:
    reference = poses[reference_index]
    return torch.tensor(
        [
            _rel_between(reference, poses[index])
            for index in range(
                reference_index + 1,
                reference_index + future_frames + 1,
            )
        ],
        dtype=torch.float32,
    )


def _missing_gt_frame(output_size: tuple[int, int]) -> torch.Tensor:
    height, width = output_size
    image = Image.new("RGB", (width, height), "black")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, width // 30))
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(image).text(
        (width // 2, height // 2),
        "Generated rollout exceeds GT duration",
        font=font,
        fill="white",
        anchor="mm",
    )
    return torch.from_numpy(np.asarray(image).copy())


def _comparison_video_complete(path: Path, cfg: dict[str, Any]) -> bool:
    import av

    if not path.is_file():
        return False
    height, width = (int(value) for value in cfg["data"]["image_size"])
    try:
        with av.open(str(path)) as container:
            if len(container.streams.video) != 1:
                return False
            stream = container.streams.video[0]
            if (stream.height, stream.width) != (height * 2, width):
                return False
            if stream.average_rate is None or float(stream.average_rate) != float(cfg["outputs"]["video_fps"]):
                return False
            count = sum(1 for _ in container.decode(stream))
            return count == int(cfg["generation"]["future_frames"])
    except (OSError, ValueError, av.error.FFmpegError):
        return False


def _validate_existing(
    sample_dir: Path,
    sample: dict[str, Any],
    cfg: dict[str, Any],
) -> bool:
    metadata_path = sample_dir / "metadata.json"
    if not bool(cfg["outputs"].get("skip_existing", True)):
        return False
    comparison_only = bool(cfg["outputs"].get("comparison_only_resume", False))
    if not metadata_path.is_file() and not comparison_only:
        return False
    existing = json.loads(metadata_path.read_text()) if metadata_path.is_file() else None
    expected = {
        "anchor_token": sample["anchor_token"],
        "wm_checkpoint_path": str(cfg["wm"]["checkpoint_path"]),
        "wam_checkpoint_path": str(cfg["wam"]["checkpoint_path"]),
        "sample_fps": int(cfg["generation"]["sample_fps"]),
        "initial_gt_history_frames_4hz": int(cfg["generation"]["history_frames"]),
        "generated_frames": int(cfg["generation"]["future_frames"]),
        "wm_num_pred_frames": int(cfg["wm"]["num_pred_frames"]),
        "wm_num_inference_steps": int(cfg["wm"]["num_inference_steps"]),
        "wm_precision": str(cfg["wm"]["precision"]),
        "wm_seed": int(cfg["wm"]["seed"]),
        "wam_future_steps": int(cfg["wam"]["future_steps"]),
        "wam_num_inference_steps": int(cfg["wam"]["num_inference_steps"]),
        "wam_precision": str(cfg["wam"]["precision"]),
        "wam_seed": int(cfg["wam"]["seed"]),
        "wam_replan_interval_frames_4hz": int(
            cfg["wam"]["replan_interval_frames_4hz"]
        ),
        "trajectory_lookahead_frames": int(
            cfg["trajectory_visualization"]["future_frames"]
        ),
        "driving_command_source": str(cfg["driving_command"]["source"]),
    }
    if existing is not None and bool(existing.get("show_driving_command", True)) != bool(
        cfg["outputs"].get("show_driving_command", True)
    ):
        logging.getLogger(__name__).warning("Command overlay changed; regenerating %s", sample_dir)
        return False
    mismatches = {
        key: (existing.get(key), value)
        for key, value in expected.items()
        if existing is not None and existing.get(key) != value
    }
    outputs = {
        "save_raw_video": "generated.mp4",
        "save_trajectory_video": "generated_with_trajectory.mp4",
        "save_gt_comparison": "gt_vs_generated.mp4",
        "save_plan_data": "planned_actions.npz",
    }
    if comparison_only:
        if not cfg["outputs"].get("save_gt_comparison", True) or any(
            cfg["outputs"].get(option, True)
            for option in outputs if option != "save_gt_comparison"
        ):
            raise ValueError("comparison_only_resume requires only save_gt_comparison to be enabled")
        if mismatches:
            raise RuntimeError(f"Existing comparison metadata is incompatible: {mismatches}")
        return _comparison_video_complete(sample_dir / "gt_vs_generated.mp4", cfg)
    missing = [
        filename
        for option, filename in outputs.items()
        if bool(cfg["outputs"].get(option, True))
        and not (sample_dir / filename).is_file()
    ]
    if mismatches or missing:
        raise RuntimeError(
            f"Existing WAM-rollout result is incompatible or incomplete for "
            f"{sample['anchor_token']}: mismatches={mismatches}, missing={missing}. "
            "Use a new output_dir or set outputs.skip_existing=false."
        )
    return True


def _generate_sample(
    world_model,
    wam: WAMJoint,
    sample: dict[str, Any],
    cfg: dict[str, Any],
    split_root: Path,
    metadata_cache: dict,
    sample_dir: Path,
    wm_autocast_kwargs: dict,
    wam_autocast_kwargs: dict,
    device: torch.device,
    wm_checkpoint_state: str,
    wam_checkpoint_state: str,
    representation_checkpoint: str | None,
    show_progress: bool,
) -> dict[str, str]:
    generation = cfg["generation"]
    wm_cfg = cfg["wm"]
    wam_cfg = cfg["wam"]
    outputs = cfg["outputs"]
    data_cfg = cfg["data"]
    trajectory_cfg = cfg["trajectory_visualization"]
    initial_history_frames = int(generation["history_frames"])
    future_frames = int(generation["future_frames"])
    sample_fps = int(generation["sample_fps"])
    wm_history_frames = int(wm_cfg["history_frames"])
    wm_chunk_frames = int(wm_cfg["num_pred_frames"])
    replan_frames = int(wam_cfg["replan_interval_frames_4hz"])
    wam_history_frames = int(wam_cfg["history_frames"])
    wam_future_steps = int(wam_cfg["future_steps"])
    input_fps = int(wam_cfg["input_fps"])
    downsample_ratio = sample_fps // input_fps
    trajectory_future_frames = int(trajectory_cfg["future_frames"])
    camera = str(data_cfg["camera"])
    output_size = tuple(int(value) for value in data_cfg["image_size"])
    sample_offset = int(sample["sample_index"]) * 100_000

    sample_dir.mkdir(parents=True, exist_ok=True)
    if _validate_existing(sample_dir, sample, cfg):
        return {
            "sample": str(sample["anchor_token"]),
            "status": "skipped",
        }

    gt_poses, gt_commands, gt_statuses, _, records = (
        _load_window_metadata(split_root, sample, metadata_cache)
    )
    gt_future_frames = len(records) - initial_history_frames

    initial_images = torch.stack(
        [
            _load_image(split_root, records[index], camera, output_size)
            for index in range(initial_history_frames)
        ]
    ).unsqueeze(0).to(device)
    with torch.no_grad(), autocast(**wm_autocast_kwargs):
        if world_model.video_tubelet_size > 1:
            latent_history, grid_info = world_model.encode_video_sequence(initial_images[:, -wm_history_frames:])
        else:
            latent_history, grid_info = world_model.encode_video_sequence(initial_images)
    planner_images = initial_images if world_model.video_tubelet_size > 1 else None
    del initial_images
    latent_history = latent_history.float()
    pose_history = [np.asarray(pose, dtype=np.float64) for pose in gt_poses[:initial_history_frames]]
    anchor_index = initial_history_frames - 1
    anchor_calibration = _resized_calibration(
        records[anchor_index], camera, output_size
    )
    raw_frames: list[torch.Tensor] = []
    wam_proposals_2hz = []
    wam_proposals_4hz = []
    wam_history_actions_log = []
    wam_commands_log = []
    wam_statuses_log = []
    wm_action_windows_log = []
    wm_commands_log = []
    wm_statuses_log = []
    replan_start_frames = []
    num_replans = future_frames // replan_frames
    wm_chunk_index = 0
    wm_history_tokens = wm_history_frames // world_model.video_tubelet_size

    def planner_history():
        if planner_images is None:
            return latent_history[:, ::downsample_ratio]
        # A 4 Hz tubelet cannot be subsampled into a 2 Hz tubelet. Resample RGB first.
        frames_2hz = planner_images[:, ::downsample_ratio]
        with torch.no_grad(), autocast(**wam_autocast_kwargs):
            features, *_ = wam._encode_video(frames_2hz)
        return features.float()

    progress = tqdm(
        range(num_replans),
        desc=f"wam:{sample['anchor_token']}",
        leave=False,
        disable=not show_progress,
    )
    for replan_index in progress:
        committed_frames = replan_index * replan_frames
        record_index = anchor_index + committed_frames
        wam_latents = planner_history()
        wam_pose_history = pose_history[-(
            (wam_history_frames - 1) * downsample_ratio + 1
        )::downsample_ratio]
        wam_history_actions = compute_rel_actions(
            wam_pose_history,
            mode="trajectory",
            ref_frame=wam_history_frames - 1,
        ).unsqueeze(0).to(device)
        command = _command_at(
            cfg["driving_command"], gt_commands, record_index
        ).unsqueeze(0).to(device)
        if replan_index == 0:
            ego_status = torch.from_numpy(
                np.asarray(gt_statuses[record_index], dtype=np.float32)
            )
        else:
            ego_status = _derive_ego_status(pose_history, sample_fps)
        ego_status = ego_status.unsqueeze(0).to(device)

        _seed(int(wam_cfg["seed"]) + sample_offset + replan_index, device)
        with torch.no_grad(), autocast(**wam_autocast_kwargs):
            _, planned_actions_2hz = _infer_wam_joint_from_history_latents(
                wam,
                wam_latents,
                wam_history_actions,
                wam_future_steps,
                int(wam_cfg["num_inference_steps"]),
                command,
                ego_status,
            )
        planned_actions_2hz = planned_actions_2hz[0].float()
        planned_actions_4hz = _upsample_trajectory(
            planned_actions_2hz, input_fps, sample_fps
        )
        planned_global = _compose_global_trajectory(
            pose_history[-1], planned_actions_4hz
        )
        committed_global = planned_global[:replan_frames]
        wam_proposals_2hz.append(planned_actions_2hz.cpu().numpy())
        wam_proposals_4hz.append(planned_actions_4hz)
        wam_history_actions_log.append(wam_history_actions[0].float().cpu().numpy())
        wam_commands_log.append(command[0].float().cpu().numpy())
        wam_statuses_log.append(ego_status[0].float().cpu().numpy())
        replan_start_frames.append(committed_frames)

        for chunk_start in range(0, replan_frames, wm_chunk_frames):
            future_global = committed_global[
                chunk_start:chunk_start + wm_chunk_frames
            ]
            wm_pose_window = pose_history[-wm_history_frames:] + future_global
            action_window = compute_rel_actions(
                wm_pose_window,
                mode="trajectory",
                ref_frame=wm_history_frames - 1,
            ).unsqueeze(0).to(device)
            current_record_index = anchor_index + len(raw_frames)
            wm_command = _command_at(
                cfg["driving_command"], gt_commands, current_record_index
            ).unsqueeze(0).to(device)
            if wm_chunk_index == 0:
                wm_status = torch.from_numpy(
                    np.asarray(gt_statuses[current_record_index], dtype=np.float32)
                )
            else:
                wm_status = _derive_ego_status(pose_history, sample_fps)
            wm_status = wm_status.unsqueeze(0).to(device)

            _seed(int(wm_cfg["seed"]) + sample_offset + wm_chunk_index, device)
            with torch.no_grad(), autocast(**wm_autocast_kwargs):
                predicted_latents = world_model.infer_video_latents(
                    latent_history[:, -wm_history_tokens:],
                    action_window,
                    wm_chunk_frames,
                    int(wm_cfg["num_inference_steps"]),
                    wm_command,
                    wm_status,
                )
                decoded = world_model.decode_video_sequence(
                    predicted_latents,
                    *grid_info[:2],
                    output_size=output_size,
                )[0]
            chunk_frames = _to_uint8_hwc(decoded)
            raw_frames.extend(chunk_frames.unbind(0))
            if planner_images is not None:
                planner_images = torch.cat(
                    [planner_images, decoded.unsqueeze(0).float().clamp(0, 1)], dim=1
                )[:, -initial_history_frames:]
            latent_history = torch.cat(
                [latent_history, predicted_latents.float()], dim=1
            )[:, -initial_history_frames:]
            pose_history.extend(future_global)
            wm_action_windows_log.append(action_window[0].float().cpu().numpy())
            wm_commands_log.append(wm_command[0].float().cpu().numpy())
            wm_statuses_log.append(wm_status[0].float().cpu().numpy())
            wm_chunk_index += 1
            del decoded, predicted_latents

    final_record_index = anchor_index + future_frames
    final_wam_latents = planner_history()
    final_wam_pose_history = pose_history[-(
        (wam_history_frames - 1) * downsample_ratio + 1
    )::downsample_ratio]
    final_history_actions = compute_rel_actions(
        final_wam_pose_history,
        mode="trajectory",
        ref_frame=wam_history_frames - 1,
    ).unsqueeze(0).to(device)
    final_command = _command_at(
        cfg["driving_command"], gt_commands, final_record_index
    ).unsqueeze(0).to(device)
    final_status = _derive_ego_status(pose_history, sample_fps).unsqueeze(0).to(device)
    _seed(int(wam_cfg["seed"]) + sample_offset + num_replans, device)
    with torch.no_grad(), autocast(**wam_autocast_kwargs):
        _, final_actions_2hz = _infer_wam_joint_from_history_latents(
            wam,
            final_wam_latents,
            final_history_actions,
            wam_future_steps,
            int(wam_cfg["num_inference_steps"]),
            final_command,
            final_status,
        )
    final_actions_2hz = final_actions_2hz[0].float()
    final_actions_4hz = _upsample_trajectory(
        final_actions_2hz, input_fps, sample_fps
    )
    final_global = _compose_global_trajectory(pose_history[-1], final_actions_4hz)
    wam_proposals_2hz.append(final_actions_2hz.cpu().numpy())
    wam_proposals_4hz.append(final_actions_4hz)
    wam_history_actions_log.append(final_history_actions[0].float().cpu().numpy())
    wam_commands_log.append(final_command[0].float().cpu().numpy())
    wam_statuses_log.append(final_status[0].float().cpu().numpy())
    replan_start_frames.append(future_frames)

    if len(raw_frames) != future_frames:
        raise RuntimeError(f"Generated {len(raw_frames)} frames, expected {future_frames}")
    visualization_poses = pose_history + final_global
    intrinsics, ego_to_camera = anchor_calibration
    trajectory_frames = []
    for generated_index, frame in enumerate(raw_frames):
        reference_index = initial_history_frames + generated_index
        trajectory = _future_trajectory(
            visualization_poses, reference_index, trajectory_future_frames
        )
        trajectory_frame = draw_future_trajectory(
            frame,
            trajectory,
            intrinsics,
            ego_to_camera,
            color_traj=(0, 255, 0),
            color_pt=(0, 255, 0),
        )
        trajectory_frames.append(_draw_driving_command(
            trajectory_frame, wm_commands_log[generated_index // wm_chunk_frames],
            enabled=bool(outputs.get("show_driving_command", True)),
        ))

    raw_video = torch.stack(raw_frames)
    trajectory_video = torch.stack(trajectory_frames)
    video_fps = int(outputs["video_fps"])
    if bool(outputs.get("save_raw_video", True)):
        write_video(str(sample_dir / "generated.mp4"), raw_video, fps=video_fps)
    if bool(outputs.get("save_trajectory_video", True)):
        write_video(
            str(sample_dir / "generated_with_trajectory.mp4"),
            trajectory_video,
            fps=video_fps,
        )
    if bool(outputs.get("save_gt_comparison", True)):
        gt_frames = []
        for record in records[initial_history_frames:]:
            try:
                frame = _load_image(split_root, record, camera, output_size)
            except FileNotFoundError as error:
                logging.getLogger(__name__).warning("GT camera sequence ends at %s", error.filename)
                break
            gt_frames.append(_to_uint8_hwc(frame.unsqueeze(0))[0])
        gt_future_frames = len(gt_frames)
        missing = future_frames - gt_future_frames
        if missing:
            gt_frames.extend([_missing_gt_frame(output_size)] * missing)
        gt_video = torch.stack(gt_frames)
        del gt_frames
        write_video(
            str(sample_dir / "gt_vs_generated.mp4"),
            torch.cat([gt_video, trajectory_video], dim=1),
            fps=video_fps,
        )
        del gt_video
    if bool(outputs.get("save_plan_data", True)):
        route_reference = pose_history[anchor_index]
        executed_actions = np.stack(
            [
                _rel_between(route_reference, pose)
                for pose in pose_history[initial_history_frames:]
            ]
        )
        np.savez_compressed(
            sample_dir / "planned_actions.npz",
            executed_actions_4hz=executed_actions,
            executed_global_poses_4hz=np.stack(
                [pose_history[anchor_index], *pose_history[initial_history_frames:]]
            ),
            wam_proposals_2hz=np.stack(wam_proposals_2hz),
            wam_proposals_4hz=np.stack(wam_proposals_4hz),
            wam_history_actions_2hz=np.stack(wam_history_actions_log),
            wam_commands=np.stack(wam_commands_log),
            wam_ego_statuses=np.stack(wam_statuses_log),
            wm_action_windows_4hz=np.stack(wm_action_windows_log),
            wm_commands=np.stack(wm_commands_log),
            wm_ego_statuses=np.stack(wm_statuses_log),
            replan_start_frames_4hz=np.asarray(replan_start_frames),
        )

    result = {
        "status": "complete",
        "anchor_token": sample["anchor_token"],
        "nuplan_log_name": sample["nuplan_log_name"],
        "anchor_sequence_path": sample.get("anchor_sequence_path"),
        "anchor_frame_index": sample.get("anchor_frame_index"),
        "map_location": sample["map_location"],
        "sample_fps": sample_fps,
        "initial_gt_history_frames_4hz": initial_history_frames,
        "gt_future_frames": gt_future_frames,
        "generated_frames": future_frames,
        "generated_seconds": future_frames / sample_fps,
        "wm_history_frames": wm_history_frames,
        "wm_num_pred_frames": wm_chunk_frames,
        "wm_num_inference_steps": int(wm_cfg["num_inference_steps"]),
        "wm_precision": str(wm_cfg["precision"]),
        "wm_seed": int(wm_cfg["seed"]),
        "wam_input_fps": input_fps,
        "wam_history_frames": wam_history_frames,
        "wam_future_steps": wam_future_steps,
        "wam_replan_interval_frames_4hz": replan_frames,
        "wam_num_inference_steps": int(wam_cfg["num_inference_steps"]),
        "wam_precision": str(wam_cfg["precision"]),
        "wam_seed": int(wam_cfg["seed"]),
        "num_wam_execution_replans": num_replans,
        "num_wam_visualization_tail_replans": 1,
        "trajectory_lookahead_frames": trajectory_future_frames,
        "trajectory_lookahead_seconds": trajectory_future_frames / sample_fps,
        "driving_command_source": cfg["driving_command"]["source"],
        "show_driving_command": bool(outputs.get("show_driving_command", True)),
        "wm_checkpoint_path": str(wm_cfg["checkpoint_path"]),
        "wm_checkpoint_state": wm_checkpoint_state,
        "wam_checkpoint_path": str(wam_cfg["checkpoint_path"]),
        "wam_checkpoint_state": wam_checkpoint_state,
        "representation_checkpoint": representation_checkpoint,
        "future_gt_images_used_by_model": False,
        "future_gt_actions_used_by_model": False,
        "future_gt_ego_statuses_used_by_model": False,
        "future_gt_driving_commands_used_by_model": (
            cfg["driving_command"]["source"] == "gt"
        ),
        "gt_dynamic_conditions_used_only_at_first_prediction": True,
        "wam_internal_future_video_latents_discarded": True,
        "event_tags": sample.get("event_tags", []),
        "motion_summary": sample.get("motion_summary", {}),
    }
    if bool(outputs.get("save_metadata", True)):
        (sample_dir / "metadata.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
    del raw_video, trajectory_video, raw_frames, trajectory_frames
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"sample": str(sample["anchor_token"]), "status": "complete"}


def _validate_config(
    cfg: dict[str, Any],
    world_model,
    wam: WAMJoint,
) -> None:
    generation = cfg["generation"]
    wm_cfg = cfg["wm"]
    wam_cfg = cfg["wam"]
    sample_fps = int(generation["sample_fps"])
    input_fps = int(wam_cfg["input_fps"])
    if sample_fps % input_fps:
        raise ValueError("WM sample_fps must be divisible by WAM input_fps")
    ratio = sample_fps // input_fps
    required_initial_history = (int(wam_cfg["history_frames"]) - 1) * ratio + 1
    if int(generation["history_frames"]) != required_initial_history:
        raise ValueError(
            f"Initial history must be {required_initial_history} frames for WAM downsampling"
        )
    if int(wm_cfg["history_frames"]) != world_model.num_hist_frames:
        raise ValueError("WM history length does not match its training config")
    if int(wam_cfg["history_frames"]) != wam.num_hist_frames:
        raise ValueError("WAM history length does not match its training config")
    if world_model.video_tubelet_size != wam.video_tubelet_size:
        raise ValueError("WM and WAM must use the same tubelet size")
    if world_model.video_tubelet_size > 1 and (
        int(wm_cfg["history_frames"]) != world_model.rae.num_frames
        or int(wm_cfg["num_pred_frames"]) != world_model.rae.num_frames
        or int(wam_cfg["history_frames"]) != wam.rae.num_frames
    ):
        raise ValueError("Video RAE history and WM chunks must each be one complete encoder clip")
    if not world_model.requires_future_actions:
        raise ValueError("WM must be action-first")
    if world_model.action_mode != "trajectory" or wam.action_mode != "trajectory":
        raise ValueError("WM and WAM must both use trajectory action mode")
    wm_chunk = int(wm_cfg["num_pred_frames"])
    replan_frames = int(wam_cfg["replan_interval_frames_4hz"])
    future_frames = int(generation["future_frames"])
    if replan_frames % wm_chunk:
        raise ValueError("WAM replan interval must be divisible by WM chunk length")
    if future_frames <= 0 or future_frames % replan_frames:
        raise ValueError("Future frames must be a positive multiple of the WAM replan interval")
    wam_horizon_4hz = int(wam_cfg["future_steps"]) * ratio
    if wam_horizon_4hz < replan_frames:
        raise ValueError("WAM horizon is shorter than its committed replan interval")
    if wam_horizon_4hz < int(cfg["trajectory_visualization"]["future_frames"]):
        raise ValueError("WAM horizon is shorter than trajectory visualization lookahead")
    for name in ("wm", "wam"):
        if int(cfg[name]["num_inference_steps"]) < 2:
            raise ValueError(f"{name}.num_inference_steps must be at least 2")
    if str(cfg["driving_command"]["source"]) not in ("gt", "straight"):
        raise ValueError("driving_command.source must be gt or straight")


def _save_rank_results(output_dir: Path, results: list, rank: int, world_size: int) -> None:
    (output_dir / f"rank_{rank:04d}_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )
    _barrier()
    if rank == 0:
        all_results = []
        for worker_rank in range(world_size):
            all_results.extend(
                json.loads((output_dir / f"rank_{worker_rank:04d}_summary.json").read_text())
            )
        (output_dir / "summary.json").write_text(
            json.dumps(all_results, indent=2, ensure_ascii=False) + "\n"
        )
        logging.getLogger("rollout").info(
            "Saved %d WAM-planned rollouts to %s", len(all_results), output_dir
        )
    _barrier()


def _run(cfg: DictConfig, token: str) -> None:
    rank, world_size, device = setup_distributed()
    if rank == 0:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger = logging.getLogger("rollout")
    resolved = OmegaConf.to_container(cfg, resolve=True)
    wm_train_config_path = Path(str(resolved["wm"]["train_config_path"]))
    wm_checkpoint_path = Path(str(resolved["wm"]["checkpoint_path"]))
    wam_train_config_path = Path(str(resolved["wam"]["train_config_path"]))
    wam_checkpoint_path = Path(str(resolved["wam"]["checkpoint_path"]))
    for key, path in (
        ("wm.train_config_path", wm_train_config_path),
        ("wm.checkpoint_path", wm_checkpoint_path),
        ("wam.train_config_path", wam_train_config_path),
        ("wam.checkpoint_path", wam_checkpoint_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{key} points to a missing file: {path}. "
                f"Pass {key}=/path/to/file to use an existing file."
            )

    output_dir = Path(str(resolved["output_dir"]))
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    _barrier()

    if rank != 0:
        _save_rank_results(output_dir, [], rank, world_size)
        cleanup_distributed()
        return

    data_cfg = resolved["data"]
    split_root = Path(str(data_cfg["processed_root"])) / str(data_cfg["split"])
    metadata_cache = {}
    sample = _resolve_token_window(
        split_root, token, resolved["generation"], data_cfg, metadata_cache,
    )
    sample_dir = output_dir / str(sample["anchor_token"])
    if bool(resolved["outputs"].get("comparison_only_resume", False)):
        if _validate_existing(sample_dir, sample, resolved):
            results = [{"sample": str(sample["anchor_token"]), "status": "skipped"}]
            logger.info("Skipping complete comparison: %s", sample["anchor_token"])
            _save_rank_results(output_dir, results, rank, world_size)
            cleanup_distributed()
            return

    wm_train_cfg = OmegaConf.load(wm_train_config_path)
    wam_train_cfg = _load_wam_config(wam_train_config_path)
    if wam_train_cfg.model.wam_type != "wam_joint":
        raise ValueError("WM + WAM long rollouts require a joint WAM")
    wm_signature = _representation_signature(wm_train_cfg)
    wam_signature = _representation_signature(wam_train_cfg)
    if wm_signature != wam_signature:
        raise ValueError(
            "WM/WAM representation configs are incompatible:\n"
            f"WM={wm_signature}\nWAM={wam_signature}"
        )
    world_model = build_world_model(wm_train_cfg, device, logger, rank)
    wm_checkpoint_state = _load_checkpoint(
        world_model,
        wm_checkpoint_path,
        bool(resolved["wm"].get("use_ema", True)),
    )
    representation_checkpoint = _reapply_representation_checkpoint(
        world_model, wm_train_cfg
    )
    wam = _build_wam_for_inference(
        wam_train_cfg,
        world_model.rae,
        device,
        logger,
        rank,
    )
    wam_checkpoint_state = _load_checkpoint(
        wam,
        wam_checkpoint_path,
        bool(resolved["wam"].get("use_ema", True)),
    )
    representation_checkpoint = _reapply_representation_checkpoint(
        world_model, wm_train_cfg
    )
    world_model.eval().requires_grad_(False)
    wam.eval().requires_grad_(False)
    _validate_config(resolved, world_model, wam)
    _, wm_autocast_kwargs = get_autocast_scaler(str(resolved["wm"]["precision"]))
    _, wam_autocast_kwargs = get_autocast_scaler(str(resolved["wam"]["precision"]))

    result = _generate_sample(
        world_model,
        wam,
        sample,
        resolved,
        split_root,
        metadata_cache,
        sample_dir,
        wm_autocast_kwargs,
        wam_autocast_kwargs,
        device,
        wm_checkpoint_state,
        wam_checkpoint_state,
        representation_checkpoint,
        True,
    )
    _save_rank_results(output_dir, [result], rank, world_size)
    cleanup_distributed()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Additional arguments select a Hydra config or override its settings.",
    )
    parser.add_argument("--token", required=True, help="Anchor frame token in processed NuPlan")
    args, overrides = parser.parse_known_args()
    sys.argv[1:] = overrides

    @hydra.main(config_path="../configs", config_name="rollout_dinov3", version_base=None)
    def run(cfg: DictConfig) -> None:
        _run(cfg, args.token)

    run()


if __name__ == "__main__":
    main()
