"""Render synchronized GT and counterfactual WAM videos from NAVSIM."""

from pathlib import Path
import pickle

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import torch
from torchvision.io import write_video

from navsim.common.dataclasses import Scene, SensorConfig
from utils.trajectory_visualization import draw_future_trajectory


HISTORY_FRAMES = 4
FUTURE_FRAMES = 8
FPS = 2
COMMANDS = ("left", "straight", "right")
COLORS = {
    "gt": (0, 180, 0),
    "left": (255, 140, 0),
    "straight": (0, 90, 255),
    "right": (170, 50, 210),
}


def _load_scene(log_root, sensor_root, token):
    for path in sorted(log_root.glob("*.pkl")):
        with path.open("rb") as handle:
            frames = pickle.load(handle)
        for anchor, frame in enumerate(frames):
            if str(frame["token"]) != token:
                continue
            start = anchor - HISTORY_FRAMES + 1
            end = anchor + FUTURE_FRAMES + 1
            if start < 0 or end > len(frames):
                raise ValueError(f"Token {token} lacks a complete 4+8 frame window in {path.stem}")
            window = frames[start:end]
            sensors = SensorConfig.build_no_sensors()
            sensors.cam_f0 = True
            scene = Scene.from_scene_dict_list(window, sensor_root, HISTORY_FRAMES, FUTURE_FRAMES, sensors)
            return scene, window
    raise ValueError(f"Token {token} was not found in {log_root}")


def _processed_calibration(camera, frame, target_h, target_w, undistort):
    intrinsics = np.asarray(camera.intrinsics, dtype=np.float64).copy()
    if intrinsics.shape == (4,):
        fx, fy, cx, cy = intrinsics
        intrinsics = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    image_h, image_w = np.asarray(camera.image).shape[:2]
    if undistort and camera.distortion is not None:
        intrinsics, _ = cv2.getOptimalNewCameraMatrix(
            intrinsics, np.asarray(camera.distortion, dtype=np.float64).reshape(-1),
            (image_w, image_h), 0.0, (image_w, image_h),
        )
    intrinsics[0, [0, 2]] *= target_w / image_w
    intrinsics[1, [1, 2]] *= target_h / image_h

    sensor_to_lidar = np.eye(4, dtype=np.float64)
    sensor_to_lidar[:3, :3] = camera.sensor2lidar_rotation
    sensor_to_lidar[:3, 3] = camera.sensor2lidar_translation
    lidar_to_ego = np.asarray(frame.get("lidar2ego", np.eye(4)), dtype=np.float64)
    ego_to_camera = np.linalg.inv(lidar_to_ego @ sensor_to_lidar)
    return torch.from_numpy(intrinsics.astype(np.float32)), torch.from_numpy(ego_to_camera.astype(np.float32))


def _remaining_trajectory(poses, index):
    reference = poses[index]
    future = poses[index + 1:]
    delta = future[:, :2] - reference[None, :2]
    c, s = np.cos(reference[2]), np.sin(reference[2])
    yaw = future[:, 2] - reference[2]
    return torch.from_numpy(np.stack([
        c * delta[:, 0] + s * delta[:, 1],
        -s * delta[:, 0] + c * delta[:, 1],
        np.arctan2(np.sin(yaw), np.cos(yaw)),
    ], axis=-1).astype(np.float32))


def _stamp_command(image, command, factual):
    draw = ImageDraw.Draw(image)
    text = command.upper() + (" | GT COMMAND" if factual else " | COUNTERFACTUAL")
    bounds = draw.textbbox((0, 0), text)
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    left = image.width - width - 17
    color = COLORS[command]
    draw.rectangle((left, 7, image.width - 7, height + 17), fill="white", outline=color, width=2)
    draw.text((left + 5, 12 - bounds[1]), text, fill=color)


def _with_panel_title(image, title, color):
    panel = Image.new("RGB", (image.width, image.height + 28), "white")
    panel.paste(image, (0, 28))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, 6, panel.height), fill=color)
    draw.text((12, 8), title, fill="black")
    return panel


def _compose_grid(panels, header):
    width, height = panels["gt"].size
    canvas = Image.new("RGB", (2 * width, 2 * height + 34), "white")
    for index, name in enumerate(("gt", *COMMANDS)):
        panel = panels.get(name)
        if panel is None:
            panel = Image.new("RGB", (width, height), (235, 235, 235))
            ImageDraw.Draw(panel).multiline_text(
                (width // 2, height // 2), f"{name.upper()}\nNOT GENERATED",
                fill=(80, 80, 80), anchor="mm", align="center",
            )
        canvas.paste(panel, ((index % 2) * width, 34 + (index // 2) * height))
    ImageDraw.Draw(canvas).text((10, 10), header, fill="black")
    return canvas


def _render_frames(scene, raw_frames, gt_images, generated, trajectories, gt_command, header, undistort):
    rendered = {"gt": [], **{command: [] for command in generated}}
    comparisons = []
    for index, image in enumerate(gt_images):
        time_index = index - HISTORY_FRAMES + 1
        is_history = index < HISTORY_FRAMES
        label = f"H{index + 1}" if is_history else f"F{time_index}"
        suffix = f"{label} t={time_index / FPS:+.1f}s"
        calibration = _processed_calibration(
            scene.frames[index].cameras.cam_f0, raw_frames[index], *image.shape[-2:], undistort,
        )
        panels = {}
        for name in rendered:
            is_gt = name == "gt"
            color = (0, 190, 0) if is_gt else COLORS[name]
            rgb = image if is_gt else generated[name][index]
            overlay = draw_future_trajectory(
                rgb, _remaining_trajectory(trajectories[name], index),
                *calibration, color_traj=color, color_pt=color,
            )
            panel = Image.fromarray(overlay.numpy())
            if is_gt:
                title = f"GT factual RGB + GT trajectory | {suffix}"
            else:
                _stamp_command(panel, name, name == gt_command)
                phase = "GT history" if is_history else "Generated future"
                title = f"{phase} + {name.upper()} predicted trajectory | {suffix}"
            panels[name] = _with_panel_title(panel, title, COLORS[name])
            rendered[name].append(panels[name])
        comparisons.append(_compose_grid(panels, header))
    return rendered, comparisons


def _save_video(path, frames):
    array = np.stack([np.asarray(frame, dtype=np.uint8) for frame in frames])
    write_video(str(path), torch.from_numpy(array), fps=FPS)


def _load_visualization_inputs(args, data_root):
    from evaluation.agent import WAMAgent

    cfg = OmegaConf.load(args.config)
    agent_cfg = cfg.get("agent", {})
    scene, raw_frames = _load_scene(
        Path(cfg.get("navsim_log_path", data_root / "navsim_logs/test")),
        Path(cfg.get("sensor_blobs_path", data_root / "sensor_blobs/test")),
        args.token,
    )
    agent = WAMAgent(
        checkpoint_path=args.weights, model_config=args.config,
        num_inference_steps=args.steps, undistort=bool(agent_cfg.get("undistort", True)),
        action_mode="trajectory", precision=agent_cfg.get("precision", "fp32"),
    )
    agent.device = torch.device(args.device)
    agent.initialize()
    gt_images = agent._preprocess_images([frame.cameras for frame in scene.frames])
    return agent, scene, raw_frames, gt_images


@torch.inference_mode()
def visualize_counterfactual(args, data_root):
    agent, scene, raw_frames, gt_images = _load_visualization_inputs(args, data_root)
    agent_input = scene.get_agent_input()
    last = agent_input.ego_statuses[-1]
    direction = np.asarray(last.driving_command)
    gt_command = (*COMMANDS, "unknown")[int(direction.argmax())] if direction.max() > 0 else "unknown"
    commands = {gt_command if name == "observed" else name for name in args.commands}

    hist_images = gt_images[:HISTORY_FRAMES].unsqueeze(0)
    hist_actions = agent._compute_history_actions(agent_input.ego_statuses).unsqueeze(0).to(agent.device)
    ego_status = torch.as_tensor(
        np.concatenate([last.ego_velocity, last.ego_acceleration]), dtype=torch.float32, device=agent.device,
    ).unsqueeze(0)
    history = scene.get_history_trajectory(HISTORY_FRAMES).poses.astype(np.float32)
    trajectories = {"gt": np.concatenate([history, scene.get_future_trajectory(FUTURE_FRAMES).poses])}
    generated = {}
    predicted_actions = {}
    gt_images = gt_images.float().cpu()
    one_hot = torch.eye(4, device=agent.device)
    for index, command in enumerate(COMMANDS):
        if command not in commands:
            continue
        torch.manual_seed(args.seed)
        with agent._inference_autocast_context():
            images, actions = agent._model.infer_joint(
                hist_images=hist_images, hist_actions=hist_actions,
                num_pred_frames=FUTURE_FRAMES, num_pred_steps=FUTURE_FRAMES,
                num_inference_steps=args.steps, driving_command=one_hot[index].unsqueeze(0),
                ego_status=ego_status, decode_video=True,
            )
        predicted_actions[command] = actions.squeeze(0).float().cpu()
        poses = agent._actions_to_poses(predicted_actions[command])
        trajectories[command] = np.concatenate([history, poses])
        generated[command] = torch.cat([gt_images[:HISTORY_FRAMES], images[0, HISTORY_FRAMES:].float().cpu()]).clamp(0, 1)

    header = f"token={args.token} GT command={gt_command.upper()} same history / ego / noise; command intervention only"
    panels, comparisons = _render_frames(
        scene, raw_frames, gt_images, generated, trajectories, gt_command, header, agent.undistort,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    _save_video(args.output / "counterfactual_comparison.mp4", comparisons)
    _save_video(args.output / "gt_factual_reference.mp4", panels["gt"])
    for command, actions in predicted_actions.items():
        _save_video(args.output / f"{command}_with_trajectory.mp4", panels[command])
        torch.save(actions, args.output / f"{command}_trajectory.pt")
