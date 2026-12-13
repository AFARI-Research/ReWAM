"""Project clean ego trajectories onto rollout history images."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.io import write_video


def build_future_trajectory_windows(
    actions: torch.Tensor,
    num_hist_frames: int,
    num_pred_frames: int,
    num_rollouts: int,
    future_frames: int,
    action_mode: str,
    reference_offset_frames: int = 0,
) -> torch.Tensor:
    """Build each rollout's future trajectory in its current ego frame."""
    if future_frames <= 0:
        raise ValueError("future_frames must be positive")
    if reference_offset_frames < 0:
        raise ValueError("reference_offset_frames must be non-negative")
    required_steps = (
        num_hist_frames
        + reference_offset_frames
        + (num_rollouts - 1) * num_pred_frames
        + future_frames
    )
    if actions.shape[1] < required_steps:
        raise ValueError(
            f"Trajectory visualization needs {required_steps} action steps, "
            f"got {actions.shape[1]}"
        )

    trajectories = []
    for rollout_idx in range(num_rollouts):
        reference_idx = (
            num_hist_frames
            - 1
            + reference_offset_frames
            + rollout_idx * num_pred_frames
        )
        future = actions[
            :, reference_idx + 1:reference_idx + 1 + future_frames
        ].clone()
        if action_mode == "trajectory":
            reference = actions[:, reference_idx]
            delta_xy = future[..., :2] - reference[:, None, :2]
            cos_yaw = torch.cos(reference[:, 2])[:, None]
            sin_yaw = torch.sin(reference[:, 2])[:, None]
            x = cos_yaw * delta_xy[..., 0] + sin_yaw * delta_xy[..., 1]
            y = -sin_yaw * delta_xy[..., 0] + cos_yaw * delta_xy[..., 1]
            yaw = future[..., 2] - reference[:, None, 2]
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            future = torch.stack([x, y, yaw], dim=-1)
        elif action_mode == "offset":
            pose = torch.zeros_like(future[:, 0])
            cumulative = []
            for step in range(future_frames):
                offset = future[:, step]
                cos_yaw = torch.cos(pose[:, 2])
                sin_yaw = torch.sin(pose[:, 2])
                x = pose[:, 0] + cos_yaw * offset[:, 0] - sin_yaw * offset[:, 1]
                y = pose[:, 1] + sin_yaw * offset[:, 0] + cos_yaw * offset[:, 1]
                yaw = pose[:, 2] + offset[:, 2]
                yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
                pose = torch.stack([x, y, yaw], dim=-1)
                cumulative.append(pose)
            future = torch.stack(cumulative, dim=1)
        else:
            raise ValueError(f"Unknown action_mode: {action_mode}")
        trajectories.append(future)
    return torch.stack(trajectories, dim=1)


def _to_uint8_hwc(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image tensor, got {tuple(image.shape)}")
    if image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    if image.shape[-1] not in (1, 3):
        raise ValueError(f"Expected one or three image channels, got {tuple(image.shape)}")
    if image.dtype != torch.uint8:
        image = image.detach().float().clamp(0, 1).mul(255).to(torch.uint8)
    return image.cpu()


def _project_trajectory(
    trajectory: torch.Tensor,
    intrinsics: torch.Tensor,
    ego_to_camera: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    trajectory = trajectory.detach().float().cpu()
    intrinsics = intrinsics.detach().float().cpu()
    ego_to_camera = ego_to_camera.detach().float().cpu()
    if trajectory.ndim != 2 or trajectory.shape[-1] != 3:
        raise ValueError(f"Expected trajectory [T, 3], got {tuple(trajectory.shape)}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"Expected intrinsics [3, 3], got {tuple(intrinsics.shape)}")
    if ego_to_camera.shape != (4, 4):
        raise ValueError(
            f"Expected ego_to_camera [4, 4], got {tuple(ego_to_camera.shape)}"
        )

    points = torch.cat(
        [
            trajectory[:, :2],
            torch.zeros(trajectory.shape[0], 1),
            torch.ones(trajectory.shape[0], 1),
        ],
        dim=-1,
    )
    camera_points = (ego_to_camera @ points.T).T[:, :3]
    depth = camera_points[:, 2]
    pixels_h = (intrinsics @ camera_points.T).T
    pixels = pixels_h[:, :2] / depth[:, None].clamp_min(1e-6)
    valid = (depth > 0.1) & torch.isfinite(pixels).all(dim=-1)
    return pixels.numpy(), valid.numpy()


def _segment_may_enter_image(
    point_a: np.ndarray,
    point_b: np.ndarray,
    width: int,
    height: int,
) -> bool:
    if point_a[0] < 0 and point_b[0] < 0:
        return False
    if point_a[0] >= width and point_b[0] >= width:
        return False
    if point_a[1] < 0 and point_b[1] < 0:
        return False
    if point_a[1] >= height and point_b[1] >= height:
        return False
    return True


def draw_future_trajectory(
    history_image: torch.Tensor,
    trajectory: torch.Tensor,
    intrinsics: torch.Tensor,
    ego_to_camera: torch.Tensor,
    color_traj: tuple[int, int, int] = (0, 255, 0),
    color_pt: tuple[int, int, int] = (0, 0, 255),
) -> torch.Tensor:
    """Draw a monochrome future ego centerline on one history image."""
    image = _to_uint8_hwc(history_image)
    height, width = image.shape[:2]
    pixels, valid = _project_trajectory(
        trajectory,
        intrinsics,
        ego_to_camera,
    )
    canvas = Image.fromarray(image.numpy())
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, int(round(min(height, width) / 120)))
    point_radius = line_width
    coordinate_limit = 4 * max(height, width)
    for index in range(len(pixels) - 1):
        if not valid[index] or not valid[index + 1]:
            continue
        point_a = pixels[index]
        point_b = pixels[index + 1]
        if not _segment_may_enter_image(point_a, point_b, width, height):
            continue
        point_a = np.clip(point_a, -coordinate_limit, coordinate_limit)
        point_b = np.clip(point_b, -coordinate_limit, coordinate_limit)
        draw.line(
            [tuple(point_a.tolist()), tuple(point_b.tolist())],
            fill=color_traj,
            width=line_width,
        )
    for point, is_valid in zip(pixels, valid):
        if not is_valid:
            continue
        x, y = point.tolist()
        if not (0 <= x < width and 0 <= y < height):
            continue
        draw.ellipse(
            [
                (x - point_radius, y - point_radius),
                (x + point_radius, y + point_radius),
            ],
            fill=color_pt,
        )
    return torch.from_numpy(np.asarray(canvas).copy())


def draw_trajectory_comparison(
    history_image: torch.Tensor,
    gt_trajectory: torch.Tensor,
    predicted_trajectory: torch.Tensor,
    intrinsics: torch.Tensor,
    ego_to_camera: torch.Tensor,
    gt_color: tuple[int, int, int] = (0, 255, 0),
    prediction_color: tuple[int, int, int] = (0, 0, 255),
) -> torch.Tensor:
    """Overlay GT and predicted trajectories on one history image.

    Both the line and the path points use the same color: green for GT and
    blue for the prediction.
    """
    image = draw_future_trajectory(
        history_image,
        gt_trajectory,
        intrinsics,
        ego_to_camera,
        color_traj=gt_color,
        color_pt=gt_color,
    )
    return draw_future_trajectory(
        image,
        predicted_trajectory,
        intrinsics,
        ego_to_camera,
        color_traj=prediction_color,
        color_pt=prediction_color,
    )


def render_framewise_trajectory_video(
    rollout_video: torch.Tensor,
    future_trajectories: torch.Tensor,
    intrinsics: torch.Tensor,
    ego_to_camera: torch.Tensor,
) -> torch.Tensor:
    """Draw a separately re-centered future trajectory on every video frame."""
    if rollout_video.ndim != 4:
        raise ValueError(
            f"Expected rollout video [T, C, H, W], got {tuple(rollout_video.shape)}"
        )
    if future_trajectories.ndim != 3:
        raise ValueError(
            "Expected future trajectories [T, F, 3], got "
            f"{tuple(future_trajectories.shape)}"
        )
    if rollout_video.shape[0] != future_trajectories.shape[0]:
        raise ValueError(
            "Video and trajectory frame counts must match: "
            f"{rollout_video.shape[0]} != {future_trajectories.shape[0]}"
        )
    return torch.stack(
        [
            draw_future_trajectory(
                rollout_video[index],
                future_trajectories[index],
                intrinsics,
                ego_to_camera,
            )
            for index in range(rollout_video.shape[0])
        ],
        dim=0,
    )


def relative_trajectory(
    reference_pose: torch.Tensor,
    poses: torch.Tensor,
) -> torch.Tensor:
    """Express global-to-anchor planar poses in ``reference_pose`` coordinates."""
    reference_pose = reference_pose.detach().float().cpu()
    poses = poses.detach().float().cpu()
    if reference_pose.shape != (3,):
        raise ValueError(
            f"Expected reference pose [3], got {tuple(reference_pose.shape)}"
        )
    if poses.ndim != 2 or poses.shape[-1] != 3:
        raise ValueError(f"Expected poses [T, 3], got {tuple(poses.shape)}")
    if len(poses) == 0:
        return poses.clone()
    delta = poses[:, :2] - reference_pose[None, :2]
    cos_yaw = torch.cos(reference_pose[2])
    sin_yaw = torch.sin(reference_pose[2])
    x = cos_yaw * delta[:, 0] + sin_yaw * delta[:, 1]
    y = -sin_yaw * delta[:, 0] + cos_yaw * delta[:, 1]
    yaw = poses[:, 2] - reference_pose[2]
    yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    return torch.stack([x, y, yaw], dim=-1)


def _frame_calibration(
    calibration: torch.Tensor,
    index: int,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    calibration = calibration.detach().float().cpu()
    if tuple(calibration.shape) == expected_shape:
        return calibration
    if calibration.ndim == len(expected_shape) + 1:
        value = calibration[index]
        if tuple(value.shape) == expected_shape:
            return value
    raise ValueError(
        f"Expected calibration {expected_shape} or [T, {', '.join(map(str, expected_shape))}], "
        f"got {tuple(calibration.shape)}"
    )


def _add_panel_title(
    frame: torch.Tensor,
    title: str,
    title_color: tuple[int, int, int],
) -> torch.Tensor:
    frame = _to_uint8_hwc(frame)
    header_height = max(28, int(round(frame.shape[0] / 9)))
    panel = Image.new(
        "RGB",
        (int(frame.shape[1]), int(frame.shape[0]) + header_height),
        "white",
    )
    panel.paste(Image.fromarray(frame.numpy()), (0, header_height))
    ImageDraw.Draw(panel).text((8, 8), title, fill=title_color)
    return torch.from_numpy(np.asarray(panel).copy())


def save_trajectory_bev_visualization(
    output_path: str | Path,
    history_trajectory: torch.Tensor,
    ground_truth_trajectory: torch.Tensor,
    predicted_trajectory: torch.Tensor,
) -> None:
    """Save history and GT/predicted future trajectories in current-ego BEV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _finite_xy(trajectory: torch.Tensor, name: str) -> np.ndarray:
        trajectory = trajectory.detach().float().cpu()
        if trajectory.ndim != 2 or trajectory.shape[-1] != 3:
            raise ValueError(f"{name} must have shape [T, 3]")
        xy = trajectory[:, :2].numpy()
        return xy[np.isfinite(xy).all(axis=1)]

    history_xy = _finite_xy(history_trajectory, "history_trajectory")
    ground_truth_xy = _finite_xy(
        ground_truth_trajectory, "ground_truth_trajectory"
    )
    predicted_xy = _finite_xy(predicted_trajectory, "predicted_trajectory")
    current_xy = np.zeros((1, 2), dtype=np.float32)

    all_points = [current_xy]
    all_points.extend(
        trajectory
        for trajectory in (history_xy, ground_truth_xy, predicted_xy)
        if len(trajectory)
    )
    all_points = np.concatenate(all_points, axis=0)
    longitudinal_min = float(all_points[:, 0].min())
    longitudinal_max = float(all_points[:, 0].max())
    lateral_min = float(all_points[:, 1].min())
    lateral_max = float(all_points[:, 1].max())
    longitudinal_padding = max(
        2.0, 0.15 * max(longitudinal_max - longitudinal_min, 1.0)
    )
    lateral_padding = max(2.0, 0.15 * max(lateral_max - lateral_min, 1.0))

    fig, ax = plt.subplots(figsize=(6, 6))
    if len(history_xy):
        ax.plot(
            history_xy[:, 1],
            history_xy[:, 0],
            color="#F59E0B",
            linewidth=2.5,
            marker="o",
            markersize=5,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=None,
            zorder=3,
        )
    for trajectory, color, label in (
        (ground_truth_xy, "#16A34A", "GT future"),
        (predicted_xy, "#2563EB", "Predicted future"),
    ):
        if not len(trajectory):
            continue
        trajectory = np.concatenate([current_xy, trajectory], axis=0)
        label = None
        ax.plot(
            trajectory[:, 1],
            trajectory[:, 0],
            color=color,
            linewidth=2.5,
            marker="o",
            markersize=5,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=label,
            zorder=4,
        )
    ax.scatter(
        [0.0],
        [0.0],
        color="#DC2626",
        marker="*",
        s=180,
        edgecolors="black",
        linewidths=0.8,
        label="Current ego",
        zorder=6,
    )
    ax.set_xlim(
        lateral_min - lateral_padding,
        lateral_max + lateral_padding,
    )
    ax.invert_xaxis()
    ax.set_ylim(
        longitudinal_min - longitudinal_padding,
        longitudinal_max + longitudinal_padding,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0.0, color="#9CA3AF", linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0.0, color="#9CA3AF", linewidth=0.8, linestyle="--", zorder=1)
    ax.grid(color="#D1D5DB", linewidth=0.6, alpha=0.7)
    ax.set_xlabel("Lateral y (left +) [m]")
    ax.set_ylabel("Longitudinal x (forward +) [m]")
    ax.set_title("GT vs. predicted trajectory (current-ego BEV)")
    ax.legend(loc="best")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_future_trajectory_visualization(
    output_dir: str | Path,
    ground_truth_video: torch.Tensor,
    predicted_video: torch.Tensor,
    ground_truth_trajectory: torch.Tensor,
    predicted_trajectory: torch.Tensor,
    intrinsics: torch.Tensor,
    ego_to_camera: torch.Tensor,
    fps: float,
) -> int:
    """Save GT/predicted future RGB with their own remaining trajectories.

    Trajectories are supplied in the last-history ego frame. For every future
    frame they are re-centered into that frame's ego coordinates before being
    projected, matching the frame-wise visualization used by WAM case studies.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if ground_truth_video.ndim != 4 or predicted_video.ndim != 4:
        raise ValueError("Future videos must have shape [T, C, H, W]")
    ground_truth_trajectory = ground_truth_trajectory.detach().float().cpu()
    predicted_trajectory = predicted_trajectory.detach().float().cpu()
    if ground_truth_trajectory.ndim != 2 or ground_truth_trajectory.shape[-1] != 3:
        raise ValueError("ground_truth_trajectory must have shape [T, 3]")
    if predicted_trajectory.ndim != 2 or predicted_trajectory.shape[-1] != 3:
        raise ValueError("predicted_trajectory must have shape [T, 3]")

    frame_count = min(
        len(ground_truth_video),
        len(predicted_video),
        len(ground_truth_trajectory),
        len(predicted_trajectory),
    )
    if frame_count <= 0:
        raise ValueError("No comparable future frames are available")

    output_dir = Path(output_dir)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_panels = []
    predicted_panels = []
    comparison_panels = []
    for index in range(frame_count):
        frame_intrinsics = _frame_calibration(intrinsics, index, (3, 3))
        frame_ego_to_camera = _frame_calibration(
            ego_to_camera, index, (4, 4)
        )
        ground_truth_remaining = relative_trajectory(
            ground_truth_trajectory[index],
            ground_truth_trajectory[index + 1 : frame_count],
        )
        predicted_remaining = relative_trajectory(
            predicted_trajectory[index],
            predicted_trajectory[index + 1 : frame_count],
        )
        ground_truth_overlay = draw_future_trajectory(
            ground_truth_video[index],
            ground_truth_remaining,
            frame_intrinsics,
            frame_ego_to_camera,
            color_traj=(0, 200, 0),
            color_pt=(0, 200, 0),
        )
        predicted_overlay = draw_future_trajectory(
            predicted_video[index],
            predicted_remaining,
            frame_intrinsics,
            frame_ego_to_camera,
            color_traj=(0, 80, 255),
            color_pt=(0, 80, 255),
        )
        ground_truth_panel = _add_panel_title(
            ground_truth_overlay,
            f"GT future frame {index + 1}/{frame_count} + GT trajectory",
            (0, 150, 0),
        )
        predicted_panel = _add_panel_title(
            predicted_overlay,
            f"Predicted future frame {index + 1}/{frame_count} + predicted trajectory",
            (0, 70, 220),
        )
        comparison = torch.cat(
            [ground_truth_panel, predicted_panel], dim=1
        )
        Image.fromarray(comparison.numpy()).save(
            frames_dir / f"{index:02d}.png"
        )
        ground_truth_panels.append(ground_truth_panel)
        predicted_panels.append(predicted_panel)
        comparison_panels.append(comparison)

    ground_truth_panels = torch.stack(ground_truth_panels)
    predicted_panels = torch.stack(predicted_panels)
    comparison_panels = torch.stack(comparison_panels)
    video_fps = Fraction(str(float(fps))).limit_denominator(1000)
    write_video(
        str(output_dir / "gt_with_trajectory.mp4"),
        ground_truth_panels,
        fps=video_fps,
    )
    write_video(
        str(output_dir / "predicted_with_trajectory.mp4"),
        predicted_panels,
        fps=video_fps,
    )
    write_video(
        str(output_dir / "comparison.mp4"),
        comparison_panels,
        fps=video_fps,
    )
    return frame_count
