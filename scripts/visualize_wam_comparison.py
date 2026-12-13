"""Render NAVSIM ground truth, WAM prediction, and a fixed-frame BEV."""

from dataclasses import replace

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw
import torch

from navsim.visualization.bev import (
    add_annotations_to_bev_ax,
    add_map_to_bev_ax,
    add_trajectory_to_bev_ax,
)
from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_ax, configure_bev_ax
from nuplan.common.actor_state.state_representation import StateSE2
from utils.trajectory_visualization import draw_future_trajectory
from visualize_wam_counterfactual import (
    COMMANDS,
    FPS,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    _load_visualization_inputs,
    _processed_calibration,
    _remaining_trajectory,
    _save_video,
    _with_panel_title,
)


GT_COLOR = "#00aa00"
PREDICTION_COLOR = "#0066ff"


def _annotations_in_anchor(frame, anchor):
    boxes = np.asarray(frame.annotations.boxes, dtype=np.float32).copy()
    pose = np.asarray(frame.ego_status.ego_pose, dtype=np.float64)
    if len(boxes):
        local = boxes[:, :2].astype(np.float64)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        dx = pose[0] + c * local[:, 0] - s * local[:, 1] - anchor[0]
        dy = pose[1] + s * local[:, 0] + c * local[:, 1] - anchor[1]
        c, s = np.cos(anchor[2]), np.sin(anchor[2])
        boxes[:, 0] = c * dx + s * dy
        boxes[:, 1] = -s * dx + c * dy
        yaw = boxes[:, 6] + pose[2] - anchor[2]
        boxes[:, 6] = np.arctan2(np.sin(yaw), np.cos(yaw))
    return replace(frame.annotations, boxes=boxes)


def _render_bev(scene, index, gt, prediction, gt_pose, predicted_pose, suffix):
    anchor = np.asarray(scene.frames[HISTORY_FRAMES - 1].ego_status.ego_pose, dtype=np.float64)
    figure = Figure(figsize=BEV_PLOT_CONFIG["figure_size"], dpi=100)
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    add_map_to_bev_ax(ax, scene.map_api, StateSE2(*anchor))
    add_annotations_to_bev_ax(ax, _annotations_in_anchor(scene.frames[index], anchor), add_ego=False)
    for trajectory, name, color in ((gt, "human", GT_COLOR), (prediction, "agent", PREDICTION_COLOR)):
        style = dict(TRAJECTORY_CONFIG[name], fill_color=color, line_color=color, marker_edge_color="black")
        add_trajectory_to_bev_ax(ax, trajectory, style)
    ax.scatter(gt_pose[1], gt_pose[0], color=GT_COLOR, s=65, edgecolors="black", zorder=6)
    ax.scatter(predicted_pose[1], predicted_pose[0], color=PREDICTION_COLOR, s=40, edgecolors="black", zorder=7)
    configure_bev_ax(ax)
    configure_ax(ax)
    ax.set_title(f"GT map/annotations reference | {suffix}", fontsize=9)
    ax.plot([], [], color=GT_COLOR, marker="o", label="GT action / ego")
    ax.plot([], [], color=PREDICTION_COLOR, marker="o", label="Predicted action / ego")
    ax.legend(loc="upper right", fontsize=7)
    figure.tight_layout()
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())
    return _with_panel_title(image, "Fixed H4-frame BEV; annotations are GT reference", (90, 90, 90))


def _fit_bev(image, size):
    resized = image.copy()
    resized.thumbnail((size, size), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (size, size), "white")
    panel.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return panel


def _compose_frame(gt, prediction, bev, header):
    height = gt.height
    canvas = Image.new("RGB", (gt.width + prediction.width + height, height + 30), "white")
    canvas.paste(gt, (0, 30))
    canvas.paste(prediction, (gt.width, 30))
    canvas.paste(_fit_bev(bev, height), (gt.width + prediction.width, 30))
    ImageDraw.Draw(canvas).text((10, 9), header, fill="black")
    return canvas


def _render_frames(scene, raw_frames, gt_images, generated_images, prediction, header, undistort):
    history = scene.get_history_trajectory(HISTORY_FRAMES).poses.astype(np.float32)
    gt = scene.get_future_trajectory(FUTURE_FRAMES)
    full_gt = np.concatenate([history, gt.poses])
    full_prediction = np.concatenate([history, prediction.poses])
    gt_panels, generated_panels, bev_panels, comparisons = [], [], [], []
    for index, gt_rgb in enumerate(gt_images):
        is_history = index < HISTORY_FRAMES
        time_index = index - HISTORY_FRAMES + 1
        label = f"H{index + 1}" if is_history else f"F{time_index}"
        suffix = f"{label} t={time_index / FPS:+.1f}s"
        calibration = _processed_calibration(
            scene.frames[index].cameras.cam_f0, raw_frames[index], *gt_rgb.shape[-2:], undistort,
        )
        gt_overlay = draw_future_trajectory(
            gt_rgb, _remaining_trajectory(full_gt, index), *calibration,
            color_traj=(0, 200, 0), color_pt=(0, 200, 0),
        )
        generated_overlay = draw_future_trajectory(
            generated_images[index], _remaining_trajectory(full_prediction, index), *calibration,
            color_traj=(0, 80, 255), color_pt=(0, 80, 255),
        )
        gt_panel = _with_panel_title(
            Image.fromarray(gt_overlay.numpy()), f"GT RGB + GT action (green) | {suffix}", (0, 180, 0),
        )
        phase = "Condition" if is_history else "Generated"
        generated_panel = _with_panel_title(
            Image.fromarray(generated_overlay.numpy()),
            f"{phase} RGB + predicted action (blue) | {suffix}", (0, 90, 255),
        )
        bev = _render_bev(scene, index, gt, prediction, full_gt[index], full_prediction[index], suffix)
        gt_panels.append(gt_panel)
        generated_panels.append(generated_panel)
        bev_panels.append(bev)
        comparisons.append(_compose_frame(gt_panel, generated_panel, bev, header))
    return gt_panels, generated_panels, bev_panels, comparisons


@torch.inference_mode()
def visualize_comparison(args, data_root):
    agent, scene, raw_frames, images = _load_visualization_inputs(args, data_root)
    agent_input = scene.get_agent_input()
    command = args.commands[0]
    if command != "observed":
        last = agent_input.ego_statuses[-1]
        command_vector = np.eye(4, dtype=np.float32)[COMMANDS.index(command)]
        agent_input.ego_statuses[-1] = replace(last, driving_command=command_vector)
    torch.manual_seed(args.seed)
    prediction, decoded = agent.compute_trajectory_with_video(agent_input)
    images = images.float().cpu()
    generated = torch.cat([images[:HISTORY_FRAMES], decoded[HISTORY_FRAMES:]]).clamp(0, 1)

    gt, prediction_panels, bev, comparison = _render_frames(
        scene, raw_frames, images, generated, prediction, f"token={args.token}", agent.undistort,
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    _save_video(output / "comparison.mp4", comparison)
    _save_video(output / "gt_with_trajectory.mp4", gt)
    _save_video(output / "generated_with_trajectory.mp4", prediction_panels)
    _save_video(output / "bev_reference_with_trajectory.mp4", [_fit_bev(frame, 600) for frame in bev])
    torch.save(torch.as_tensor(prediction.poses, dtype=torch.float32), output / f"{command}_trajectory.pt")
