"""WAM (World Action Model) agent for NAVSIM evaluation."""

from __future__ import annotations

from contextlib import nullcontext
import logging
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
from omegaconf import DictConfig
import torch
from PIL import Image
from torchvision.transforms import functional as TVF

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


logger = logging.getLogger(__name__)

_INFERENCE_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def _normalize_inference_precision(precision: str) -> str:
    precision = str(precision).lower()
    if precision not in {"fp32", *_INFERENCE_DTYPES}:
        raise ValueError(
            f"Unsupported inference precision: {precision}. "
            "Expected one of: fp32, bf16, fp16"
        )
    return precision


from infer_wam import load_model


class WAMAgent(AbstractAgent):
    """NAVSIM agent backed by a WAM (World Action Model)."""

    def __init__(
        self,
        checkpoint_path: str,
        saved_config: str | DictConfig | None = None,
        num_inference_steps: int = 50,
        image_size: tuple = (272, 480),
        undistort: bool = True,
        action_mode: str = "offset",
        precision: str = "fp32",
        measure_efficiency: bool = False,
        model_config: str | DictConfig | None = None,
    ):
        # NAVSIM v2 adds a trajectory-sampling constructor argument.
        import inspect
        parameters = inspect.signature(AbstractAgent.__init__).parameters
        if "trajectory_sampling" in parameters:
            super().__init__(trajectory_sampling=TrajectorySampling(num_poses=8, interval_length=0.5))
        else:
            super().__init__()
        self.checkpoint_path = checkpoint_path
        self.model_config = model_config if model_config is not None else saved_config
        if self.model_config is None:
            raise ValueError("A WAM model configuration is required")
        self.num_inference_steps = num_inference_steps
        self.image_size = image_size
        self.undistort = bool(undistort)
        self.action_mode = action_mode
        self.precision = _normalize_inference_precision(precision)
        self.measure_efficiency = bool(measure_efficiency)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._rae = None
        self._last_inference_time_ms = None

    def name(self) -> str:
        return "wam_agent"

    def initialize(self) -> None:
        logger.info("Building WAM model from configs...")
        self._model = load_model(self.model_config, self.checkpoint_path, self.device)
        self.action_mode = getattr(self._model, "action_mode", self.action_mode)
        self._model.eval()
        logger.info(
            "WAM agent initialized (action_mode=%s, precision=%s, measure_efficiency=%s).",
            self.action_mode,
            self.precision,
            self.measure_efficiency,
        )

    @property
    def last_inference_time_ms(self) -> float | None:
        return self._last_inference_time_ms

    def get_efficiency_metadata(self) -> dict:
        stats = dict(getattr(self._model, "_evaluation_parameter_stats", {}))
        stats.update({
            "inference_mode": getattr(self._model, "inference_mode", "joint"),
            "precision": self.precision,
            "num_history_frames": int(self._model.num_hist_frames),
            "num_future_frames": 8,
            "num_inference_steps": int(self.num_inference_steps),
        })
        return stats

    def _timed_model_call(self, function):
        if not self.measure_efficiency:
            return function()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            result = function()
            end_event.record()
            end_event.synchronize()
            self._last_inference_time_ms = float(
                start_event.elapsed_time(end_event)
            )
        else:
            start_time = time.perf_counter()
            result = function()
            self._last_inference_time_ms = (
                time.perf_counter() - start_time
            ) * 1000.0
        return result

    def _inference_autocast_context(self):
        dtype = _INFERENCE_DTYPES.get(self.precision)
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig(
            cam_f0=True,
            cam_l0=False,
            cam_l1=False,
            cam_l2=False,
            cam_r0=False,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=False,
        )

    def _preprocess_images(self, cameras_list: List) -> torch.Tensor:
        """Load and preprocess 4 history images from camera list.

        Returns:
            [4, 3, H, W] tensor on device
        """
        images = []
        for cam in cameras_list:
            cam_f0 = cam.cam_f0
            img = cam_f0.image
            if isinstance(img, (str, Path)):
                img = Image.open(img).convert("RGB")
            elif isinstance(img, np.ndarray):
                img = Image.fromarray(img.astype(np.uint8))
            # Undistort (matching navsim_dataset preprocessing)
            if self.undistort and cam_f0.intrinsics is not None and cam_f0.distortion is not None:
                import cv2
                img_np = np.array(img, dtype=np.uint8)
                K = np.array(cam_f0.intrinsics, dtype=np.float64)
                dist = np.array(cam_f0.distortion, dtype=np.float64).flatten()
                h, w = img_np.shape[:2]
                new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0.0, (w, h))
                img_np = cv2.undistort(img_np, K, dist, None, new_K)
                img = Image.fromarray(img_np)
            # Resize to RAE expected input size
            img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
            tensor = TVF.to_tensor(img)
            images.append(tensor)
        return torch.stack(images).to(self.device)

    def _compute_rel_action(self, pose_a: np.ndarray, pose_b: np.ndarray) -> np.ndarray:
        """Compute relative action (dx, dy, dyaw) from pose_a to pose_b.

        All poses are (x, y, heading) in the same coordinate frame.
        The action is expressed in pose_a's local frame.
        """
        x_a, y_a, h_a = pose_a[0], pose_a[1], pose_a[2]
        x_b, y_b, h_b = pose_b[0], pose_b[1], pose_b[2]

        cos_h, sin_h = np.cos(h_a), np.sin(h_a)
        dx = cos_h * (x_b - x_a) + sin_h * (y_b - y_a)
        dy = -sin_h * (x_b - x_a) + cos_h * (y_b - y_a)
        dyaw = h_b - h_a

        return np.array([dx, dy, dyaw], dtype=np.float32)

    def _compute_history_actions(self, ego_statuses: List) -> torch.Tensor:
        """Compute 4 history actions from 4 ego_status poses.

        offset mode:     action[0]=0, action[i]=rel(pose[i-1], pose[i])
        trajectory mode: action[i]=rel(pose[-1], pose[i])  (last hist frame = ego frame)
        """
        poses = np.array([[float(s.ego_pose[0]), float(s.ego_pose[1]),
                           float(s.ego_pose[2])] for s in ego_statuses], dtype=np.float64)
        if self.action_mode == "trajectory":
            ref = poses[-1]
            actions = [self._compute_rel_action(ref, p) for p in poses]
        else:
            actions = [np.zeros(3, dtype=np.float32)]
            for i in range(1, len(poses)):
                actions.append(self._compute_rel_action(poses[i - 1], poses[i]))
        return torch.from_numpy(np.stack(actions)).float()

    def _cumsum_traj_with_yaw(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert (dx, dy, dyaw) steps to cumulative trajectory in frame-0 coords."""
        action_np = actions.float().cpu().numpy()
        traj = np.zeros((actions.shape[0], 2), dtype=np.float64)
        heading = 0.0
        for i in range(actions.shape[0]):
            dx, dy, dyaw = action_np[i, 0], action_np[i, 1], action_np[i, 2]
            cos_h, sin_h = np.cos(heading), np.sin(heading)
            traj[i, 0] = dx * cos_h - dy * sin_h
            traj[i, 1] = dx * sin_h + dy * cos_h
            heading += float(dyaw)
        return torch.from_numpy(traj.cumsum(axis=0)).float()

    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        """Compute future trajectory from history images and ego poses."""
        self.eval()
        _, pred_actions, hist_actions = self._run_inference(agent_input)
        poses = self._actions_to_poses(pred_actions, hist_actions=hist_actions)
        return Trajectory(
            poses,
            TrajectorySampling(num_poses=8, interval_length=0.5),
        )

    def compute_trajectory_with_video(self, agent_input: AgentInput):
        """Compute trajectory AND return generated video frames.

        Returns:
            (Trajectory, generated_images): generated_images is [12, 3, H, W]
            tensor on CPU (4 history + 8 predicted), values in [0, 1].
        """
        self.eval()
        gen_images, pred_actions, hist_actions = self._run_inference(
            agent_input, with_video=True
        )
        poses = self._actions_to_poses(pred_actions, hist_actions=hist_actions)
        trajectory = Trajectory(
            poses,
            TrajectorySampling(num_poses=8, interval_length=0.5),
        )
        return trajectory, gen_images

    def _run_inference(self, agent_input: AgentInput, with_video: bool = False):
        """Run variant-specific inference."""
        hist_images = self._preprocess_images(agent_input.cameras)  # [4, 3, H, W]
        hist_images = hist_images.unsqueeze(0)  # [1, 4, 3, H, W]

        hist_actions = self._compute_history_actions(agent_input.ego_statuses)  # [4, 3]
        hist_actions = hist_actions.unsqueeze(0).to(self.device)  # [1, 4, 3]

        last = agent_input.ego_statuses[-1]
        driving_cmd = torch.from_numpy(
            np.array(last.driving_command, dtype=np.float32)).unsqueeze(0).to(self.device)
        v = np.array(last.ego_velocity, dtype=np.float32)
        a = np.array(last.ego_acceleration, dtype=np.float32)
        ego_stat = torch.from_numpy(np.concatenate([v, a])).unsqueeze(0).to(self.device)

        def model_forward():
            return self._model.infer_joint(
                hist_images=hist_images, hist_actions=hist_actions,
                num_pred_frames=8, num_pred_steps=8, num_inference_steps=self.num_inference_steps,
                driving_command=driving_cmd, ego_status=ego_stat, decode_video=with_video,
            )

        with torch.no_grad(), self._inference_autocast_context():
            if self.measure_efficiency and not with_video:
                self._last_inference_time_ms = None
                gen_images, pred_actions = self._timed_model_call(model_forward)
            else:
                gen_images, pred_actions = model_forward()
        gen_images = (
            None if gen_images is None else gen_images.squeeze(0).float().cpu()
        )
        return (
            gen_images,
            pred_actions.squeeze(0).float().cpu(),
            hist_actions.squeeze(0).float().cpu(),
        )

    def _actions_to_poses(self, pred_actions: torch.Tensor, hist_actions: torch.Tensor = None) -> np.ndarray:
        """Convert actions to trajectory poses [8, 3].

        offset mode:     per-step (dx,dy,dyaw) → cumsum with heading rotation
        trajectory mode: actions ARE (x,y,yaw) in last-hist-frame (ego) coords
        """
        if self.action_mode == "trajectory":
            return pred_actions.numpy().astype(np.float32)
        traj_xy = self._cumsum_traj_with_yaw(pred_actions)  # [8, 2]
        dyaw = pred_actions[:, 2]
        headings = torch.cumsum(dyaw, dim=-1)  # [8]
        return torch.cat([traj_xy, headings.unsqueeze(-1)], dim=-1).numpy().astype(np.float32)
