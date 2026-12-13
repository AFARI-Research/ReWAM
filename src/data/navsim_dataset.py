"""NAVSIM dataset for WAM post-training.

Uses NAVSIM's native ``SceneFilter`` / ``filter_scenes`` for split-aware
token discovery, while returning the same data format as ``WAMDataset`` so
the existing training pipeline works unchanged.

Supports ``navtrain``, ``navtest``, ``mini`` and other NAVSIM splits that
are defined via scene_filter YAML configs.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info
from torchvision.transforms import functional as TF
from omegaconf import OmegaConf
from pyquaternion import Quaternion

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

from navsim.common.dataloader import filter_scenes
from navsim.common.dataclasses import SceneFilter

from .city_filter import CityFilter

logger = logging.getLogger(__name__)

# Default image preprocessing (matches BaseSequenceDataset convention)
def navsim_image_transform(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"Expected image with shape (H, W, C), got {image.shape}")
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def _rel_between_poses(A: np.ndarray, B: np.ndarray) -> list[float]:
    """Compute (dx, dy, dyaw) from pose A to pose B, in A's local frame."""
    R_A, t_A = A[:3, :3], A[:3, 3]
    R_B, t_B = B[:3, :3], B[:3, 3]
    R_rel = R_A.T @ R_B
    t_rel = R_A.T @ (t_B - t_A)
    return [float(t_rel[0]), float(t_rel[1]),
            float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))]


def compute_rel_actions_from_poses(ego2globals: list, mode: str = "offset", ref_frame: int = 0) -> torch.Tensor:
    """Compute relative (dx, dy, dyaw) from 4×4 ego-to-global matrices.

    Args:
        ego2globals: list of (4,4) arrays, length S.
        mode: ``"offset"`` — per-step from frame i-1 to i, action[0]=0.
              ``"trajectory"`` — each action relative to ``ref_frame``.
        ref_frame: index of the reference frame for trajectory mode.

    Returns ``[S, 3]`` tensor.
    """
    S = len(ego2globals)
    if mode == "trajectory":
        ref = np.asarray(ego2globals[ref_frame], dtype=np.float64)
        return torch.tensor([_rel_between_poses(ref, np.asarray(p, dtype=np.float64))
                             for p in ego2globals], dtype=torch.float32)

    actions = [[0.0, 0.0, 0.0]]
    for i in range(1, S):
        actions.append(_rel_between_poses(
            np.asarray(ego2globals[i - 1], dtype=np.float64),
            np.asarray(ego2globals[i], dtype=np.float64)))
    return torch.tensor(actions, dtype=torch.float32)


def _undistort_image(image: np.ndarray, camera_matrix, dist_coeffs, alpha: float = 0.0) -> np.ndarray:
    """Undistort an image using OpenCV.  Returns the undistorted image (cropped)."""
    if not _HAS_CV2:
        raise ImportError("undistort=True requires opencv-python (cv2)")

    if isinstance(camera_matrix, (list, tuple)) and len(camera_matrix) == 4:
        fx, fy, cx, cy = camera_matrix
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    else:
        K = np.array(camera_matrix, dtype=np.float64)
    dist = np.array(dist_coeffs, dtype=np.float64).flatten()

    h, w = image.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    undistorted = cv2.undistort(image, K, dist, None, new_K)
    return undistorted


def _build_ego2global(translation, rotation) -> np.ndarray:
    """Build 4×4 ego-to-global matrix from translation + quaternion rotation."""
    quat = Quaternion(*rotation)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat.rotation_matrix
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _resolve_split(split_name: str, navsim_root: str) -> tuple[SceneFilter, str]:
    """Resolve a NAVSIM split name to (SceneFilter, data_split).

    Loads the train_test_split YAML which contains both scene_filter and data_split.
    """
    navsim_root = Path(navsim_root)
    cfg_base = navsim_root / "navsim" / "planning" / "script" / "config" / "common"

    split_cfg_path = cfg_base / "train_test_split" / f"{split_name}.yaml"
    if not split_cfg_path.exists():
        raise FileNotFoundError(
            f"Split config not found: {split_cfg_path}. "
            f"Available: navtrain, navtest, mini, navmini, trainval, test"
        )
    split_cfg = OmegaConf.load(split_cfg_path)
    data_split = split_cfg.get("data_split", split_name)

    sf_cfg_path = cfg_base / "train_test_split" / "scene_filter" / f"{split_name}.yaml"
    if not sf_cfg_path.exists():
        raise FileNotFoundError(f"SceneFilter config not found: {sf_cfg_path}")
    sf_cfg = OmegaConf.load(sf_cfg_path)
    sf = SceneFilter(**{k: v for k, v in sf_cfg.items() if not k.startswith("_")})
    return sf, data_split


class NavSimWAMDataset(Dataset):
    """NAVSIM-backed dataset returning the same format as ``WAMDataset``.

    Uses NAVSIM's ``SceneFilter`` mechanism for split-aware token discovery.
    On ``__getitem__``, loads camera images from sensor blobs and computes
    relative ego-actions, returning exactly the same keys as ``WAMDataset``.
    ``return_trajectory_calibration`` additionally returns resize/undistort-
    aligned history camera intrinsics and an ego-to-camera transform.
    """

    dataset_name = "navsim_wam"

    def __init__(
        self,
        root: str | Path,
        sensor_blobs_path: str | Path,
        split: str = "navtrain",
        navsim_root: str | None = None,
        subsequence_length: int = 12,
        history_frames: int = 4,
        action_mode: str = "offset",
        frame_stride: int = 1,
        cameras: list[str] | None = None,
        sample_mode: str = "random",
        samples_per_epoch: int | None = None,
        resize_scale: float | tuple[int, int] | list[int] | None = None,
        patch_size: int | tuple[int, int] | list[int] | None = None,
        canonical_ego: bool = True,
        enable_color_jitter: bool = False,
        color_jitter_brightness: float = 0.0,
        color_jitter_contrast: float = 0.0,
        color_jitter_saturation: float = 0.0,
        color_jitter_hue: float = 0.0,
        enable_random_grayscale: bool = False,
        random_grayscale_prob: float = 0.0,
        enable_gaussian_blur: bool = False,
        gaussian_blur_prob: float = 0.0,
        gaussian_blur_kernel_size: int = 3,
        gaussian_blur_sigma: float | tuple[float, float] = (0.1, 2.0),
        seed: int = 0,
        cache_dir: str | None = None,
        undistort: bool = False,
        return_trajectory_calibration: bool = False,
        include_cities: list[str] | None = None,
        exclude_cities: list[str] | None = None,
    ) -> None:
        city_filter = CityFilter(include_cities, exclude_cities)
        self.root = Path(root)
        self.subsequence_length = int(subsequence_length)
        self.history_frames = int(history_frames)
        self.action_mode = action_mode
        self.frame_stride = int(frame_stride)
        self.cameras = cameras or ["CAM_F0"]
        self.sample_mode = sample_mode
        self.samples_per_epoch = samples_per_epoch
        self.canonical_ego = canonical_ego
        self.seed = seed
        self.epoch = 0

        # Image preprocessing
        self.resize_scale = resize_scale
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size) if patch_size > 0 else None
        elif isinstance(patch_size, (tuple, list)) and len(patch_size) == 2:
            self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        else:
            self.patch_size = None
        self.target_h = None
        self.target_w = None

        # Augmentation
        self.enable_color_jitter = enable_color_jitter
        self.color_jitter_brightness = float(color_jitter_brightness)
        self.color_jitter_contrast = float(color_jitter_contrast)
        self.color_jitter_saturation = float(color_jitter_saturation)
        self.color_jitter_hue = float(color_jitter_hue)
        self.enable_random_grayscale = enable_random_grayscale
        self.random_grayscale_prob = float(random_grayscale_prob)
        self.enable_gaussian_blur = enable_gaussian_blur
        self.gaussian_blur_prob = float(gaussian_blur_prob)
        self.cache_dir = Path(cache_dir) if cache_dir else (self.root / ".navsim_wam_cache")
        self.undistort = bool(undistort)
        self.return_trajectory_calibration = bool(return_trajectory_calibration)
        if self.undistort and not _HAS_CV2:
            raise ImportError("undistort=True requires opencv-python (cv2)")
        self.gaussian_blur_kernel_size = int(gaussian_blur_kernel_size)
        if isinstance(gaussian_blur_sigma, (tuple, list)):
            self.gaussian_blur_sigma = (float(gaussian_blur_sigma[0]), float(gaussian_blur_sigma[1]))
        else:
            self.gaussian_blur_sigma = (float(gaussian_blur_sigma), float(gaussian_blur_sigma))

        # Resolve split → (SceneFilter, data_split)
        if navsim_root is None:
            candidates = []
            if navsim_devkit_root := os.environ.get("NAVSIM_DEVKIT_ROOT"):
                candidates.append(Path(navsim_devkit_root))
            candidates.append(
                Path(__file__).resolve().parents[2] / "evaluation" / "navsim-v1"
            )
            navsim_root = None
            for c in candidates:
                if (c / "navsim" / "common" / "dataloader.py").exists():
                    navsim_root = str(c)
                    break
            if navsim_root is None:
                raise RuntimeError(
                    "Cannot find navsim-v1 installation. Set navsim_root explicitly."
                )
        self.navsim_root = str(navsim_root)

        sf, data_split = _resolve_split(split, navsim_root)

        # sensor_blobs_path auto-appends data_split (like NAVSIM convention)
        self.sensor_blobs_path = Path(sensor_blobs_path) / data_split

        # Data path: root points to the dataset root, logs are at {root}/navsim_logs/{data_split}
        log_path = self.root / "navsim_logs" / data_split
        if not log_path.exists():
            log_path = self.root

        self._scene_filter = sf
        self._all_frame_lists = self._load_or_build_cache(log_path, sf, split, data_split)
        if city_filter.enabled:
            filtered_tokens = city_filter.filter(
                list(self._all_frame_lists),
                lambda token: self._all_frame_lists[token][sf.num_history_frames - 1].get(
                    "map_location"
                ),
                f"NAVSIM {split} anchors",
            )
            self._all_frame_lists = {
                token: self._all_frame_lists[token] for token in filtered_tokens
            }
        self.tokens = list(self._all_frame_lists.keys())
        if len(self.tokens) == 0:
            raise ValueError(f"No scenes found for split '{split}' at {log_path}")
        logger.info(f"NavSimWAMDataset: {len(self.tokens)} scenes from split '{split}' (data: {data_split})")

    def _strip_frame(self, frame: dict) -> dict:
        """Keep only the fields actually used by the dataset, drop heavy annotations."""
        cam_data = {}
        for cam_name in self.cameras:
            if cam_name in frame.get("cams", {}):
                source_camera = frame["cams"][cam_name]
                cam_data[cam_name] = {
                    "data_path": source_camera["data_path"],
                    "cam_intrinsic": source_camera.get("cam_intrinsic"),
                    "distortion": source_camera.get("distortion"),
                }
                if self.return_trajectory_calibration:
                    cam_data[cam_name].update(
                        {
                            "sensor2lidar_rotation": source_camera.get(
                                "sensor2lidar_rotation"
                            ),
                            "sensor2lidar_translation": source_camera.get(
                                "sensor2lidar_translation"
                            ),
                        }
                    )
        stripped = {
            "cams": cam_data,
            "ego2global_translation": frame["ego2global_translation"],
            "ego2global_rotation": frame["ego2global_rotation"],
            "driving_command": frame.get("driving_command"),
            "ego_dynamic_state": frame.get("ego_dynamic_state"),
            "map_location": frame.get("map_location", ""),
        }
        if self.return_trajectory_calibration:
            stripped.update(
                {
                    "lidar2ego": frame.get("lidar2ego"),
                    "lidar2ego_rotation": frame.get("lidar2ego_rotation"),
                    "lidar2ego_translation": frame.get("lidar2ego_translation"),
                }
            )
        return stripped

    def _load_or_build_cache(self, log_path: Path, sf: SceneFilter, split: str, data_split: str) -> dict:
        """Load cached scene frames, or build and cache if not available."""
        # Include camera list in cache key to avoid stale cache when cameras change
        cam_key = "_".join(sorted(self.cameras))
        calibration_suffix = (
            "_trajectory_calib" if self.return_trajectory_calibration else ""
        )
        cache_path = self.cache_dir / (
            f"{split}_{data_split}_{cam_key}{calibration_suffix}.pkl"
        )

        if cache_path.exists():
            logger.info(f"Loading cached scene index from {cache_path}")
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        logger.info(f"Building scene index for split '{split}' (one-time, may take a while)...")
        raw_frame_lists = filter_scenes(log_path, sf)

        # Strip heavy unused fields (anns, lidar, traffic lights, extra cameras)
        frame_lists = {
            token: [self._strip_frame(f) for f in frames]
            for token, frames in raw_frame_lists.items()
        }
        del raw_frame_lists  # free original bloated data

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(frame_lists, f)
        logger.info(f"Cached {len(frame_lists)} stripped scenes to {cache_path}")
        return frame_lists

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.tokens)

    def _make_rng(self, index: int) -> np.random.RandomState:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        seed = self.seed + self.epoch * 1_000_003 + index * 9_973 + worker_id * 101
        return np.random.RandomState(seed)

    @staticmethod
    def _nearest_multiple(value: int, divisor: int) -> int:
        lower = max(divisor, (value // divisor) * divisor)
        upper = max(divisor, ((value + divisor - 1) // divisor) * divisor)
        return lower if (value - lower) <= (upper - value) else upper

    def _resolve_resize(self, h: int, w: int) -> tuple[int, int]:
        if self.resize_scale is None:
            th, tw = h, w
        elif isinstance(self.resize_scale, (int, float)):
            th, tw = max(1, int(round(h * self.resize_scale))), max(1, int(round(w * self.resize_scale)))
        else:
            th, tw = int(self.resize_scale[0]), int(self.resize_scale[1])
        if self.patch_size is not None:
            th = self._nearest_multiple(th, self.patch_size[0])
            tw = self._nearest_multiple(tw, self.patch_size[1])
        return th, tw

    def _load_and_preprocess_image(self, image_path: Path, intri=None, dist_coeffs=None) -> torch.Tensor:
        img_np = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)

        if self.undistort and intri is not None and dist_coeffs is not None:
            img_np = _undistort_image(img_np, intri, dist_coeffs)

        img = Image.fromarray(img_np)
        if self.resize_scale is not None:
            if self.target_h is None:
                self.target_h, self.target_w = self._resolve_resize(img.height, img.width)
            th, tw = self.target_h, self.target_w
            if th != img.height or tw != img.width:
                img = img.resize((tw, th), Image.BILINEAR)
        return navsim_image_transform(np.array(img, dtype=np.uint8))

    @staticmethod
    def _build_ego_to_camera(frame: dict, cam_data: dict) -> np.ndarray:
        """Build an OpenCV-style ego-to-camera transform for a NAVSIM frame."""
        rotation = cam_data.get("sensor2lidar_rotation")
        translation = cam_data.get("sensor2lidar_translation")
        if rotation is None or translation is None:
            raise ValueError(
                "NAVSIM calibration cache is missing sensor2lidar camera extrinsics"
            )

        sensor_to_lidar = np.eye(4, dtype=np.float64)
        sensor_to_lidar[:3, :3] = np.asarray(rotation, dtype=np.float64)
        sensor_to_lidar[:3, 3] = np.asarray(translation, dtype=np.float64)

        lidar_to_ego = frame.get("lidar2ego")
        if lidar_to_ego is None:
            rotation = frame.get("lidar2ego_rotation")
            translation = frame.get("lidar2ego_translation")
            if rotation is None or translation is None:
                raise ValueError(
                    "NAVSIM calibration cache is missing lidar-to-ego extrinsics"
                )
            lidar_to_ego = _build_ego2global(translation, rotation)
        lidar_to_ego = np.asarray(lidar_to_ego, dtype=np.float64)
        if lidar_to_ego.shape != (4, 4):
            raise ValueError(
                "Expected NAVSIM lidar2ego to have shape (4, 4), "
                f"got {lidar_to_ego.shape}"
            )

        # sensor_to_lidar maps camera coordinates to lidar coordinates and
        # lidar_to_ego maps lidar coordinates to ego coordinates.
        return np.linalg.inv(lidar_to_ego @ sensor_to_lidar).astype(np.float32)

    def _processed_camera_intrinsics(
        self,
        image_path: Path,
        cam_data: dict,
        target_height: int,
        target_width: int,
    ) -> np.ndarray:
        """Return intrinsics in the coordinate system of the returned image."""
        intrinsics = cam_data.get("cam_intrinsic")
        if intrinsics is None:
            raise ValueError("NAVSIM calibration cache is missing camera intrinsics")
        intrinsics = np.asarray(intrinsics, dtype=np.float64).copy()
        if intrinsics.shape == (4,):
            fx, fy, cx, cy = intrinsics.tolist()
            intrinsics = np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        if intrinsics.shape != (3, 3):
            raise ValueError(
                "Expected NAVSIM camera intrinsics to have shape (3, 3) or "
                f"(4,), got {intrinsics.shape}"
            )
        with Image.open(image_path) as image:
            original_width, original_height = image.size

        distortion = cam_data.get("distortion")
        if self.undistort and distortion is not None:
            if not _HAS_CV2:
                raise ImportError("undistort=True requires opencv-python (cv2)")
            intrinsics, _ = cv2.getOptimalNewCameraMatrix(
                intrinsics,
                np.asarray(distortion, dtype=np.float64).reshape(-1),
                (original_width, original_height),
                0.0,
                (original_width, original_height),
            )

        scale_x = float(target_width) / float(original_width)
        scale_y = float(target_height) / float(original_height)
        intrinsics[0, 0] *= scale_x
        intrinsics[0, 2] *= scale_x
        intrinsics[1, 1] *= scale_y
        intrinsics[1, 2] *= scale_y
        return intrinsics.astype(np.float32)

    def _sample_augmentation_params(self, rng: np.random.RandomState) -> dict[str, Any]:
        params = {
            "color_jitter_order": [],
            "brightness": 1.0,
            "contrast": 1.0,
            "saturation": 1.0,
            "hue": 0.0,
            "grayscale": False,
            "gaussian_blur_sigma": None,
        }
        if self.enable_color_jitter:
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            params["color_jitter_order"] = order
            params["brightness"] = float(rng.uniform(
                max(0, 1 - self.color_jitter_brightness),
                1 + self.color_jitter_brightness))
            params["contrast"] = float(rng.uniform(
                max(0, 1 - self.color_jitter_contrast),
                1 + self.color_jitter_contrast))
            params["saturation"] = float(rng.uniform(
                max(0, 1 - self.color_jitter_saturation),
                1 + self.color_jitter_saturation))
            params["hue"] = float(rng.uniform(-self.color_jitter_hue, self.color_jitter_hue))

        params["grayscale"] = (
            self.enable_random_grayscale and rng.random() < self.random_grayscale_prob
        )
        if self.enable_gaussian_blur and rng.random() < self.gaussian_blur_prob:
            params["gaussian_blur_sigma"] = float(rng.uniform(*self.gaussian_blur_sigma))
        return params

    def _apply_augmentations(self, image: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
        for tid in params["color_jitter_order"]:
            if tid == 0:
                image = TF.adjust_brightness(image, params["brightness"])
            elif tid == 1:
                image = TF.adjust_contrast(image, params["contrast"])
            elif tid == 2:
                image = TF.adjust_saturation(image, params["saturation"])
            elif tid == 3:
                image = TF.adjust_hue(image, params["hue"])

        if params["grayscale"]:
            image = TF.rgb_to_grayscale(image, num_output_channels=3)

        sigma = params["gaussian_blur_sigma"]
        if sigma is not None:
            image = TF.gaussian_blur(image, kernel_size=[self.gaussian_blur_kernel_size] * 2, sigma=[sigma, sigma])

        return image

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = self._make_rng(index)
        idx = index % len(self.tokens)
        token = self.tokens[idx]
        frame_list = self._all_frame_lists[token]

        total_available = len(frame_list)
        required_span = self.subsequence_length
        max_start = total_available - required_span
        if max_start < 0:
            raise RuntimeError(
                f"Scene {token} has {total_available} frames, need {required_span}"
            )
        start = 0 if self.sample_mode == "ordered" else rng.randint(0, max_start + 1)

        frame_indices = [start + s * self.frame_stride for s in range(self.subsequence_length)]

        # Collect ego2global matrices
        ego2globals = []
        for fi in frame_indices:
            frame = frame_list[fi]
            ego2globals.append(_build_ego2global(
                frame["ego2global_translation"], frame["ego2global_rotation"]))

        actions = compute_rel_actions_from_poses(ego2globals, mode=self.action_mode,
                                                  ref_frame=self.history_frames - 1)

        # Load camera images
        images = []
        augmentation_params = self._sample_augmentation_params(rng)
        for fi in frame_indices:
            frame = frame_list[fi]
            cam_data = frame["cams"][self.cameras[0]]
            img_path = self.sensor_blobs_path / cam_data["data_path"]
            img_tensor = self._load_and_preprocess_image(
                img_path,
                intri=cam_data.get("cam_intrinsic"),
                dist_coeffs=cam_data.get("distortion"),
            )
            img_tensor = self._apply_augmentations(img_tensor, augmentation_params)
            images.append(img_tensor)

        images = torch.stack(images, dim=0)  # [S, 3, H, W]

        # Driving command from last history frame
        cmd = np.asarray(frame_list[frame_indices[self.history_frames - 1]]["driving_command"], dtype=np.float32)

        # Ego status [vx, vy, ax, ay] from last history frame
        last_hist_frame = frame_list[frame_indices[self.history_frames - 1]]
        ego_dyn = last_hist_frame.get("ego_dynamic_state")
        if ego_dyn is not None:
            ego_status = torch.tensor(ego_dyn, dtype=torch.float32)
        else:
            ego_status = torch.zeros(4, dtype=torch.float32)

        # Ego poses for all frames (as 4x4, just the S frames for compatibility)
        ego_poses_s = torch.stack([
            torch.from_numpy(np.asarray(ego2globals[i], dtype=np.float32))
            for i in range(len(frame_indices))
        ], dim=0)

        output = {
            "dataset_name": self.dataset_name,
            "sequence_index": idx,
            "sequence_name": token,
            "scene_token": token,
            "map_location": frame_list[frame_indices[0]].get("map_location", ""),
            "sequence_total_length": int(total_available),
            "subsequence_length": len(frame_indices),
            "subsequence_start_idx": int(start),
            "frame_indices": [int(fi) for fi in frame_indices],
            "camera_names": list(self.cameras),
            "images": images,
            "actions": actions,
            "driving_command": torch.from_numpy(cmd),
            "ego_status": ego_status,
            "ego_poses": ego_poses_s,
            "planning": {
                "driving_command": [
                    np.asarray(frame_list[fi]["driving_command"], dtype=np.float32)
                    for fi in frame_indices
                ],
            },
        }
        if self.return_trajectory_calibration:
            history_frame = frame_list[frame_indices[self.history_frames - 1]]
            camera_name = self.cameras[0]
            history_camera = history_frame["cams"][camera_name]
            history_image_path = self.sensor_blobs_path / history_camera["data_path"]
            target_height, target_width = images.shape[-2:]
            output["history_camera_intrinsics"] = torch.from_numpy(
                self._processed_camera_intrinsics(
                    history_image_path,
                    history_camera,
                    target_height,
                    target_width,
                )
            )
            output["history_ego_to_camera"] = torch.from_numpy(
                self._build_ego_to_camera(history_frame, history_camera)
            )
        return output
