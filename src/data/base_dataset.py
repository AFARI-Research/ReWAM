from __future__ import annotations

import pickle as pkl
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info
from torchvision.transforms import functional as TF
import torch.nn.functional as F

from .city_filter import CityFilter


SEQUENCE_INDEX_FILENAME = "sequence_index.pkl"
SEQUENCE_INDEX_VERSION = 1






def default_image_transform(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 3:
        raise ValueError(f"Expected image with shape (H, W, C), got {image.shape}")
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)








def default_matrix_transform(matrix: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(matrix, dtype=np.float32))


def _to_pair(value: int | tuple[int, int] | list[int] | None, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        height, width = int(value[0]), int(value[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"{name} values must be positive, got {value}")
        return height, width
    raise ValueError(f"{name} must be an int or a pair of ints, got {value}")


def _to_range(
    value: float | tuple[float, float] | list[float],
    name: str,
    center: float = 1.0,
    non_negative: bool = True,
) -> tuple[float, float]:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        low, high = float(value[0]), float(value[1])
    else:
        value = float(value)
        if non_negative and value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
        low, high = center - value, center + value
        if non_negative:
            low = max(0.0, low)
    if low > high:
        raise ValueError(f"{name} range must satisfy low <= high, got {(low, high)}")
    return low, high


def _to_positive_range(
    value: float | tuple[float, float] | list[float],
    name: str,
) -> tuple[float, float]:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        low, high = float(value[0]), float(value[1])
    else:
        low = high = float(value)
    if low < 0 or high < 0:
        raise ValueError(f"{name} must be non-negative, got {(low, high)}")
    if low > high:
        raise ValueError(f"{name} range must satisfy low <= high, got {(low, high)}")
    return low, high


class BaseSequenceDataset(Dataset):
    """
    Base dataset for multi-frame driving sequences exported as sequence folders.

    Expected folder layout:
        root/
            split/
                sequence/
                    metadata.pkl
                    images/CAM_*/000000.png
    """

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        subsequence_length: int = 8,
        frame_stride: int = 1,
        cameras: list[str] | None = None,
        sample_mode: str = "random",
        samples_per_epoch: int | None = None,
        resize_scale: float | tuple[int, int] | list[int] | None = None,
        patch_size: int | tuple[int, int] | list[int] | None = None,
        canonical_ego: bool = True,
        image_transform: Any = None,
        camera_param_transform: Any = None,
        ego_pose_transform: Any = None,
        enable_color_jitter: bool = False,
        color_jitter_brightness: float | tuple[float, float] = 0.0,
        color_jitter_contrast: float | tuple[float, float] = 0.0,
        color_jitter_saturation: float | tuple[float, float] = 0.0,
        color_jitter_hue: float | tuple[float, float] = 0.0,
        enable_random_grayscale: bool = False,
        random_grayscale_prob: float = 0.0,
        enable_gaussian_blur: bool = False,
        gaussian_blur_prob: float = 0.0,
        gaussian_blur_kernel_size: int | tuple[int, int] | list[int] = 3,
        gaussian_blur_sigma: float | tuple[float, float] | list[float] = (0.1, 2.0),
        seed: int = 0,
        include_cities: list[str] | None = None,
        exclude_cities: list[str] | None = None,
    ) -> None:
        city_filter = CityFilter(include_cities, exclude_cities)
        self.root = Path(root)
        self.split = split
        self.subsequence_length = subsequence_length
        self.frame_stride = frame_stride
        self.cameras = cameras
        self.sample_mode = sample_mode
        self.samples_per_epoch = samples_per_epoch
        self.resize_scale = resize_scale
        self.patch_size = _to_pair(patch_size, "patch_size")
        self.canonical_ego = canonical_ego
        self.image_transform = image_transform or default_image_transform
        self.camera_param_transform = camera_param_transform or default_matrix_transform
        self.ego_pose_transform = ego_pose_transform or default_matrix_transform
        self.enable_color_jitter = enable_color_jitter
        self.color_jitter_brightness = _to_range(
            color_jitter_brightness, "color_jitter_brightness"
        )
        self.color_jitter_contrast = _to_range(
            color_jitter_contrast, "color_jitter_contrast"
        )
        self.color_jitter_saturation = _to_range(
            color_jitter_saturation, "color_jitter_saturation"
        )
        self.color_jitter_hue = _to_range(
            color_jitter_hue, "color_jitter_hue", center=0.0, non_negative=False
        )
        self.enable_random_grayscale = enable_random_grayscale
        self.random_grayscale_prob = float(random_grayscale_prob)
        self.enable_gaussian_blur = enable_gaussian_blur
        self.gaussian_blur_prob = float(gaussian_blur_prob)
        self.gaussian_blur_kernel_size = _to_pair(
            gaussian_blur_kernel_size, "gaussian_blur_kernel_size"
        )
        self.gaussian_blur_sigma = _to_positive_range(
            gaussian_blur_sigma, "gaussian_blur_sigma"
        )
        self.seed = seed
        self.epoch = 0

        if self.random_grayscale_prob < 0 or self.random_grayscale_prob > 1:
            raise ValueError("random_grayscale_prob must be in [0, 1]")
        if self.gaussian_blur_prob < 0 or self.gaussian_blur_prob > 1:
            raise ValueError("gaussian_blur_prob must be in [0, 1]")
        if self.gaussian_blur_kernel_size[0] % 2 == 0 or self.gaussian_blur_kernel_size[1] % 2 == 0:
            raise ValueError("gaussian_blur_kernel_size must be odd")

        indexed_sequence_metas = self._load_sequence_index()
        if indexed_sequence_metas is None:
            self.sequence_dirs = self._discover_sequence_dirs()
            self.sequence_metas = [
                self._load_sequence_meta(seq_dir) for seq_dir in self.sequence_dirs
            ]
        else:
            self.sequence_metas = indexed_sequence_metas
            self.sequence_dirs = [
                sequence_meta["sequence_dir"]
                for sequence_meta in self.sequence_metas
            ]
        self.sequence_metas = [
            sequence_meta
            for sequence_meta in self.sequence_metas
            if self._is_sequence_valid(sequence_meta)
        ]
        if len(self.sequence_metas) == 0:
            raise ValueError("No sequence is long enough for the current sampling setup.")
        if city_filter.enabled:
            self._warn_missing_city_index()
            self.sequence_metas = city_filter.filter(
                self.sequence_metas, self._sequence_city, f"{self.root}/{self.split} sequences"
            )
            self.sequence_dirs = [meta["sequence_dir"] for meta in self.sequence_metas]
        print(f"Totally {len(self.sequence_metas)} sequences found!")

    @staticmethod
    def _sequence_city(sequence_meta: dict[str, Any]) -> str:
        if "map_location" not in sequence_meta:
            metadata_path = Path(sequence_meta["sequence_dir"]) / "metadata.pkl"
            with metadata_path.open("rb") as file:
                sequence_meta["map_location"] = pkl.load(file).get("map_location")
        return sequence_meta["map_location"]

    def _warn_missing_city_index(self) -> None:
        if any("map_location" not in meta for meta in self.sequence_metas):
            warnings.warn(
                "City filtering needs metadata.pkl reads because the sequence index "
                "lacks map_location. Rebuild it with tools/build_sequence_index.py "
                "--overwrite to cache cities and avoid per-rank metadata reads.",
                RuntimeWarning,
                stacklevel=2,
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        print(f"[BaseSequenceDataset.set_epoch] epoch={epoch}", flush=True)

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.sequence_metas)

    def _discover_sequence_dirs(self) -> list[Path]:
        search_root = self._sequence_search_root()
        if not search_root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {search_root}")
        return sorted(
            seq_dir
            for seq_dir in search_root.iterdir()
            if seq_dir.is_dir() and (seq_dir / "metadata.pkl").exists()
        )

    def _sequence_search_root(self) -> Path:
        return self.root / self.split if self.split else self.root

    def _load_sequence_index(self) -> list[dict[str, Any]] | None:
        search_root = self._sequence_search_root()
        index_path = search_root / SEQUENCE_INDEX_FILENAME
        if not index_path.exists():
            return None

        with open(index_path, "rb") as file:
            index = pkl.load(file)

        if not isinstance(index, dict):
            raise ValueError(f"Invalid sequence index format: {index_path}")
        if index.get("version") != SEQUENCE_INDEX_VERSION:
            raise ValueError(
                f"Unsupported sequence index version in {index_path}: "
                f"{index.get('version')}"
            )
        if index.get("split") != search_root.name:
            raise ValueError(
                f"Sequence index split mismatch in {index_path}: "
                f"{index.get('split')} != {search_root.name}"
            )

        entries = index.get("sequences")
        if not isinstance(entries, list):
            raise ValueError(f"Missing sequence list in index: {index_path}")

        sequence_metas = []
        seen_paths = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid sequence entry in index: {index_path}")

            sequence_path = entry.get("sequence_path")
            if not isinstance(sequence_path, str) or not sequence_path:
                raise ValueError(f"Invalid sequence path in index: {index_path}")
            relative_path = Path(sequence_path)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(
                    f"Sequence path must be relative to {search_root}: {sequence_path}"
                )
            if sequence_path in seen_paths:
                raise ValueError(
                    f"Duplicate sequence path in index {index_path}: {sequence_path}"
                )
            seen_paths.add(sequence_path)

            sequence_length = entry.get("sequence_length")
            if not isinstance(sequence_length, int) or sequence_length < 0:
                raise ValueError(
                    f"Invalid sequence length for {sequence_path}: {sequence_length}"
                )
            available_cameras = entry.get("available_cameras")
            if (
                not isinstance(available_cameras, list)
                or not available_cameras
                or not all(isinstance(camera, str) for camera in available_cameras)
                or len(set(available_cameras)) != len(available_cameras)
            ):
                raise ValueError(
                    f"Invalid camera list for {sequence_path}: {available_cameras}"
                )

            sequence_meta = {
                "sequence_dir": search_root / relative_path,
                "sequence_length": sequence_length,
                "available_cameras": list(available_cameras),
            }
            if "map_location" in entry:
                sequence_meta["map_location"] = entry["map_location"]
            sequence_metas.append(sequence_meta)

        return sequence_metas

    def _load_sequence_meta(self, sequence_dir: Path) -> dict[str, Any]:
        metadata = {"sequence_dir": sequence_dir}
        available_cameras = [p.name for p in sorted(list((sequence_dir / "images").iterdir()))]
        sequence_length = len(list((sequence_dir / "images" / available_cameras[0]).glob('*')))
        metadata["sequence_length"] = sequence_length
        metadata["available_cameras"] = available_cameras
        return metadata

    def _required_sequence_span(self) -> int:
        return 1 + (self.subsequence_length - 1) * self.frame_stride

    def _is_sequence_valid(self, sequence_meta: dict[str, Any]) -> bool:
        return sequence_meta["sequence_length"] >= self._required_sequence_span()

    def _make_rng(self, index: int) -> random.Random:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        seed = (
            self.seed
            + self.epoch * 1_000_003
            + index * 9_973
            + worker_id * 101
        )
        return random.Random(seed)

    def _sample_sequence_index(self, index: int, rng: random.Random) -> int:
        if len(self.sequence_metas) == 0:
            raise ValueError("No valid sequence folders were found.")
        return index % len(self.sequence_metas)

    def _resolve_cameras(self, sequence_meta: dict[str, Any]) -> list[str]:
        if self.cameras is None:
            return list(sequence_meta["available_cameras"])
        available = set(sequence_meta["available_cameras"])
        cameras = [camera_name for camera_name in self.cameras if camera_name in available]
        if len(cameras) == 0:
            raise ValueError(
                f"No requested cameras found in sequence {sequence_meta['sequence_name']}"
            )
        return cameras

    def _sample_frame_indices(
        self,
        sequence_meta: dict[str, Any],
        rng: random.Random,
    ) -> tuple[list[int], int]:
        total_frames = sequence_meta["sequence_length"]
        if total_frames <= 0:
            raise ValueError(f"Invalid empty sequence: {sequence_meta['sequence_name']}")

        required_span = self._required_sequence_span()
        if total_frames < required_span:
            raise ValueError(
                f"Sequence {sequence_meta['sequence_name']} is too short: "
                f"{total_frames} < {required_span}"
            )

        max_start = total_frames - required_span
        start = 0 if self.sample_mode == "ordered" else rng.randint(0, max_start)
        frame_indices = [
            start + step * self.frame_stride
            for step in range(self.subsequence_length)
        ]
        return frame_indices, start

    def _nearest_multiple(self, value: int, divisor: int) -> int:
        if divisor <= 0:
            raise ValueError(f"divisor must be positive, got {divisor}")
        lower = max(divisor, (value // divisor) * divisor)
        upper = max(divisor, ((value + divisor - 1) // divisor) * divisor)
        if value - lower <= upper - value:
            return lower
        return upper

    def _resolve_resize_shape(self, height: int, width: int) -> tuple[int, int]:
        if self.resize_scale is None:
            target_height, target_width = height, width
        elif isinstance(self.resize_scale, (float, int)):
            scale = float(self.resize_scale)
            if scale <= 0:
                raise ValueError(f"resize_scale must be positive, got {self.resize_scale}")
            target_height = max(1, int(round(height * scale)))
            target_width = max(1, int(round(width * scale)))
        elif isinstance(self.resize_scale, (tuple, list)) and len(self.resize_scale) == 2:
            target_height = max(1, int(self.resize_scale[0]))
            target_width = max(1, int(self.resize_scale[1]))
        else:
            raise ValueError(
                f"resize_scale must be float or [height, width], got {self.resize_scale}"
            )

        if self.patch_size is not None:
            patch_height, patch_width = self.patch_size
            target_height = self._nearest_multiple(target_height, patch_height)
            target_width = self._nearest_multiple(target_width, patch_width)

        return target_height, target_width

    def _resize_image(self, image: Image.Image, target_height: int, target_width: int) -> Image.Image:
        if image.size == (target_width, target_height):
            return image
        return image.resize((target_width, target_height), resample=Image.BILINEAR)


    def _resize_intrinsics(
        self,
        intrinsics: np.ndarray,
        original_height: int,
        original_width: int,
        target_height: int,
        target_width: int,
    ) -> np.ndarray:
        resized_intrinsics = np.asarray(intrinsics, dtype=np.float32).copy()
        scale_width = target_width / original_width
        scale_height = target_height / original_height
        resized_intrinsics[0, 0] *= scale_width
        resized_intrinsics[0, 2] *= scale_width
        resized_intrinsics[1, 1] *= scale_height
        resized_intrinsics[1, 2] *= scale_height
        return resized_intrinsics

    def _uniform(self, rng: random.Random, value_range: tuple[float, float]) -> float:
        low, high = value_range
        if low == high:
            return low
        return rng.uniform(low, high)

    def _closed_form_inverse_se3(self, se3: np.ndarray) -> np.ndarray:
        if se3.shape[-2:] not in {(4, 4), (3, 4)}:
            raise ValueError(f"se3 must be of shape (4,4) or (3,4), got {se3.shape}")

        if se3.shape == (3, 4):
            full_se3 = np.eye(4, dtype=np.float32)
            full_se3[:3, :4] = se3.astype(np.float32)
            se3 = full_se3
        else:
            se3 = se3.astype(np.float32)

        rotation = se3[:3, :3]
        translation = se3[:3, 3:4]

        inverse = np.eye(4, dtype=np.float32)
        rotation_t = rotation.T
        inverse[:3, :3] = rotation_t
        inverse[:3, 3:4] = -rotation_t @ translation
        return inverse



    def _sample_augmentation_params(self, rng: random.Random) -> dict[str, Any]:
        augmentation_params = {
            "apply_color_jitter": False,
            "color_jitter_order": [],
            "brightness_factor": 1.0,
            "contrast_factor": 1.0,
            "saturation_factor": 1.0,
            "hue_factor": 0.0,
            "apply_random_grayscale": False,
            "apply_gaussian_blur": False,
            "gaussian_blur_sigma": 0.0,
        }

        if self.enable_color_jitter:
            augmentation_params["apply_color_jitter"] = True
            color_jitter_order = [0, 1, 2, 3]
            rng.shuffle(color_jitter_order)
            augmentation_params["color_jitter_order"] = color_jitter_order
            augmentation_params["brightness_factor"] = self._uniform(
                rng, self.color_jitter_brightness
            )
            augmentation_params["contrast_factor"] = self._uniform(
                rng, self.color_jitter_contrast
            )
            augmentation_params["saturation_factor"] = self._uniform(
                rng, self.color_jitter_saturation
            )
            augmentation_params["hue_factor"] = self._uniform(
                rng, self.color_jitter_hue
            )

        if self.enable_random_grayscale:
            augmentation_params["apply_random_grayscale"] = (
                rng.random() < self.random_grayscale_prob
            )

        if self.enable_gaussian_blur:
            augmentation_params["apply_gaussian_blur"] = (
                rng.random() < self.gaussian_blur_prob
            )
            augmentation_params["gaussian_blur_sigma"] = self._uniform(
                rng, self.gaussian_blur_sigma
            )

        return augmentation_params

    def _apply_image_augmentations(
        self,
        image: Image.Image,
        augmentation_params: dict[str, Any] | None,
    ) -> Image.Image:
        if augmentation_params is None:
            return image

        if augmentation_params["apply_color_jitter"]:
            for transform_id in augmentation_params["color_jitter_order"]:
                if transform_id == 0:
                    image = TF.adjust_brightness(image, augmentation_params["brightness_factor"])
                elif transform_id == 1:
                    image = TF.adjust_contrast(image, augmentation_params["contrast_factor"])
                elif transform_id == 2:
                    image = TF.adjust_saturation(image, augmentation_params["saturation_factor"])
                elif transform_id == 3:
                    image = TF.adjust_hue(image, augmentation_params["hue_factor"])

        if augmentation_params["apply_random_grayscale"]:
            image = TF.rgb_to_grayscale(image, num_output_channels=3)

        if augmentation_params["apply_gaussian_blur"]:
            sigma = augmentation_params["gaussian_blur_sigma"]
            image = TF.gaussian_blur(
                image,
                kernel_size=list(self.gaussian_blur_kernel_size),
                sigma=[sigma, sigma],
            )

        return image

    def _load_image(self, image_path: Path) -> Any:
        image = Image.open(image_path).convert("RGB")
        image = np.array(image, dtype=np.uint8)
        return self.image_transform(image)


    def _build_camera_item(
        self,
        sequence_dir: Path,
        relative_image_path: str,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        camera_name: str,
        augmentation_params: dict[str, Any] | None = None,
        ego2global_ref: np.ndarray | None = None,
    ) -> dict[str, Any]:
        image_path = sequence_dir / "images" / relative_image_path
        image_pil = Image.open(image_path).convert("RGB")
        original_width, original_height = image_pil.size
        target_height, target_width = self._resolve_resize_shape(original_height, original_width)
        # use ego pose of reference frame as reference coordinate
        if ego2global_ref is not None:
            extrinsics = extrinsics @ ego2global_ref
        resized_intrinsics = self._resize_intrinsics(
            intrinsics=intrinsics,
            original_height=original_height,
            original_width=original_width,
            target_height=target_height,
            target_width=target_width,
        )
        image_pil = self._resize_image(image_pil, target_height, target_width)
        image_pil = self._apply_image_augmentations(image_pil, augmentation_params)
        image = self.image_transform(np.array(image_pil, dtype=np.uint8))
        resized_intrinsics = self.camera_param_transform(resized_intrinsics)
        extrinsics = self.camera_param_transform(extrinsics)
        return {
            "camera_name": camera_name,
            "image_path": str(image_path),
            "image": image,
            "intrinsics": resized_intrinsics,
            "extrinsics": extrinsics,
        }

    def _build_frame_item(
        self,
        sequence_meta: dict[str, Any],
        sequence_dir: Path,
        cameras: list[str],
        frame_index: int,
        augmentation_params: dict[str, Any] | None = None,
        ego2global_ref: np.ndarray | None = None,
    ) -> dict[str, Any]:
        per_frame_images = sequence_meta["images"][frame_index]
        per_frame_intrinsics = sequence_meta["intrinsics"][frame_index]
        per_frame_extrinsics = sequence_meta["extrinsics"][frame_index]

        camera_items = [
            self._build_camera_item(
                sequence_dir=sequence_dir,
                relative_image_path=per_frame_images[camera_name],
                intrinsics=per_frame_intrinsics[camera_name],
                extrinsics=per_frame_extrinsics[camera_name],
                camera_name=camera_name,
                augmentation_params=augmentation_params,
                ego2global_ref=ego2global_ref,
            )
            for camera_name in cameras
        ]

        return {
            "frame_idx": int(frame_index),
            "timestamp": sequence_meta["timestamps"][frame_index],
            "frame_token": sequence_meta["frame_tokens"][frame_index],
            "ego_pose": self.ego_pose_transform(sequence_meta["ego2globals"][frame_index]),
            "ego_dynamic_state": sequence_meta["ego_dynamic_states"][frame_index],
            "cameras": camera_items,
        }
