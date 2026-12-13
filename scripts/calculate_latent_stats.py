#!/usr/bin/env python
"""Calculate latent statistics for ImageRAE / VideoRAE across the nuPlan dataset.

- ImageRAE (DINOv3): latent [B, C, H, W]; stats [C, H, W]
- VideoRAE (V-JEPA 2.1): latent [B, C, grid_t, gh, gw]; stats [C, grid_t, gh, gw]

Usage:
    python scripts/calculate_latent_stats.py \
        --config configs/rae_vjepa21_train.yaml \
        --rae_ckpt /path/to/checkpoint.pt \
        --output /path/to/latent_stat.pt \
        --num_samples 5000 \
        --subsequence_length 4
"""

from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from utils.model_utils import instantiate_from_config
from data import build_dataloader
from data.collate_fn import collate_fn


def compute_latent_stats(
    rae: torch.nn.Module,
    dataloader,
    num_samples: int,
    device: torch.device,
    autocast_kwargs: dict,
    is_vjepa2: bool = False,
):
    """Compute per-channel, per-position mean and variance (Chan's parallel algorithm).

    ImageRAE:       encode returns [B, C, H, W];  stats are [C, H, W].
    VideoRAE:   encode returns [B, C, gt, gh, gw]; stats are [C, gt, gh, gw].
    """
    images_processed = 0
    total = 0.0
    mean = None
    M2 = None

    for batch in dataloader:
        images = batch["images"].to(device)
        if images.dim() == 5:
            B, S, C_img, H, W = images.shape
            if is_vjepa2:
                # V-JEPA 2.1: keep 5D, count per-clip not per-frame
                num_images = B
                images_for_encode = images
            else:
                images = images.view(B * S, C_img, H, W)
                num_images = B * S
                images_for_encode = images
        else:
            num_images = images.shape[0]
            images_for_encode = images

        if num_samples > 0 and images_processed + num_images > num_samples:
            needed = num_samples - images_processed
            if is_vjepa2:
                images_for_encode = images_for_encode[:needed]
            else:
                images_for_encode = images_for_encode[:needed]
            num_images = needed

        with torch.no_grad():
            with torch.autocast(**autocast_kwargs) if autocast_kwargs else nullcontext():
                z = rae.encode(images_for_encode)
        z = z.float()

        # z shape: [N, C, *spatial_dims]
        _, C = z.shape[:2]
        spatial_dims = z.shape[2:]
        if mean is None:
            mean = torch.zeros(C, *spatial_dims, device=device)
            M2 = torch.zeros(C, *spatial_dims, device=device)

        # Chan's parallel update, tracked per-position
        batch_mean = z.mean(dim=0)  # [C, *spatial_dims]
        diff = z - batch_mean.unsqueeze(0)
        batch_M2 = (diff * diff).sum(dim=0)

        delta = batch_mean - mean
        new_total = total + num_images
        mean = mean + delta * num_images / new_total
        M2 = M2 + batch_M2 + delta.pow(2) * total * num_images / new_total
        total = new_total
        images_processed += num_images

        if images_processed % 1000 == 0:
            print(f"  Processed {images_processed} clips/images ...")

        if num_samples > 0 and images_processed >= num_samples:
            break

    var = M2 / total
    return mean.cpu(), var.cpu()


def main():
    parser = argparse.ArgumentParser(description="Compute RAE latent statistics")
    parser.add_argument("--config", type=str, required=True, help="Hydra config YAML")
    parser.add_argument("--rae_ckpt", type=str, required=True, help="Path to RAE checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Output path for stats .pt")
    parser.add_argument("--num_samples", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--subsequence_length", type=int, default=None,
                        help="Override data subsequence_length (auto-detected from RAE)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    from hydra import compose, initialize_config_dir
    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    if Path(args.config).is_file():
        cfg = OmegaConf.load(args.config)
    else:
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name=config_name)

    # Build RAE
    rae_config = cfg.get("rae") or cfg.get("model", {}).get("rae")
    if rae_config is None:
        raise ValueError("Config must define 'rae' section.")
    rae_config = OmegaConf.to_container(rae_config, resolve=True)
    rae = instantiate_from_config(rae_config).to(device)

    # Detect V-JEPA 2.1 RAE
    is_vjepa2 = hasattr(rae, 'tubelet_size') and rae.tubelet_size > 1
    rae_name = "VideoRAE" if is_vjepa2 else "ImageRAE"
    num_frames = getattr(rae, 'num_frames', 1) if is_vjepa2 else 1
    grid_shape = f"{rae.grid_t}×{rae.grid_h}×{rae.grid_w}" if is_vjepa2 else f"{rae.grid_h}×{rae.grid_w}"
    print(f"Detected {rae_name}: num_frames={num_frames}, grid={grid_shape}")

    # Load checkpoint
    ckpt = torch.load(args.rae_ckpt, map_location="cpu")
    state_dict = ckpt.get("ema", ckpt.get("model", ckpt))
    missing, unexpected = rae.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing keys: {missing}")
    print(f"Loaded {rae_name} from {args.rae_ckpt}")

    rae.eval()
    for p in rae.parameters():
        p.requires_grad_(False)

    # Build dataloader
    dataset_dicts = cfg.get("data", {})
    dataset_dicts = OmegaConf.to_container(dataset_dicts, resolve=True)
    dataset_cfgs = []
    subseq_len = args.subsequence_length if args.subsequence_length is not None else num_frames
    for dataset_type, dataset_cfg in dataset_dicts.items():
        ds_cfg = dict(dataset_cfg)
        ds_cfg["subsequence_length"] = subseq_len
        ds_cfg["type"] = dataset_type
        dataset_cfgs.append(ds_cfg)

    dataloader = build_dataloader(
        dataset_cfgs=dataset_cfgs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=0,
        shuffle=True,
        collate_fn=collate_fn,
    )
    print(f"Dataset: {len(dataloader.dataset)} clips, {len(dataloader)} batches "
          f"(subsequence_length={subseq_len})")

    autocast_kwargs = {"device_type": "cuda", "dtype": torch.bfloat16} if device.type == "cuda" else {}

    print(f"Computing latent statistics (max {args.num_samples} clips)...")
    mean, var = compute_latent_stats(rae, dataloader, args.num_samples, device,
                                        autocast_kwargs, is_vjepa2=is_vjepa2)

    print(f"Mean: shape={list(mean.shape)}, range=[{mean.min().item():.4f}, {mean.max().item():.4f}]")
    print(f"Var:  shape={list(var.shape)}, range=[{var.min().item():.4f}, {var.max().item():.4f}]")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save({"mean": mean, "var": var}, args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
