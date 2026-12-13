"""
Stage-1 RAE v2 training: reconstruction + LPIPS + GAN losses.

Adapted from train_rae.py for the RAEv2 ImageRAE interface.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional, Tuple
import hydra
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torchvision import transforms
from torchvision.datasets import ImageFolder
from glob import glob
from torchvision.utils import make_grid
from omegaconf import OmegaConf, DictConfig
from disc import (
    DiffAug,
    LPIPS,
    build_discriminator,
    hinge_d_loss,
    vanilla_d_loss,
    vanilla_g_loss,
)

##### general utils
from utils.model_utils import instantiate_from_config
from utils.log_utils import green, red, yellow
from utils.train_utils import parse_configs, update_ema, get_autocast_scaler
from utils.optim_utils import build_optimizer, build_scheduler, get_muon_optimizer
from utils.resume_utils import find_resume_checkpoint, save_worktree, configure_experiment_dirs
from utils.dist_utils import setup_distributed, cleanup_distributed
from utils.io_utils import images_to_numpys, save_numpy_array_as_image, v_cat
import cv2
from data.collate_fn import collate_fn
from data import build_dataloader, build_datasets

from PIL import Image
import numpy as np


def prepare_dataloader(
    dataset_cfgs,
    batch_size,
    workers: int,
    seed: int = 0,
    shuffle: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    return build_dataloader(
        dataset_cfgs=dataset_cfgs,
        batch_size=batch_size,
        num_workers=workers,
        seed=seed,
        shuffle=shuffle,
        collate_fn=collate_fn,
        rank=rank,
        world_size=world_size,
    )


def calculate_adaptive_weight(
    recon_loss: torch.Tensor,
    gan_loss: torch.Tensor,
    layer: torch.nn.Parameter,
    max_d_weight: float = 1e4,
) -> torch.Tensor:
    recon_grads = torch.autograd.grad(recon_loss, layer, retain_graph=True)[0]
    gan_grads = torch.autograd.grad(gan_loss, layer, retain_graph=True)[0]
    d_weight = torch.norm(recon_grads) / (torch.norm(gan_grads) + 1e-6)
    d_weight = torch.clamp(d_weight, 0.0, max_d_weight)
    return d_weight.detach()


def compute_lpips_loss(
    lpips: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 0,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Compute the exact batch-mean LPIPS with optional memory-safe chunks."""
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError(
            f"LPIPS batch mismatch: inputs={inputs.shape[0]}, targets={targets.shape[0]}"
        )
    if inputs.shape[0] == 0:
        raise ValueError("LPIPS inputs must contain at least one image")
    if chunk_size < 0:
        raise ValueError(f"lpips_chunk_size must be non-negative, got {chunk_size}")
    if use_checkpoint and chunk_size == 0:
        raise ValueError("lpips_checkpoint requires a positive lpips_chunk_size")
    if chunk_size == 0:
        return lpips(inputs, targets)

    loss_sum = None
    for start in range(0, inputs.shape[0], chunk_size):
        input_chunk = inputs[start:start + chunk_size]
        target_chunk = targets[start:start + chunk_size]
        if use_checkpoint and torch.is_grad_enabled() and target_chunk.requires_grad:
            chunk_loss = activation_checkpoint(
                lambda x, y: lpips(x, y, reduction="sum"),
                input_chunk,
                target_chunk,
                use_reentrant=False,
            )
        else:
            chunk_loss = lpips(input_chunk, target_chunk, reduction="sum")
        loss_sum = chunk_loss if loss_sum is None else loss_sum + chunk_loss

    return loss_sum / inputs.shape[0]


def select_gan_losses(disc_kind: str, gen_kind: str):
    if disc_kind == "hinge":
        disc_loss_fn = hinge_d_loss
    elif disc_kind == "vanilla":
        disc_loss_fn = vanilla_d_loss
    else:
        raise ValueError(f"Unsupported discriminator loss '{disc_kind}'")

    if gen_kind == "vanilla":
        gen_loss_fn = vanilla_g_loss
    else:
        raise ValueError(f"Unsupported generator loss '{gen_kind}'")
    return disc_loss_fn, gen_loss_fn


def tensor_to_numpy(images: torch.Tensor) -> np.ndarray:
    """(N, C, H, W) in [0,1] -> (N, H, W, 3) uint8 RGB"""
    images = (images.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return images.transpose(0, 2, 3, 1)


def write_comparison_video(gt_frames: np.ndarray, pred_frames: np.ndarray,
                           output_path: str, fps: float):
    """Stack GT on top, prediction on bottom, write MP4 video."""
    S, H, W, C = gt_frames.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H * 2))
    for i in range(S):
        combined = np.concatenate([gt_frames[i], pred_frames[i]], axis=0)
        combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        out.write(combined_bgr)
    out.release()


def chunk_frames(images: torch.Tensor, num_frames: int) -> tuple[torch.Tensor, int]:
    """Split [1, S, C, H, W] into chunks of ``num_frames``.

    Pads the last chunk by repeating the final frame if S is not a multiple.
    """
    B, S, C, H, W = images.shape
    assert B == 1
    if S % num_frames == 0:
        return images.view(-1, num_frames, C, H, W), num_frames
    pad_len = num_frames - (S % num_frames)
    pad = images[:, -1:].repeat(1, pad_len, 1, 1, 1)
    padded = torch.cat([images, pad], dim=1)
    return padded.view(-1, num_frames, C, H, W), num_frames - pad_len


def save_checkpoint(
    path: str,
    step: int,
    epoch: int,
    model: DDP,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[LambdaLR],
    disc: torch.nn.Module,
    disc_optimizer: torch.optim.Optimizer,
    disc_scheduler: Optional[LambdaLR],
) -> None:
    state = {
        "step": step,
        "epoch": epoch,
        "model": model.module.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "disc": disc.state_dict(),
        "disc_optimizer": disc_optimizer.state_dict(),
        "disc_scheduler": disc_scheduler.state_dict() if disc_scheduler is not None else None,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: DDP,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[LambdaLR],
    disc: torch.nn.Module,
    disc_optimizer: torch.optim.Optimizer,
    disc_scheduler: Optional[LambdaLR],
) -> Tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu")
    model.module.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint["ema"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    disc.load_state_dict(checkpoint["disc"])
    disc_optimizer.load_state_dict(checkpoint["disc_optimizer"])
    if disc_scheduler is not None and checkpoint.get("disc_scheduler") is not None:
        disc_scheduler.load_state_dict(checkpoint["disc_scheduler"])
    return checkpoint.get("epoch", 0), checkpoint.get("step", 0)


@hydra.main(config_path="../configs", config_name="rae_dinov3_train", version_base=None)
def main(cfg: DictConfig):
    #### Dist Init
    rank, world_size, device = setup_distributed()

    #### Config init
    training_cfg = cfg.get("training", {})
    training_cfg = OmegaConf.to_container(training_cfg, resolve=True)
    ######## loss config
    loss_cfg = training_cfg.get("loss", {})
    perceptual_weight = float(loss_cfg.get("perceptual_weight", 0.0))
    disc_weight = float(loss_cfg.get("disc_weight", 0.0))
    gan_start_step = int(loss_cfg.get("disc_start", 0))
    disc_update_step = int(loss_cfg.get("disc_upd_start", gan_start_step))
    disc_updates = int(loss_cfg.get("disc_updates", 1))
    max_d_weight = float(loss_cfg.get("max_d_weight", 1e4))
    lpips_chunk_size = int(loss_cfg.get("lpips_chunk_size", 0))
    lpips_checkpoint = bool(loss_cfg.get("lpips_checkpoint", False))
    if lpips_chunk_size < 0:
        raise ValueError(
            f"training.loss.lpips_chunk_size must be non-negative, got {lpips_chunk_size}"
        )
    if lpips_checkpoint and lpips_chunk_size == 0:
        raise ValueError(
            "training.loss.lpips_checkpoint requires a positive lpips_chunk_size"
        )
    disc_loss_type = loss_cfg.get("disc_loss", "hinge")
    gen_loss_type = loss_cfg.get("gen_loss", "vanilla")
    ######## gan config
    gan_cfg = training_cfg.get("gan", {})
    if not gan_cfg:
        raise ValueError("Config must define a top-level 'gan' section for stage-1 training.")
    disc_cfg = gan_cfg.get("disc", {})
    if not disc_cfg:
        raise ValueError("gan.disc configuration is required for stage-1 training.")

    ######## other training config
    batch_size = int(training_cfg.get("batch_size", 16))
    num_workers = int(training_cfg.get("num_workers", 4))
    clip_grad_val = training_cfg.get("clip_grad", 1.0)
    clip_grad = float(clip_grad_val) if clip_grad_val is not None else None
    if clip_grad is not None and clip_grad <= 0:
        clip_grad = None
    log_every = int(training_cfg.get("log_every", 100))
    sample_every = int(training_cfg.get("sample_every", 1250))
    save_every = int(training_cfg.get("save_every", 8000))
    ema_decay = float(training_cfg.get("ema_decay", 0.9999))
    max_steps = int(training_cfg.get("max_steps", 160000))
    sample_subseq_len = int(training_cfg.get("sample_subsequence_length", 9))
    sample_fps = float(training_cfg.get("sample_fps", 10))
    sample_frame_stride = int(training_cfg.get("sample_frame_stride", 1))
    sample_num = int(training_cfg.get("sample_num", 1))

    global_seed = cfg.get("global_seed", 0)
    seed = global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    experiment_dir, checkpoint_dir, sample_dir, logger = configure_experiment_dirs(cfg, rank)
    ckpt_dir_is_external = cfg.get("checkpoint_dir", None) is not None

    ######## Model init
    model_config = cfg.get("model", {})
    rae_config = model_config.get("rae", None)
    rae_config = OmegaConf.to_container(rae_config, resolve=True)
    rae = instantiate_from_config(rae_config).to(device)
    if cfg.get("compile", False):
        rae.encode = torch.compile(rae.encode)
        rae.forward = torch.compile(rae.forward)
    # only train decoder
    if hasattr(rae, "encoder"):
        rae.encoder.eval()
    if hasattr(rae, "decoder_img") and rae.decoder_img is not None:
        rae.decoder_img.train()
    if hasattr(rae, 'aux_encoder') and rae.aux_encoder is not None:
        rae.aux_encoder.train()
    ema_model = deepcopy(rae).to(device).eval()
    ema_model.requires_grad_(False)
    if hasattr(rae, "encoder"):
        rae.encoder.requires_grad_(False)
    if hasattr(rae, "decoder_img") and rae.decoder_img is not None:
        rae.decoder_img.requires_grad_(True)
    if hasattr(rae, 'aux_encoder') and rae.aux_encoder is not None:
        rae.aux_encoder.requires_grad_(True)
    ddp_model = DDP(rae, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=True)
    rae = ddp_model.module
    if hasattr(rae, "decoder_img") and rae.decoder_img is not None:
        decoder_img = ddp_model.module.decoder_img
    else:
        decoder_img = None
    discriminator, disc_aug = build_discriminator(disc_cfg, device)
    ddp_disc = DDP(discriminator, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=False)
    discriminator = ddp_disc.module
    disc_scheduler: LambdaLR | None = None
    disc_sched_msg: Optional[str] = None

    discriminator.train()
    disc_loss_fn, gen_loss_fn = select_gan_losses(disc_loss_type, gen_loss_type)

    lpips = LPIPS().to(device)
    lpips.eval()

    #### Opt, Schedl init
    optim_params = []
    if decoder_img is not None:
        optim_params += [p for p in decoder_img.parameters() if p.requires_grad]
    if hasattr(rae, 'aux_encoder') and rae.aux_encoder is not None:
        optim_params += [p for p in rae.aux_encoder.parameters() if p.requires_grad]

    opt_cfg = dict(training_cfg.get("optimizer", {}))
    opt_type = opt_cfg.get("type", "adamw").lower()
    if opt_type == "adamw":
        optimizer, optim_msg = build_optimizer(optim_params, training_cfg)
        disc_params = [p for p in discriminator.parameters() if p.requires_grad]
        disc_optimizer, disc_optim_msg = build_optimizer(disc_params, disc_cfg)
    elif opt_type == "muon":
        optimizer, optim_msg = get_muon_optimizer(rae, training_cfg)
        disc_optimizer, disc_optim_msg = get_muon_optimizer(discriminator, disc_cfg)

    #### AMP init
    scaler, autocast_kwargs = get_autocast_scaler(cfg.get("precision", "bf16"))

    #### Data init
    dataset_dicts = cfg.get("data", {})
    dataset_dicts = OmegaConf.to_container(dataset_dicts, resolve=True)
    dataset_cfgs = []
    for dataset_type, dataset_cfg in dataset_dicts.items():
        dataset_cfg["type"] = dataset_type
        dataset_cfgs.append(dataset_cfg)

    train_dataloader = prepare_dataloader(
        dataset_cfgs,
        batch_size,
        num_workers,
        seed=seed,
        shuffle=True,
        rank=rank,
        world_size=world_size,
    )

    # Sample dataloader for multi-frame video visualization
    _sample_cfgs = []
    for _ds_type, _ds_cfg in dataset_dicts.items():
        _cfg = dict(_ds_cfg)
        _cfg["type"] = _ds_type
        _cfg["subsequence_length"] = sample_subseq_len
        _cfg["frame_stride"] = sample_frame_stride
        _sample_cfgs.append(_cfg)
    _sample_ds = build_datasets(_sample_cfgs)[0]
    sample_dataloader = DataLoader(
        _sample_ds, batch_size=1, shuffle=True,
        num_workers=0, collate_fn=collate_fn,
    )

    # Schedl init after knowing dataset length
    scheduler: LambdaLR | None = None
    sched_msg: Optional[str] = None
    if training_cfg.get("scheduler"):
        scheduler, sched_msg = build_scheduler(optimizer, 0, training_cfg)
    if disc_cfg.get("scheduler"):
        disc_scheduler, disc_sched_msg = build_scheduler(disc_optimizer, 0, disc_cfg)

    ### Resuming and checkpointing
    global_step = 0
    epoch = 0
    # Prefer external checkpoint dir, fall back to experiment dir
    resume_dir = checkpoint_dir if ckpt_dir_is_external else experiment_dir
    maybe_resume_ckpt_path = find_resume_checkpoint(resume_dir)
    if maybe_resume_ckpt_path is None and ckpt_dir_is_external:
        maybe_resume_ckpt_path = find_resume_checkpoint(experiment_dir)
    if maybe_resume_ckpt_path is not None:
        logger.info(green(f"Experiment resume checkpoint found at {maybe_resume_ckpt_path}, automatically resuming..."))
        ckpt_path = Path(maybe_resume_ckpt_path)
        if ckpt_path.is_file():
            epoch, global_step = load_checkpoint(
                ckpt_path,
                ddp_model,
                ema_model,
                optimizer,
                scheduler,
                discriminator,
                disc_optimizer,
                disc_scheduler,
            )
            logger.info(green(f"[Rank {rank}] Resumed from {ckpt_path} (epoch={epoch}, step={global_step})."))
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    else:
        if rank == 0:
            save_worktree(experiment_dir, cfg)
            logger.info(green(f"Saved training worktree and config to {experiment_dir}."))

    ### Logging experiment details
    if rank == 0:
        num_params = sum(p.numel() for p in ddp_model.parameters() if p.requires_grad)
        logger.info(green(f"RAEv2 trainable parameters: {num_params/1e6:.2f}M"))
        logger.info(f"Discriminator architecture:\n{discriminator}")
        num_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
        logger.info(f"Discriminator trainable parameters: {num_params/1e6:.2f}M")
        logger.info(f"Using {disc_loss_type} discriminator loss and {gen_loss_type} generator loss.")
        logger.info(f"Perceptual (LPIPS) weight: {perceptual_weight:.6f}, GAN weight: {disc_weight:.6f}")
        if lpips_chunk_size > 0:
            logger.info(
                f"LPIPS chunking: chunk_size={lpips_chunk_size}, "
                f"activation_checkpoint={lpips_checkpoint}"
            )
        logger.info(green(f"GAN training starts at step {gan_start_step}, discriminator updates start at step {disc_update_step}."))
        if clip_grad is not None:
            logger.info(f"Clipping gradients to max norm {clip_grad}.")
        if optimizer is not None:
            logger.info(optim_msg)
        if scheduler is not None and sched_msg is not None:
            logger.info(sched_msg)
        logger.info(disc_optim_msg)
        if disc_scheduler is not None and disc_sched_msg is not None:
            logger.info(disc_sched_msg)
        logger.info(green(f"Training for {max_steps} steps with mini batch size = {batch_size}, total batch size = {batch_size * world_size}."))
        logger.info(green(f"Dataset contains {len(train_dataloader.dataset)} samples, {len(train_dataloader)} steps per epoch."))

    if decoder_img is not None:
        last_layer = decoder_img.decoder_pred.weight
    dist.barrier()
    ddp_model.train()
    train_iter = iter(train_dataloader)
    while True:
        if global_step > max_steps:
            logger.info(green(f"Reached max steps: {max_steps}. Ending training."))
            break
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch += 1
            if hasattr(train_dataloader, "set_epoch"):
                train_dataloader.set_epoch(epoch)
            train_iter = iter(train_dataloader)
            batch = next(train_iter)
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        # model forward
        is_accumulating = (
            global_step + 1
        ) % training_cfg.get("gradient_accumulation_steps", 1) != 0
        use_gan = global_step >= gan_start_step and disc_weight > 0.0
        train_disc = global_step >= disc_update_step and disc_weight > 0.0
        use_lpips = perceptual_weight > 0.0

        B, S, _, H, W = batch["images"].shape
        optimizer.zero_grad(set_to_none=True)
        discriminator.eval()

        images = batch["images"].view(B * S, 3, H, W)
        real_normed = images * 2.0 - 1.0
        with autocast(**autocast_kwargs):
            recon = ddp_model(batch["images"])
            if recon.dim() == 5:
                recon = recon.permute(0, 2, 1, 3, 4).reshape(-1, recon.shape[1], *recon.shape[3:])
            recon_normed = recon * 2.0 - 1.0
            rec_loss = (recon - images).abs().mean()
            if use_lpips:
                # RAEv2 outputs different resolution, resize to match for LPIPS
                if recon.shape[-2:] != images.shape[-2:]:
                    recon_normed_resized = F.interpolate(
                        recon_normed, size=images.shape[-2:],
                        mode='bilinear', align_corners=False,
                    )
                    real_resized = F.interpolate(
                        real_normed, size=images.shape[-2:],
                        mode='bilinear', align_corners=False,
                    )
                    lpips_loss = compute_lpips_loss(
                        lpips,
                        real_resized,
                        recon_normed_resized,
                        chunk_size=lpips_chunk_size,
                        use_checkpoint=lpips_checkpoint,
                    )
                else:
                    lpips_loss = compute_lpips_loss(
                        lpips,
                        real_normed,
                        recon_normed,
                        chunk_size=lpips_chunk_size,
                        use_checkpoint=lpips_checkpoint,
                    )
            else:
                lpips_loss = rec_loss.new_zeros(())
            recon_total = rec_loss + perceptual_weight * lpips_loss
            if use_gan:
                # resize recon to match data resolution for discriminator if needed
                fake_for_disc = recon_normed
                if recon_normed.shape[-2:] != real_normed.shape[-2:]:
                    fake_for_disc = F.interpolate(
                        recon_normed, size=real_normed.shape[-2:],
                        mode='bilinear', align_corners=False,
                    )
                fake_aug = disc_aug.aug(fake_for_disc)
                logits_fake, _ = ddp_disc(fake_aug, None)
                gan_loss = gen_loss_fn(logits_fake)
            else:
                gan_loss = torch.zeros_like(recon_total)
        if use_gan:
            adaptive_weight = calculate_adaptive_weight(
                recon_total, gan_loss, last_layer, max_d_weight
            )
            total_loss = recon_total + disc_weight * adaptive_weight * gan_loss
        else:
            adaptive_weight = torch.zeros_like(recon_total)
            total_loss = recon_total
        total_loss.float()
        if scaler:
            scaler.scale(total_loss).backward()
            if clip_grad is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), clip_grad)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        update_ema(ema_model, ddp_model.module, ema_decay)

        disc_metrics: Dict[str, torch.Tensor] = {}
        if train_disc:
            ddp_model.eval()
            ddp_disc.train()
            for _ in range(disc_updates):
                disc_optimizer.zero_grad(set_to_none=True)
                with autocast(**autocast_kwargs):
                    with torch.no_grad():
                        recon_disc = ddp_model(batch["images"])
                        if recon_disc.dim() == 5:
                            recon_disc = recon_disc.permute(0, 2, 1, 3, 4).reshape(-1, recon_disc.shape[1], *recon_disc.shape[3:])
                        recon_disc_normed = recon_disc * 2.0 - 1.0
                    fake_detached = recon_disc_normed.clamp(-1.0, 1.0)
                    fake_detached = torch.round((fake_detached + 1.0) * 127.5) / 127.5 - 1.0
                    # resize to match real if needed
                    if fake_detached.shape[-2:] != real_normed.shape[-2:]:
                        fake_detached = F.interpolate(
                            fake_detached, size=real_normed.shape[-2:],
                            mode='bilinear', align_corners=False,
                        )
                    fake_input = disc_aug.aug(fake_detached)
                    real_input = disc_aug.aug(real_normed)
                    logits_fake, logits_real = discriminator(fake_input, real_input)
                    d_loss = disc_loss_fn(logits_real, logits_fake)
                    accuracy = (logits_real > logits_fake).float().mean()
                d_loss.float()
                if scaler:
                    scaler.scale(d_loss).backward()
                    scaler.step(disc_optimizer)
                    scaler.update()
                else:
                    d_loss.backward()
                    disc_optimizer.step()
                disc_metrics = {
                    "disc_loss": d_loss.detach(),
                    "logits_real": logits_real.detach().mean(),
                    "logits_fake": logits_fake.detach().mean(),
                    "disc_accuracy": accuracy.detach(),
                }
                if disc_scheduler is not None:
                    disc_scheduler.step()
            ddp_disc.eval()
            ddp_model.train()

        if log_every > 0 and global_step % log_every == 0 and rank == 0:
            stats = {
                "loss/total": total_loss.detach().item(),
                "loss/recon": rec_loss.detach().item(),
                "loss/lpips": lpips_loss.detach().item(),
                "loss/gan": gan_loss.detach().item(),
                "lr/generator": optimizer.param_groups[0]["lr"],
            }
            if disc_metrics:
                stats.update(
                    {
                        "loss/disc": disc_metrics["disc_loss"].item(),
                        "disc/logits_real": disc_metrics["logits_real"].item(),
                        "disc/logits_fake": disc_metrics["logits_fake"].item(),
                        "lr/discriminator": disc_optimizer.param_groups[0]["lr"],
                        "disc/accuracy": disc_metrics["disc_accuracy"].item(),
                        "disc/weight": adaptive_weight.item(),
                    }
                )
            logger.info(
                yellow(
                    f"[Step {global_step} / {max_steps}] "
                    + ", ".join(f"{k}: {v:.4f}" for k, v in stats.items())
                )
            )
        if sample_every > 0 and global_step % sample_every == 0:
            logger.info(green("Generating EMA samples..."))
            sample_path = Path(sample_dir) / f"step_{global_step}"
            sample_path.mkdir(parents=True, exist_ok=True)

            _sample_iter = iter(sample_dataloader)
            for batch_idx in range(sample_num):
                try:
                    _sample_batch = next(_sample_iter)
                except StopIteration:
                    _sample_iter = iter(sample_dataloader)
                    _sample_batch = next(_sample_iter)

                sample_images = _sample_batch["images"].to(device)
                sample_name = _sample_batch.get("sequence_name", [f"sample_{batch_idx}"])[0]
                B_, S_, _, H_, W_ = sample_images.shape

                with torch.no_grad():
                    is_video_rae = hasattr(ema_model, 'tubelet_size') and ema_model.tubelet_size > 1

                    if is_video_rae:
                        num_frames = ema_model.num_frames
                        chunks, valid_last = chunk_frames(sample_images, num_frames)
                        all_pred = []
                        for ci in range(chunks.shape[0]):
                            clip = chunks[ci:ci+1]
                            recon = ema_model(clip)
                            pred = recon[0].permute(1, 0, 2, 3).cpu()
                            all_pred.append(pred)
                        all_pred = torch.cat(all_pred, dim=0)
                        if valid_last < num_frames:
                            all_pred = all_pred[:-(num_frames - valid_last)]
                    else:
                        recon = ema_model(sample_images)
                        if recon.dim() == 5 and recon.shape[1] == 3:
                            recon = recon.permute(0, 2, 1, 3, 4).reshape(-1, *recon.shape[2:])
                        all_pred = recon.cpu()

                    # Resize pred to match original resolution
                    if all_pred.shape[-2:] != (H_, W_):
                        all_pred = F.interpolate(
                            all_pred, size=(H_, W_),
                            mode='bicubic', align_corners=False,
                        )

                    gt = sample_images[0].cpu()
                    if gt.shape[-2:] != all_pred.shape[-2:]:
                        gt = F.interpolate(
                            gt, size=all_pred.shape[-2:],
                            mode='bicubic', align_corners=False,
                        )

                    gt_np = tensor_to_numpy(gt)
                    pred_np = tensor_to_numpy(all_pred)
                    video_path = sample_path / f"{rank}_{batch_idx}_{sample_name}.mp4"
                    write_comparison_video(gt_np, pred_np, str(video_path), fps=sample_fps)

            logger.info(green(f"Generating EMA samples done ({sample_num} videos)."))
        if save_every > 0 and global_step % save_every == 0 and rank == 0 and global_step > 0:
            logger.info(f"Saving checkpoint at step {global_step}...")
            ckpt_path = f"{checkpoint_dir}/iter-{global_step:08d}.pt"
            save_checkpoint(
                ckpt_path,
                global_step,
                epoch,
                ddp_model,
                ema_model,
                optimizer,
                scheduler,
                discriminator,
                disc_optimizer,
                disc_scheduler,
            )
        global_step += 1

    dist.barrier()
    logger.info("Done!")
    cleanup_distributed()


if __name__ == "__main__":
    main()
