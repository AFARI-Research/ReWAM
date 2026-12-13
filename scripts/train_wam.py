"""WAM training: video + action flow matching with MoT mixed attention.

Based on train_i2v_v2.py, extended with:
- Independent video/action timestep sampling
- Action flow matching loss
- Weight initialization from video DDT for action expert
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.utils import make_grid
from torchvision.io import write_video
from omegaconf import OmegaConf, DictConfig

from utils.model_utils import instantiate_from_config
from utils.log_utils import green, red, yellow
from utils.train_utils import update_ema, get_autocast_scaler
from utils.optim_utils import build_optimizer, build_scheduler, get_muon_optimizer
from utils.hybrid_muon import build_hybrid_muon_optimizer
from utils.resume_utils import find_resume_checkpoint, save_worktree, configure_experiment_dirs
from utils.dist_utils import setup_distributed, cleanup_distributed
from utils.io_utils import images_to_numpys, save_numpy_array_as_image, v_cat
from data.collate_fn import collate_fn
from data import build_dataloader
from models.wam.sampling import FlowMatcher
from models.wam.mot import MoTDDT
from models.wam.wam import WAM, resolve_prediction_types
from models.wam.wam_joint import WAMJoint


# ---------------------------------------------------------------------------
# Trajectory visualization
HUMAN_COLOR = "#59a14f"   # green
AGENT_COLOR = "#DE7061"   # red


def _cumsum_traj_with_yaw(actions: torch.Tensor, action_mode: str = "offset") -> torch.Tensor:
    """Convert actions to cumulative trajectory in last-hist-frame coords.

    offset mode:     per-step (dx,dy,dyaw) → cumsum with heading rotation
    trajectory mode: actions ARE trajectory (x, y) in last-hist-frame coords
    """
    if action_mode == "trajectory":
        return actions[..., :2]
    dx, dy, dyaw = actions[..., 0], actions[..., 1], actions[..., 2]
    headings = torch.cumsum(dyaw, dim=-1)
    prev_h = torch.cat([torch.zeros_like(headings[..., :1]), headings[..., :-1]], dim=-1)
    cos_h, sin_h = torch.cos(prev_h), torch.sin(prev_h)
    dx_w = dx * cos_h - dy * sin_h
    dy_w = dx * sin_h + dy * cos_h
    return torch.stack([dx_w, dy_w], dim=-1).cumsum(dim=-2)


HUMAN_COLOR = "#59a14f"   # green
AGENT_COLOR = "#DE7061"   # red
HIST_COLOR = "#4E79A7"    # blue

CMD_LABELS = ["Left", "Forward", "Right", "Unknown"]


def plot_trajectory_bev(gt_actions, pred_actions, hist_actions=None,
                        driving_command=None, action_mode: str = "offset") -> "np.ndarray":
    """Plot full trajectory on a BEV-style matplotlib figure.

    Origin is the last historical frame's ego position (current ego).

    Args:
        hist_actions: [S_hist, 3] historical raw actions (optional).
        gt_actions: [S_pred, 3] future GT raw actions.
        pred_actions: [S_pred, 3] future predicted raw actions.
        driving_command: optional [4] one-hot tensor.
        action_mode: "offset" or "trajectory".

    Returns:
        RGB image as (H, W, 3) uint8 numpy array.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    origin_xy = np.array([0.0, 0.0])

    if action_mode == "trajectory":
        # Actions are in last-hist-frame (ego) coords.
        # Convert to frame-0 coords so hist[0] lands at origin.
        if hist_actions is not None:
            ref = hist_actions[0]
            x_r, y_r, h_r = float(ref[0]), float(ref[1]), float(ref[2])
            cos_h, sin_h = np.cos(h_r), np.sin(h_r)
            def _to_frame0(a):
                x_i, y_i = a[:, 0], a[:, 1]
                dx = cos_h * (x_i - x_r) + sin_h * (y_i - y_r)
                dy = -sin_h * (x_i - x_r) + cos_h * (y_i - y_r)
                return np.stack([dx, dy], axis=-1)
            hist_traj = _to_frame0(hist_actions[:, :2].cpu().numpy())
            start_xy = hist_traj[-1]
            gt_traj = _to_frame0(gt_actions[:, :2].cpu().numpy())
            pred_traj = _to_frame0(pred_actions[:, :2].cpu().numpy())
        else:
            hist_traj = None
            start_xy = np.array([0.0, 0.0])
            gt_traj = gt_actions[:, :2].cpu().numpy()
            pred_traj = pred_actions[:, :2].cpu().numpy()
    else:
        # Offset mode: cumsum + rotate to frame-0 coords
        if hist_actions is not None:
            hist_traj = _cumsum_traj_with_yaw(hist_actions).cpu().numpy()
            hist_heading = float(hist_actions[:, 2].sum().item())
            start_xy = hist_traj[-1]
            cos_h, sin_h = np.cos(hist_heading), np.sin(hist_heading)
            R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        else:
            hist_traj = None
            start_xy = np.array([0.0, 0.0])
            R = np.eye(2)

        gt_traj = _cumsum_traj_with_yaw(gt_actions).cpu().numpy()
        pred_traj = _cumsum_traj_with_yaw(pred_actions).cpu().numpy()
        gt_traj = (gt_traj @ R.T) + start_xy
        pred_traj = (pred_traj @ R.T) + start_xy

    # Compute margin from all trajectory points
    all_pts = [origin_xy[None], start_xy[None], gt_traj[:, :2]]
    if hist_traj is not None:
        all_pts.insert(1, hist_traj[:, :2])
    all_pts = np.concatenate(all_pts, axis=0)
    max_range = max(np.abs(all_pts).max(), 1.0)
    margin = max_range * 1.3 + 1.0

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.invert_xaxis()
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_xlabel("y (left +)")
    ax.set_ylabel("x (forward +)")

    # History (blue)
    if hist_traj is not None:
        hist_pts = np.concatenate([origin_xy[None], hist_traj[:, :2]], axis=0)
        ax.plot(hist_pts[:, 1], hist_pts[:, 0], color=HIST_COLOR, linewidth=2,
                marker="o", markersize=4, markeredgecolor="black", label="History")

    # Future GT (green)
    gt_pts = np.concatenate([start_xy[None], gt_traj[:, :2]], axis=0)
    ax.plot(gt_pts[:, 1], gt_pts[:, 0], color=HUMAN_COLOR, linewidth=2,
            marker="o", markersize=4, markeredgecolor="black", label="GT")

    # Future Pred (red)
    pred_pts = np.concatenate([start_xy[None], pred_traj[:, :2]], axis=0)
    ax.plot(pred_pts[:, 1], pred_pts[:, 0], color=AGENT_COLOR, linewidth=2,
            marker="o", markersize=4, markeredgecolor="black", label="Pred")

    # Driving command label
    if driving_command is not None:
        cmd_idx = int(driving_command.argmax().item()) if driving_command.ndim > 0 else int(driving_command.item())
        cmd_text = CMD_LABELS[cmd_idx] if cmd_idx < len(CMD_LABELS) else str(cmd_idx)
        title = f"Trajectory (BEV)  |  Command: {cmd_text}"
    else:
        title = "Trajectory (BEV)"

    ax.legend(loc="upper right")
    ax.set_title(title)

    fig.canvas.draw()
    if hasattr(fig.canvas, "tostring_rgb"):
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    else:
        img = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3]
    plt.close(fig)
    return img


# ---------------------------------------------------------------------------
# Sample helpers
# ---------------------------------------------------------------------------


def prepare_dataloader(dataset_cfgs, batch_size, workers, seed=0, shuffle=True,
                       rank=0, world_size=1):
    return build_dataloader(
        dataset_cfgs=dataset_cfgs, batch_size=batch_size, num_workers=workers,
        seed=seed, shuffle=shuffle, collate_fn=collate_fn, rank=rank, world_size=world_size,
    )


def save_checkpoint(path, step, epoch, model, ema_model, optimizer, scheduler):
    state = {
        "step": step, "epoch": epoch,
        "model": model.module.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, ema_model, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu")
    model.module.load_state_dict(ckpt["model"])
    ema_model.load_state_dict(ckpt["ema"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("epoch", 0), ckpt.get("step", 0)


def load_weights_only(path, model, ema_model, logger, rank=0, source="separate"):
    """Load model+EMA weights without touching optimizer/scheduler/step."""
    ckpt = torch.load(path, map_location="cpu")
    source = str(source).lower()
    if source in ("ema", "model"):
        state_dict = ckpt.get(source, ckpt)
        model.module.load_state_dict(state_dict)
        ema_model.load_state_dict(state_dict)
        if rank == 0:
            logger.info(green(
                f"Loaded WAM model and EMA from checkpoint '{source}' weights: {path}"
            ))
        return
    if source != "separate":
        raise ValueError(
            f"Unknown load_from_source '{source}', expected separate, model, or ema"
        )
    if "ema" in ckpt:
        ema_model.load_state_dict(ckpt["ema"])
        if rank == 0:
            logger.info(green(f"Loaded EMA weights from {path}"))
    if "model" in ckpt:
        model.module.load_state_dict(ckpt["model"], strict=False)
        if rank == 0:
            logger.info(green(f"Loaded model weights from {path}"))
    elif "state_dict" in ckpt:
        model.module.load_state_dict(ckpt["state_dict"], strict=False)
        if rank == 0:
            logger.info(green(f"Loaded state_dict from {path}"))


def build_wam(cfg, device, logger, rank=0, video_tubelet_size=1):
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)
    mot_type = model_cfg.get("mot_type", "ddt")
    wam_type = model_cfg.get("wam_type", "wam")
    num_hist = int(model_cfg.get("num_hist_frames", 4))
    video_cfg = model_cfg["video_expert"]
    action_cfg = model_cfg["action_expert"]
    encoder_cfg = model_cfg["action_encoder"]

    video_expert = instantiate_from_config(video_cfg).to(device)
    action_expert = instantiate_from_config(action_cfg).to(device)
    act_enc = instantiate_from_config(encoder_cfg).to(device)

    input_size = video_cfg["params"].get("encoder_input_size", (272, 480))
    patch_size = video_cfg["params"].get("patch_size", 16)
    video_tokens_per_frame = (input_size[0] // patch_size) * (input_size[1] // patch_size)

    if mot_type != "ddt":
        raise ValueError("This release requires DDT experts for WAM")
    if wam_type == "wam_joint":
        mot_cls, expected_mask = MoTDDT, "wam_joint"
    elif wam_type == "wam_eti_cache":
        from models.wam.mot_action_first import ACTION_FIRST_MASK_TYPE, MoTDDTActionFirst

        mot_cls, expected_mask = MoTDDTActionFirst, ACTION_FIRST_MASK_TYPE
    else:
        raise ValueError(f"Unknown WAM type: {wam_type}")
    if model_cfg.get("mask_type") != expected_mask:
        raise ValueError(f"{wam_type} requires mask_type={expected_mask}")
    action_expert.init_from_video_ddt(video_expert)
    if rank == 0:
        logger.info(green("Action expert initialized from video expert weights"))

    mot_kwargs = {
        "checkpoint_block_indices": model_cfg.get("checkpoint_block_indices")
    }
    mot = mot_cls(video_expert, action_expert, num_hist_frames=num_hist,
                  video_tokens_per_frame=video_tokens_per_frame,
                  video_tubelet_size=video_tubelet_size, **mot_kwargs)
    if rank == 0:
        checkpoint_indices = mot.checkpoint_block_indices
        checkpoint_indices = (
            list(range(mot.num_blocks))
            if checkpoint_indices is None
            else sorted(checkpoint_indices)
        )
        if not (
            video_expert.gradient_checkpointing
            and action_expert.gradient_checkpointing
        ):
            checkpoint_indices = []
        logger.info(
            green(f"{mot_type.upper()} MoT checkpoint blocks: {checkpoint_indices}")
        )
    return mot, act_enc, video_tokens_per_frame


def instantiate_wam(wam_type: str, training_cfg: dict, **kwargs) -> WAM:
    if wam_type == "wam_joint":
        return WAMJoint(**kwargs)
    if wam_type == "wam_eti_cache":
        from models.wam.wam_eti_cache import WAMETICache

        return WAMETICache(action_sampling_steps=training_cfg["action_sampling_steps"], **kwargs)
    raise ValueError(f"Unknown WAM type: {wam_type}")


@hydra.main(config_path="../configs", config_name="wam_dinov3_train", version_base=None)
def main(cfg: DictConfig):
    rank, world_size, device = setup_distributed()

    training_cfg = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)
    data_cfg = OmegaConf.to_container(cfg.get("data", {}), resolve=True)
    batch_size = int(training_cfg.get("batch_size", 4))
    num_workers = int(training_cfg.get("num_workers", 8))
    clip_grad = training_cfg.get("clip_grad")
    clip_grad = float(clip_grad) if clip_grad is not None else None
    log_every = int(training_cfg.get("log_every", 100))
    sample_every = int(training_cfg.get("sample_every", 2000))
    save_every = int(training_cfg.get("save_every", 5000))
    ema_decay = float(training_cfg.get("ema_decay", 0.9999))
    max_steps = int(training_cfg.get("max_steps", 300000))
    num_hist_frames = int(training_cfg.get("num_hist_frames", 4))
    action_loss_weight = float(training_cfg.get("action_loss_weight", 1.0))
    timestep_sampling = str(training_cfg.get("timestep_sampling", "independent"))

    fm_v_cfg = training_cfg.get("flow_matching_video", {})
    fm_a_cfg = training_cfg.get("flow_matching_action", {})
    prediction, video_prediction, action_prediction = resolve_prediction_types(
        model_cfg, fm_v_cfg, fm_a_cfg
    )

    global_seed = cfg.get("global_seed", 0)
    seed = global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)

    experiment_dir, checkpoint_dir, sample_dir, logger = configure_experiment_dirs(cfg, rank)
    ckpt_dir_is_external = cfg.get("checkpoint_dir", None) is not None

    # ---- Build frozen representation codec ----
    codec_config = cfg.get("codec", None)
    using_legacy_rae_config = codec_config is None
    if using_legacy_rae_config:
        codec_config = cfg.get("rae", None)
    if codec_config is None:
        raise ValueError("Config must define codec or legacy rae")
    codec_config = OmegaConf.to_container(codec_config, resolve=True)
    rae = instantiate_from_config(codec_config).to(device)
    codec_ckpt = (
        cfg.get("rae_ckpt", None)
        if using_legacy_rae_config
        else cfg.get("codec_ckpt", None)
    )
    if codec_ckpt is not None:
        ckpt = torch.load(codec_ckpt, map_location="cpu")
        sd = ckpt.get("ema", ckpt.get("model", ckpt))
        model_sd = rae.state_dict()
        sd = dict(sd)
        skipped_pos_embeds = []
        for key, value in list(sd.items()):
            target = model_sd.get(key)
            if (
                key.endswith("decoder_pos_embed")
                and target is not None
                and value.shape != target.shape
            ):
                skipped_pos_embeds.append(
                    f"{key}: checkpoint={tuple(value.shape)}, model={tuple(target.shape)}"
                )
                del sd[key]
        rae.load_state_dict(sd, strict=False)
        if rank == 0:
            if skipped_pos_embeds:
                logger.info(yellow(
                    "Skipped resolution-dependent codec position embedding(s): "
                    + "; ".join(skipped_pos_embeds)
                ))
            logger.info(green(f"Loaded representation codec from {codec_ckpt}"))
    rae.eval()
    for p in rae.parameters():
        p.requires_grad_(False)

    # Detect V-JEPA 2.1 tubelet size from RAE properties
    video_tubelet_size = int(getattr(rae, 'tubelet_size', 1))

    # ---- Build WAM ----
    mot, act_enc, _ = build_wam(cfg, device, logger, rank, video_tubelet_size=video_tubelet_size)
    fm_video = FlowMatcher(
        latent_dim=int(fm_v_cfg.get("latent_dim", 1024)),
        reference_dim=int(fm_v_cfg.get("reference_dim", 4096)),
        per_frame=bool(fm_v_cfg.get("per_frame", True)),
        time_dist_type=str(fm_v_cfg.get("time_dist_type", "logit-normal")),
        time_dist_mu=float(fm_v_cfg.get("time_dist_mu", 0.0)),
        time_dist_sigma=float(fm_v_cfg.get("time_dist_sigma", 1.0)),
        sample_steps=int(fm_v_cfg.get("sample_steps", 50)),
        sampling_method=str(fm_v_cfg.get("sampling_method", "euler")),
        use_time_shift=bool(fm_v_cfg.get("use_time_shift", True)),
        time_shift=(
            float(fm_v_cfg["time_shift"])
            if fm_v_cfg.get("time_shift") is not None else None
        ),
    )
    fm_action = FlowMatcher(
        latent_dim=int(fm_a_cfg.get("latent_dim", 3)),
        reference_dim=int(fm_a_cfg.get("reference_dim", 9)),
        per_frame=bool(fm_a_cfg.get("per_frame", True)),
        time_dist_type=str(fm_a_cfg.get("time_dist_type", "uniform")),
        sample_steps=int(fm_a_cfg.get("sample_steps", 10)),
        sampling_method=str(fm_a_cfg.get("sampling_method", "euler")),
        use_time_shift=bool(fm_a_cfg.get("use_time_shift", True)),
        time_shift=(
            float(fm_a_cfg["time_shift"])
            if fm_a_cfg.get("time_shift") is not None else None
        ),
    )

    wam_type = model_cfg.get("wam_type", "wam")
    mask_type = model_cfg.get("mask_type", "wam")
    action_mode = model_cfg.get("action_mode", "offset")
    use_driving_command = bool(model_cfg.get("use_driving_command", True))
    use_ego_status = bool(model_cfg.get("use_ego_status", True))
    base_model_coeff = float(model_cfg.get("base_model_coeff", 0.0))
    ig_scale = float(training_cfg.get("guidance", {}).get("ig_scale", 1.0))
    ig_t_min = float(training_cfg.get("guidance", {}).get("ig_t_min", 0.0))
    ig_t_max = float(training_cfg.get("guidance", {}).get("ig_t_max", 1.0))

    wam_kwargs = dict(
        mot=mot, action_encoder=act_enc, rae=rae,
        fm_video=fm_video, fm_action=fm_action,
        num_hist_frames=num_hist_frames,
        prediction=prediction,
        video_prediction=video_prediction,
        action_prediction=action_prediction,
        action_loss_weight=action_loss_weight,
        timestep_sampling=timestep_sampling,
        base_model_coeff=base_model_coeff,
        mask_type=mask_type,
        action_mode=action_mode,
        video_tubelet_size=video_tubelet_size,
        video_latent_patch_size=int(model_cfg.get("video_latent_patch_size", 1)),
        use_driving_command=use_driving_command,
        use_ego_status=use_ego_status,
        ig_scale=ig_scale, ig_t_min=ig_t_min, ig_t_max=ig_t_max,
    )
    for key in ("normalize_ego_status", "ego_status_mean", "ego_status_std", "ego_status_clip"):
        if key in model_cfg:
            value = model_cfg[key]
            if key in ("ego_status_mean", "ego_status_std"):
                value = tuple(value)
            wam_kwargs[key] = value
    wam = instantiate_wam(wam_type, training_cfg, **wam_kwargs).to(device)

    ema_model = deepcopy(wam).to(device).eval()
    ema_model.requires_grad_(False)
    feature_only_representation = bool(getattr(ema_model, "feature_only", False))
    ddp_model = DDP(wam, device_ids=[device.index], broadcast_buffers=False,
                    find_unused_parameters=True)

    # ---- Optimizer ----
    opt_cfg = dict(training_cfg.get("optimizer", {}))
    opt_type = opt_cfg.get("type", "adamw").lower()
    if opt_type == "hybrid_muon":
        optimizer, optim_msg = build_hybrid_muon_optimizer(wam, training_cfg)
    elif opt_type in ("muon", "gmuon"):
        optimizer, optim_msg = get_muon_optimizer(wam, training_cfg)
    else:
        optimizer, optim_msg = build_optimizer(
            [p for p in wam.parameters() if p.requires_grad], training_cfg
        )
    scaler, autocast_kwargs = get_autocast_scaler(cfg.get("precision", "bf16"))
    scheduler = None
    sched_msg = None
    if training_cfg.get("scheduler"):
        scheduler, sched_msg = build_scheduler(optimizer, 0, training_cfg)

    # ---- Data ----
    dataset_dicts = OmegaConf.to_container(cfg.get("data", {}), resolve=True)
    dataset_cfgs = []
    for dtype, dcfg in dataset_dicts.items():
        dcfg["type"] = dtype
        dataset_cfgs.append(dcfg)
    train_loader = prepare_dataloader(dataset_cfgs, batch_size, num_workers,
                                      seed=global_seed, shuffle=True, rank=rank, world_size=world_size)
    print(f"[Rank {rank}] len(dataset)={len(train_loader.dataset)}, len(sampler)={len(train_loader.sampler) if hasattr(train_loader, 'sampler') else 'N/A'}, len(dataloader)={len(train_loader)}", flush=True)

    # ---- Load weights from checkpoint (no training state) ----
    load_from = training_cfg.get("load_from")
    if load_from:
        if rank == 0:
            logger.info(green(f"Loading weights from {load_from}"))
        load_weights_only(
            load_from,
            ddp_model,
            ema_model,
            logger,
            rank,
            source=training_cfg.get("load_from_source", "separate"),
        )

    # ---- Resume ----
    global_step = 0
    epoch = 0
    resume_dir = checkpoint_dir if ckpt_dir_is_external else experiment_dir
    resume_path = find_resume_checkpoint(resume_dir)
    if resume_path is None and ckpt_dir_is_external:
        resume_path = find_resume_checkpoint(experiment_dir)
    if resume_path is not None:
        if rank == 0:
            logger.info(green(f"Resuming from {resume_path}"))
        epoch, global_step = load_checkpoint(resume_path, ddp_model, ema_model, optimizer, scheduler)
    elif rank == 0:
        save_worktree(experiment_dir, cfg)
        logger.info(green(f"Saved config to {experiment_dir}"))

    # ---- Logging ----
    if rank == 0:
        # Per-module parameter breakdown
        def _count_params(module, name="wam"):
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in module.parameters() if not p.requires_grad)
            total = trainable + frozen
            return name, trainable, frozen, total

        lines = []
        total_t, total_f = 0, 0
        for mod_name, mod in [
            ("codec", rae),
            ("video_expert", wam.mot.video_expert),
            ("action_expert", wam.mot.action_expert),
            ("action_encoder", wam.action_encoder),
            ("command_encoder", wam.command_encoder),
            ("ego_status_encoder", wam.ego_status_encoder),
        ]:
            if mod is None:
                continue
            name, t, f, s = _count_params(mod, mod_name)
            lines.append(f"  {name}: {s/1e6:.1f}M (trainable={t/1e6:.1f}M, frozen={f/1e6:.1f}M)")
            total_t += t
            total_f += f
        logger.info(green(f"WAM params: {(total_t+total_f)/1e6:.1f}M "
                          f"(trainable={total_t/1e6:.1f}M, frozen={total_f/1e6:.1f}M)"))
        for line in lines:
            logger.info(line)
        logger.info(green(f"Max steps: {max_steps}, batch: {batch_size}x{world_size}"))
        logger.info(optim_msg)
        if sched_msg:
            logger.info(sched_msg)

    dist.barrier()
    ddp_model.train()
    train_loader.set_epoch(epoch)
    train_iter = iter(train_loader)

    while global_step <= max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch += 1
            print(f"[Rank {rank}] StopIteration at epoch boundary, new_epoch={epoch}", flush=True)
            if hasattr(train_loader, "set_epoch"):
                print(f"[Rank {rank}] set_epoch({epoch}) called on train_loader", flush=True)
                train_loader.set_epoch(epoch)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        images = batch["images"]
        actions = batch["actions"]

        optimizer.zero_grad(set_to_none=True)
        with autocast(**autocast_kwargs):
            loss, loss_dict = ddp_model(
                images, actions,
                driving_command=batch.get("driving_command"),
                ego_status=batch.get("ego_status"),
            )

        if scaler:
            scaler.scale(loss).backward()
            if clip_grad is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), clip_grad)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        update_ema(ema_model, wam, ema_decay)

        if log_every > 0 and global_step % log_every == 0 and rank == 0:
            stats = {}
            for k, v in loss_dict.items():
                stats[f"loss/{k}"] = v.detach().item() if isinstance(v, torch.Tensor) else v
            if len(optimizer.param_groups) == 1:
                stats["lr"] = optimizer.param_groups[0]["lr"]
            else:
                for index, group in enumerate(optimizer.param_groups):
                    group_name = group.get("name", str(index))
                    stats[f"lr/{group_name}"] = group["lr"]
            logger.info(
                yellow(f"[Step {global_step}/{max_steps}] ")
                + ", ".join(f"{k}: {v:.4f}" for k, v in stats.items())
            )

        # ---- Sampling / Visualization ----
        if sample_every > 0 and global_step % sample_every == 0 and rank == 0:
            logger.info(green("Generating EMA samples..."))
            with torch.no_grad():
                sample_batch = {k: v[:1] for k, v in batch.items() if isinstance(v, torch.Tensor)}
                B_s, S_s, _, H_s, W_s = sample_batch["images"].shape
                S_pred = S_s - num_hist_frames
                hist_images = sample_batch["images"][:, :num_hist_frames]
                hist_actions = sample_batch["actions"][:, :num_hist_frames]
                gt_images = sample_batch["images"][0]
                gt_actions = sample_batch["actions"][0, num_hist_frames:]

                with autocast(**autocast_kwargs):
                    pred_images, pred_actions = ema_model.infer_joint(
                        hist_images, hist_actions,
                        num_pred_frames=S_pred, num_pred_steps=S_pred,
                        num_inference_steps=fm_video.sample_steps,
                        driving_command=sample_batch.get("driving_command"),
                        ego_status=sample_batch.get("ego_status"),
                    )

                sample_path = Path(sample_dir) / f"step_{global_step}"
                sample_path.mkdir(parents=True, exist_ok=True)

                # --- BEV trajectory plot ---
                sample_cmd = sample_batch.get("driving_command", None)
                if sample_cmd is not None:
                    sample_cmd = sample_cmd[0]
                sample_hist_actions = sample_batch["actions"][0, :num_hist_frames]
                bev_img = plot_trajectory_bev(
                    gt_actions, pred_actions[0],
                    hist_actions=sample_hist_actions,
                    driving_command=sample_cmd,
                    action_mode=action_mode)
                if feature_only_representation and pred_images is not None:
                    predicted_representation = pred_images[0]
                    if predicted_representation.shape[0] == S_s:
                        predicted_representation = predicted_representation[
                            num_hist_frames:
                        ]
                    target_representation = gt_images[num_hist_frames:]
                    torch.save(
                        {
                            "representation_name": getattr(
                                ema_model, "representation_name", "feature"
                            ),
                            "history": hist_images[0].detach().cpu(),
                            "target": target_representation.detach().cpu(),
                            "prediction": predicted_representation.detach().cpu(),
                            "history_actions": hist_actions[0].detach().cpu(),
                            "target_actions": gt_actions.detach().cpu(),
                            "prediction_actions": pred_actions[0].detach().cpu(),
                        },
                        sample_path / "representation_prediction.pt",
                    )
                elif pred_images is not None:
                    gt_np = images_to_numpys(gt_images.float())
                    pred_np = images_to_numpys(pred_images[0].float().clamp(0, 1))
                    gt_frames_v = (gt_images.float().clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu()
                    pred_frames_v = (pred_images[0].float().clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu()
                    bev_tensor = torch.from_numpy(bev_img).permute(2, 0, 1).float() / 255.0
                    bev_resized = F.interpolate(
                        bev_tensor.unsqueeze(0),
                        size=(gt_frames_v.shape[1], int(gt_frames_v.shape[1] * bev_tensor.shape[2] / bev_tensor.shape[1])),
                        mode="bilinear", align_corners=False,
                    ).squeeze(0).permute(1, 2, 0)
                    bev_frames = bev_resized.unsqueeze(0).expand(S_s, -1, -1, -1)
                    bev_frames_uint8 = (bev_frames.clamp(0, 1) * 255).to(torch.uint8).cpu()
                    combined = []
                    for f_idx in range(S_s):
                        row_video = torch.cat([gt_frames_v[f_idx], pred_frames_v[f_idx]], dim=1)
                        row_video_bev = torch.cat([row_video, bev_frames_uint8[f_idx]], dim=1)
                        combined.append(row_video_bev)
                    video_frames = torch.stack(combined, dim=0)
                    sample_fps = int(fm_v_cfg.get("sample_fps", 4))
                    write_video(str(sample_path / "comparison.mp4"), video_frames, fps=sample_fps)
                    grid = v_cat([gt_np, pred_np])
                    save_numpy_array_as_image(grid, sample_path / "comparison.png")

                # Save BEV-only plot
                import numpy as np
                from utils.io_utils import save_numpy_array_as_image as save_img
                save_img(bev_img, sample_path / "trajectory_bev.png")

                # Log action metrics
                gt_traj = _cumsum_traj_with_yaw(gt_actions, action_mode=action_mode)
                pred_traj = _cumsum_traj_with_yaw(pred_actions[0], action_mode=action_mode)
                ade = (gt_traj - pred_traj).norm(dim=-1).mean().item()
                fde = (gt_traj[-1] - pred_traj[-1]).norm().item()
                logger.info(green(f"ADE: {ade:.3f}m, FDE: {fde:.3f}m"))
                logger.info(green(f"Saved samples to {sample_path}"))

            # Flush CUDA stream so rank-0-only work doesn't delay NCCL on next backward
            torch.cuda.synchronize(device)

        if save_every > 0 and global_step % save_every == 0 and global_step > 0 and rank == 0:
            logger.info(f"Saving checkpoint at step {global_step}...")
            ckpt_path = f"{checkpoint_dir}/iter-{global_step:08d}.pt"
            save_checkpoint(ckpt_path, global_step, epoch, ddp_model, ema_model, optimizer, scheduler)

        global_step += 1

    dist.barrier()
    logger.info("Done!")
    cleanup_distributed()


if __name__ == "__main__":
    main()
