"""Train an RAE-based video world model with optional chain-of-forward rollout."""

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.cuda.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.io import write_video

from data import build_dataloader
from data.collate_fn import collate_fn
from models.wam.mot_wm import MoTDDTWM
from models.wam.sampling import FlowMatcher
from models.wam.wam import resolve_prediction_types
from models.wam.world_model import WorldModel, build_rollout_conditions
from utils.dist_utils import cleanup_distributed, setup_distributed
from utils.hybrid_muon import build_hybrid_muon_optimizer
from utils.log_utils import green, yellow
from utils.model_utils import instantiate_from_config
from utils.optim_utils import build_optimizer, build_scheduler, get_muon_optimizer
from utils.resume_utils import (
    configure_experiment_dirs,
    find_resume_checkpoint,
    save_worktree,
)
from utils.trajectory_visualization import (
    build_future_trajectory_windows,
    render_framewise_trajectory_video,
)
from utils.train_utils import get_autocast_scaler, update_ema


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def _log(logger, message) -> None:
    if logger is not None:
        logger.info(message)


def build_world_model(cfg, device, logger=None, rank: int = 0) -> WorldModel:
    training_cfg = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)
    mot_type = str(model_cfg.get("mot_type", "ddt"))
    wm_type = str(model_cfg.get("wam_type", "wm"))
    if wm_type == "wm":
        expected_mask = "wm"
        if mot_type == "ddt":
            mot_cls = MoTDDTWM
        else:
            raise ValueError(f"Unknown WM mot_type: {mot_type}")
        model_cls = WorldModel
    elif wm_type == "wm_action_first":
        expected_mask = "wam_action_first"
        from models.wam.world_model_action_first import ActionFirstWorldModel

        if mot_type == "ddt":
            from models.wam.mot_action_first import MoTDDTActionFirst

            mot_cls = MoTDDTActionFirst
        else:
            raise ValueError(f"Unknown action-first WM mot_type: {mot_type}")
        model_cls = ActionFirstWorldModel
    else:
        raise ValueError(f"Unknown world-model type: {wm_type}")
    actual_mask = str(model_cfg.get("mask_type", expected_mask))
    if actual_mask != expected_mask:
        raise ValueError(
            f"{wm_type} requires mask_type={expected_mask}, got {actual_mask}"
        )

    codec_config = cfg.get("codec", None)
    legacy_codec = codec_config is None
    if legacy_codec:
        codec_config = cfg.get("rae", None)
    if codec_config is None:
        raise ValueError("Config must define codec or legacy rae")
    codec = instantiate_from_config(
        OmegaConf.to_container(codec_config, resolve=True)
    ).to(device)
    codec_ckpt = cfg.get("rae_ckpt", None) if legacy_codec else cfg.get("codec_ckpt", None)
    if codec_ckpt:
        checkpoint = torch.load(codec_ckpt, map_location="cpu")
        codec.load_state_dict(
            checkpoint.get("ema", checkpoint.get("model", checkpoint)), strict=False
        )
        if rank == 0:
            _log(logger, green(f"Loaded representation codec from {codec_ckpt}"))
    codec.eval().requires_grad_(False)

    video_cfg = model_cfg["video_expert"]
    action_cfg = model_cfg["action_expert"]
    video_expert = instantiate_from_config(video_cfg).to(device)
    action_expert = instantiate_from_config(action_cfg).to(device)
    action_encoder = instantiate_from_config(model_cfg["action_encoder"]).to(device)
    if mot_type == "ddt":
        action_expert.init_from_video_ddt(video_expert)
    else:
        action_expert.init_from_video_dit(video_expert)

    input_size = video_cfg["params"].get("encoder_input_size", (272, 480))
    patch_size = int(video_cfg["params"].get("patch_size", 16))
    tokens_per_frame = (int(input_size[0]) // patch_size) * (
        int(input_size[1]) // patch_size
    )
    num_hist_frames = int(model_cfg.get("num_hist_frames", 4))
    tubelet_size = int(getattr(codec, "tubelet_size", 1))
    mot_kwargs = dict(
        num_hist_frames=num_hist_frames,
        video_tokens_per_frame=tokens_per_frame,
        video_tubelet_size=tubelet_size,
        checkpoint_block_indices=model_cfg.get("checkpoint_block_indices"),
    )
    mot = mot_cls(video_expert, action_expert, **mot_kwargs)

    fm_video_cfg = training_cfg.get("flow_matching_video", {})
    fm_action_cfg = training_cfg.get("flow_matching_action", {})
    prediction, video_prediction, action_prediction = resolve_prediction_types(
        model_cfg, fm_video_cfg, fm_action_cfg
    )
    fm_video = FlowMatcher(
        latent_dim=int(fm_video_cfg.get("latent_dim", 1024)),
        reference_dim=int(fm_video_cfg.get("reference_dim", 4096)),
        per_frame=bool(fm_video_cfg.get("per_frame", True)),
        time_dist_type=str(fm_video_cfg.get("time_dist_type", "logit-normal")),
        time_dist_mu=float(fm_video_cfg.get("time_dist_mu", 0.0)),
        time_dist_sigma=float(fm_video_cfg.get("time_dist_sigma", 1.0)),
        sample_steps=int(fm_video_cfg.get("sample_steps", 10)),
        sampling_method=str(fm_video_cfg.get("sampling_method", "euler")),
        use_time_shift=bool(fm_video_cfg.get("use_time_shift", True)),
    )
    fm_action = FlowMatcher(
        latent_dim=int(fm_action_cfg.get("latent_dim", 3)),
        reference_dim=int(fm_action_cfg.get("reference_dim", 9)),
        per_frame=bool(fm_action_cfg.get("per_frame", True)),
        time_dist_type=str(fm_action_cfg.get("time_dist_type", "uniform")),
        time_dist_mu=float(fm_action_cfg.get("time_dist_mu", 0.0)),
        time_dist_sigma=float(fm_action_cfg.get("time_dist_sigma", 1.0)),
        sample_steps=int(fm_action_cfg.get("sample_steps", 10)),
        sampling_method=str(fm_action_cfg.get("sampling_method", "euler")),
        use_time_shift=bool(fm_action_cfg.get("use_time_shift", False)),
    )
    guidance = training_cfg.get("guidance", {})
    model_kwargs = dict(
        mot=mot,
        action_encoder=action_encoder,
        rae=codec,
        fm_video=fm_video,
        fm_action=fm_action,
        num_hist_frames=num_hist_frames,
        prediction=prediction,
        video_prediction=video_prediction,
        action_prediction=action_prediction,
        base_model_coeff=float(model_cfg.get("base_model_coeff", 0.0)),
        action_loss_weight=float(training_cfg.get("action_loss_weight", 1.0)),
        timestep_sampling=str(training_cfg.get("timestep_sampling", "independent")),
        action_mode=str(model_cfg.get("action_mode", "trajectory")),
        video_tubelet_size=tubelet_size,
        video_latent_patch_size=int(model_cfg.get("video_latent_patch_size", 1)),
        use_driving_command=bool(model_cfg.get("use_driving_command", True)),
        use_ego_status=bool(model_cfg.get("use_ego_status", True)),
        ig_scale=float(guidance.get("ig_scale", 1.78)),
        ig_t_min=float(guidance.get("ig_t_min", 0.1)),
        ig_t_max=float(guidance.get("ig_t_max", 1.0)),
    )
    for name in (
        "normalize_ego_status",
        "ego_status_mean",
        "ego_status_std",
        "ego_status_clip",
    ):
        if name in model_cfg:
            value = model_cfg[name]
            if name in ("ego_status_mean", "ego_status_std"):
                value = tuple(value)
            model_kwargs[name] = value
    world_model = model_cls(**model_kwargs).to(device)
    if rank == 0:
        if world_model.requires_future_actions:
            message = (
                f"Built action-first {mot_type.upper()} WM with clean "
                "future-action conditions"
            )
        else:
            message = f"Built {mot_type.upper()} WM; action prediction head is frozen"
        _log(logger, green(message))
    return world_model


def _dataset_configs(cfg) -> list[dict]:
    datasets = OmegaConf.to_container(cfg.get("data", {}), resolve=True)
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)
    training_cfg = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    rollout_cfg = training_cfg.get("rollout", {})
    num_pred_frames = int(rollout_cfg.get("num_pred_frames", 8))
    num_rollouts = int(rollout_cfg.get("num_rollouts", 3))
    sample_rollouts = int(training_cfg.get("sample_rollouts", num_rollouts))
    sample_every = int(training_cfg.get("sample_every", 400))
    visualization_node = cfg.get("trajectory_visualization", None)
    visualization_cfg = (
        OmegaConf.to_container(visualization_node, resolve=True)
        if visualization_node is not None
        else {}
    )
    trajectory_future_frames = int(
        visualization_cfg.get("future_frames", num_pred_frames)
    )
    if trajectory_future_frames <= 0:
        raise ValueError("trajectory_visualization.future_frames must be positive")
    output = []
    for dataset_type, dataset_cfg in datasets.items():
        if model_cfg.get("wam_type") == "wm_action_first":
            if dataset_type != "nuplan_wam":
                raise ValueError(
                    "Action-first trajectory visualization currently requires nuplan_wam"
                )
            dataset_cfg["return_trajectory_calibration"] = True
            action_lookahead_frames = 0
            if sample_every > 0:
                history_frames = int(
                    dataset_cfg.get(
                        "history_frames", model_cfg.get("num_hist_frames", 4)
                    )
                )
                subsequence_length = int(dataset_cfg["subsequence_length"])
                visualization_steps = (
                    history_frames
                    + sample_rollouts * num_pred_frames
                    + trajectory_future_frames
                )
                action_lookahead_frames = max(
                    0, visualization_steps - subsequence_length
                )
            if action_lookahead_frames > 0:
                dataset_cfg["action_lookahead_frames"] = max(
                    int(dataset_cfg.get("action_lookahead_frames", 0)),
                    action_lookahead_frames,
                )
        dataset_cfg["type"] = dataset_type
        output.append(dataset_cfg)
    return output


def _save_checkpoint(
    path: Path,
    global_step: int,
    data_step: int,
    epoch: int,
    model: WorldModel,
    ema_model: WorldModel,
    optimizer,
    scheduler,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": global_step,
            "data_step": data_step,
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
        },
        path,
    )


def _load_training_checkpoint(path, model, ema_model, optimizer, scheduler):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint["ema"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return (
        int(checkpoint.get("step", 0)),
        int(checkpoint.get("data_step", checkpoint.get("step", 0))),
        int(checkpoint.get("epoch", 0)),
    )


def _load_weights(path, model, ema_model, logger, rank):
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    missing, unexpected = model.load_state_dict(state, strict=False)
    ema_state = checkpoint.get("ema", state)
    ema_model.load_state_dict(ema_state, strict=False)
    if rank == 0:
        _log(
            logger,
            green(
                f"Loaded weights from {path}; missing={len(missing)}, "
                f"unexpected={len(unexpected)}"
            ),
        )


def _save_rollout_video(
    ema_model: WorldModel,
    batch: dict,
    path: Path,
    num_hist_frames: int,
    num_pred_frames: int,
    num_rollouts: int,
    num_inference_steps: int,
    sample_fps: int,
    autocast_kwargs: dict,
    trajectory_future_frames: int,
) -> None:
    sample = {
        key: value[:1] for key, value in batch.items() if isinstance(value, torch.Tensor)
    }
    action_windows, commands, statuses = build_rollout_conditions(
        sample["actions"],
        sample["driving_commands"],
        sample["ego_statuses"],
        num_hist_frames,
        num_pred_frames,
        num_rollouts,
        ema_model.action_mode,
        include_future_actions=ema_model.requires_future_actions,
    )
    num_future = num_pred_frames * num_rollouts
    frame_future_trajectories = None
    if ema_model.requires_future_actions:
        required_calibration = (
            "history_camera_intrinsics",
            "history_ego_to_camera",
        )
        missing = [name for name in required_calibration if name not in sample]
        if missing:
            raise KeyError(
                "Action-first WM visualization requires: " + ", ".join(missing)
            )
        frame_future_trajectories = build_future_trajectory_windows(
            sample["actions"],
            num_hist_frames,
            1,
            num_future,
            trajectory_future_frames,
            ema_model.action_mode,
            reference_offset_frames=1,
        )
    targets = sample["images"][0, num_hist_frames:num_hist_frames + num_future]
    target_frames = (
        targets.float()
        .clamp(0, 1)
        .mul(255)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
    )

    configured_ig_scale = float(ema_model.ig_scale)
    cpu_rng_state = torch.get_rng_state()
    model_device = next(ema_model.parameters()).device
    cuda_rng_state = (
        torch.cuda.get_rng_state(model_device) if model_device.type == "cuda" else None
    )
    comparisons = {}
    try:
        for index, (label, ig_scale) in enumerate(
            (("no_ig", 1.0), ("ig", configured_ig_scale))
        ):
            if index:
                torch.set_rng_state(cpu_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state(cuda_rng_state, model_device)
            ema_model.ig_scale = ig_scale
            with torch.no_grad(), autocast(**autocast_kwargs):
                predictions = ema_model.rollout_video(
                    sample["images"][:, :num_hist_frames],
                    action_windows,
                    commands,
                    statuses,
                    num_pred_frames,
                    num_rollouts,
                    num_inference_steps,
                )[0]
            if frame_future_trajectories is None:
                pred_frames = (
                    predictions.float()
                    .clamp(0, 1)
                    .mul(255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                )
            else:
                pred_frames = render_framewise_trajectory_video(
                    predictions,
                    frame_future_trajectories[0],
                    sample["history_camera_intrinsics"][0],
                    sample["history_ego_to_camera"][0],
                )
            comparisons[label] = torch.cat([target_frames.cpu(), pred_frames.cpu()], dim=1)
    finally:
        ema_model.ig_scale = configured_ig_scale
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, model_device)

    path.parent.mkdir(parents=True, exist_ok=True)
    write_video(
        str(path.with_name(f"{path.stem}_no_ig{path.suffix}")),
        comparisons["no_ig"],
        fps=sample_fps,
    )
    scale_tag = f"{configured_ig_scale:g}".replace("-", "m").replace(".", "p")
    write_video(
        str(path.with_name(f"{path.stem}_ig_{scale_tag}{path.suffix}")),
        comparisons["ig"],
        fps=sample_fps,
    )


@hydra.main(config_path="../configs", config_name="wm_dinov3_train", version_base=None)
def main(cfg: DictConfig):
    rank, world_size, device = setup_distributed()
    training_cfg = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)

    global_seed = int(cfg.get("global_seed", 0))
    process_seed = global_seed * world_size + rank
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    np.random.seed(process_seed)
    random.seed(process_seed)

    experiment_dir, checkpoint_dir, sample_dir, logger = configure_experiment_dirs(
        cfg, rank
    )
    world_model = build_world_model(cfg, device, logger, rank)
    ema_model = deepcopy(world_model).eval().requires_grad_(False)
    ddp_model = DDP(
        world_model,
        device_ids=[device.index],
        broadcast_buffers=False,
        find_unused_parameters=model_cfg.get("mot_type", "ddt") == "std",
    )

    optimizer_type = str(training_cfg.get("optimizer", {}).get("type", "muon")).lower()
    if optimizer_type == "hybrid_muon":
        optimizer, optimizer_message = build_hybrid_muon_optimizer(
            world_model, training_cfg
        )
    elif optimizer_type in ("muon", "gmuon"):
        optimizer, optimizer_message = get_muon_optimizer(world_model, training_cfg)
    else:
        optimizer, optimizer_message = build_optimizer(
            [parameter for parameter in world_model.parameters() if parameter.requires_grad],
            training_cfg,
        )
    scaler, autocast_kwargs = get_autocast_scaler(cfg.get("precision", "bf16"))
    scheduler = None
    scheduler_message = None
    if training_cfg.get("scheduler"):
        scheduler, scheduler_message = build_scheduler(optimizer, 0, training_cfg)

    batch_size = int(training_cfg.get("batch_size", 16))
    workers = int(training_cfg.get("num_workers", 8))
    dataset_configs = _dataset_configs(cfg)
    num_hist_frames = int(model_cfg.get("num_hist_frames", 4))
    action_mode = str(model_cfg.get("action_mode", "trajectory"))
    for dataset_config in dataset_configs:
        if int(dataset_config.get("history_frames", num_hist_frames)) != num_hist_frames:
            raise ValueError("Dataset and model history_frames must match")
        if str(dataset_config.get("action_mode", action_mode)) != action_mode:
            raise ValueError("Dataset and model action_mode must match")
    train_loader = build_dataloader(
        dataset_configs,
        batch_size=batch_size,
        num_workers=workers,
        seed=global_seed,
        shuffle=True,
        collate_fn=collate_fn,
        rank=rank,
        world_size=world_size,
    )

    global_step = 0
    data_step = 0
    epoch = 0
    load_from = training_cfg.get("load_from")
    if load_from:
        _load_weights(load_from, world_model, ema_model, logger, rank)
    external_checkpoint_dir = cfg.get("checkpoint_dir", None) is not None
    resume_dir = checkpoint_dir if external_checkpoint_dir else experiment_dir
    resume_path = find_resume_checkpoint(resume_dir)
    if resume_path is not None:
        global_step, data_step, epoch = _load_training_checkpoint(
            resume_path, world_model, ema_model, optimizer, scheduler
        )
        if rank == 0:
            logger.info(green(f"Resumed from {resume_path}"))
    elif rank == 0:
        save_worktree(experiment_dir, cfg)

    max_steps = int(training_cfg.get("max_steps", 40000))
    rollout_cfg = training_cfg.get("rollout", {})
    rollout_every = int(rollout_cfg.get("every_n_data_steps", 10))
    rollout_rounds = int(rollout_cfg.get("num_rollouts", 3))
    num_pred_frames = int(rollout_cfg.get("num_pred_frames", 8))
    clip_grad = training_cfg.get("clip_grad")
    clip_grad = float(clip_grad) if clip_grad is not None else None
    ema_decay = float(training_cfg.get("ema_decay", 0.9995))
    log_every = int(training_cfg.get("log_every", 10))
    sample_every = int(training_cfg.get("sample_every", 400))
    save_every = int(training_cfg.get("save_every", 1000))
    sample_rollouts = int(training_cfg.get("sample_rollouts", rollout_rounds))
    sample_fps = int(training_cfg.get("flow_matching_video", {}).get("sample_fps", 4))
    inference_steps = int(
        training_cfg.get("flow_matching_video", {}).get("sample_steps", 10)
    )
    trajectory_visualization_node = cfg.get("trajectory_visualization", None)
    trajectory_visualization_cfg = (
        OmegaConf.to_container(trajectory_visualization_node, resolve=True)
        if trajectory_visualization_node is not None
        else {}
    )
    trajectory_future_frames = int(
        trajectory_visualization_cfg.get("future_frames", num_pred_frames)
    )
    if trajectory_future_frames <= 0:
        raise ValueError("trajectory_visualization.future_frames must be positive")

    required_frames = num_hist_frames + max(
        rollout_rounds, sample_rollouts
    ) * num_pred_frames
    if rank == 0:
        trainable = sum(
            parameter.numel()
            for parameter in world_model.parameters()
            if parameter.requires_grad
        )
        frozen = sum(
            parameter.numel()
            for parameter in world_model.parameters()
            if not parameter.requires_grad
        )
        logger.info(
            green(
                f"WM params: {(trainable + frozen) / 1e6:.1f}M "
                f"(trainable={trainable / 1e6:.1f}M, frozen={frozen / 1e6:.1f}M)"
            )
        )
        logger.info(
            green(
                f"CoF: every {rollout_every} data steps, {rollout_rounds} rounds; "
                f"optimizer max_steps={max_steps}"
            )
        )
        logger.info(optimizer_message)
        if scheduler_message:
            logger.info(scheduler_message)

    _barrier()
    ddp_model.train()
    world_model.rae.eval()
    train_loader.set_epoch(epoch)
    train_iterator = iter(train_loader)
    next_sample = (
        0
        if sample_every > 0 and global_step == 0
        else (
            ((global_step // sample_every) + 1) * sample_every
            if sample_every > 0
            else None
        )
    )
    next_save = (
        ((global_step // save_every) + 1) * save_every if save_every > 0 else None
    )

    while global_step < max_steps:
        try:
            batch = next(train_iterator)
        except StopIteration:
            epoch += 1
            train_loader.set_epoch(epoch)
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        if batch["images"].shape[1] < required_frames:
            raise ValueError(
                f"Training sequence has {batch['images'].shape[1]} frames, "
                f"but CoF requires {required_frames}"
            )
        if "driving_commands" not in batch or "ego_statuses" not in batch:
            raise KeyError("WM training requires return_full_conditions=true")

        if next_sample is not None and global_step >= next_sample:
            _barrier()
            if rank == 0:
                ema_model.eval()
                logger.info(green(f"Generating {sample_rollouts}-round WM sample"))
                _save_rollout_video(
                    ema_model,
                    batch,
                    Path(sample_dir) / f"step_{global_step}" / "comparison.mp4",
                    num_hist_frames,
                    num_pred_frames,
                    sample_rollouts,
                    inference_steps,
                    sample_fps,
                    autocast_kwargs,
                    trajectory_future_frames,
                )
            _barrier()
            next_sample += sample_every

        rounds = (
            rollout_rounds
            if rollout_every > 0 and data_step % rollout_every == 0
            else 1
        )
        action_windows, commands, statuses = build_rollout_conditions(
            batch["actions"],
            batch["driving_commands"],
            batch["ego_statuses"],
            num_hist_frames,
            num_pred_frames,
            rounds,
            world_model.action_mode,
            include_future_actions=world_model.requires_future_actions,
        )
        encode_frames = num_hist_frames + rounds * num_pred_frames
        with torch.no_grad(), autocast(**autocast_kwargs):
            gt_latents, _ = world_model.encode_video_sequence(
                batch["images"][:, :encode_frames]
            )
        num_hist_video = num_hist_frames // world_model.video_tubelet_size
        num_pred_video = num_pred_frames // world_model.video_tubelet_size
        z_hist = gt_latents[:, :num_hist_video]

        for rollout_idx in range(rounds):
            if global_step >= max_steps:
                break
            target_start = num_hist_video + rollout_idx * num_pred_video
            z_target = gt_latents[:, target_start:target_start + num_pred_video]
            optimizer.zero_grad(set_to_none=True)
            with autocast(**autocast_kwargs):
                loss, loss_dict, prediction = ddp_model(
                    z_hist=z_hist,
                    z_target=z_target,
                    hist_actions=action_windows[:, rollout_idx],
                    driving_command=commands[:, rollout_idx],
                    ego_status=statuses[:, rollout_idx],
                )
            if scaler is not None:
                scaler.scale(loss).backward()
                if clip_grad is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(world_model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(world_model.parameters(), clip_grad)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            update_ema(ema_model, world_model, ema_decay)
            global_step += 1

            if log_every > 0 and global_step % log_every == 0 and rank == 0:
                stats = ", ".join(
                    f"{name}={float(value):.4f}" for name, value in loss_dict.items()
                )
                logger.info(
                    yellow(
                        f"[update {global_step}/{max_steps}, data {data_step}, "
                        f"rollout {rollout_idx + 1}/{rounds}] {stats}"
                    )
                )
            z_hist = torch.cat([z_hist, prediction.detach()], dim=1)[
                :, -num_hist_video:
            ]

        data_step += 1
        should_sample = next_sample is not None and global_step >= next_sample
        should_save = next_save is not None and global_step >= next_save
        if should_sample:
            _barrier()
            if rank == 0:
                ema_model.eval()
                logger.info(green(f"Generating {sample_rollouts}-round WM sample"))
                _save_rollout_video(
                    ema_model,
                    batch,
                    Path(sample_dir) / f"step_{global_step}" / "comparison.mp4",
                    num_hist_frames,
                    num_pred_frames,
                    sample_rollouts,
                    inference_steps,
                    sample_fps,
                    autocast_kwargs,
                    trajectory_future_frames,
                )
            _barrier()
            next_sample += sample_every
        if should_save:
            _barrier()
            if rank == 0:
                checkpoint_path = Path(checkpoint_dir) / f"iter-{global_step:08d}.pt"
                _save_checkpoint(
                    checkpoint_path,
                    global_step,
                    data_step,
                    epoch,
                    world_model,
                    ema_model,
                    optimizer,
                    scheduler,
                )
                logger.info(green(f"Saved checkpoint to {checkpoint_path}"))
            _barrier()
            next_save += save_every

    _barrier()
    if rank == 0:
        logger.info("Done")
    cleanup_distributed()


if __name__ == "__main__":
    main()
