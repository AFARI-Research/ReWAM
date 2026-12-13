"""Run 2 Hz WAM inference and render NAVSIM comparisons."""

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
import torch

from models.wam.sampling import FlowMatcher
from models.wam.wam import WAM, resolve_prediction_types
from train_wam import build_wam, instantiate_wam
from utils.model_utils import instantiate_from_config


def _load_wam_config(config: str | Path | DictConfig) -> DictConfig:
    cfg = config if isinstance(config, DictConfig) else OmegaConf.load(config)
    if "model" in cfg or "agent" not in cfg:
        return cfg
    model_config = cfg.agent.saved_config
    return model_config if isinstance(model_config, DictConfig) else OmegaConf.load(model_config)


def _load_checkpoint(model, path: Path, use_ema: bool) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if use_ema and "ema" in checkpoint:
        state_name = "ema"
    elif "model" in checkpoint:
        state_name = "model"
    elif "state_dict" in checkpoint:
        state_name = "state_dict"
    else:
        state_name = "checkpoint"
    state = checkpoint if state_name == "checkpoint" else checkpoint[state_name]
    model.load_state_dict(state, strict=True)
    del state, checkpoint
    return state_name


def _flow_matcher(config: dict[str, Any], default_type: str) -> FlowMatcher:
    return FlowMatcher(
        latent_dim=int(config.get("latent_dim", 1024)),
        reference_dim=int(config.get("reference_dim", 4096)),
        per_frame=bool(config.get("per_frame", True)),
        time_dist_type=str(config.get("time_dist_type", default_type)),
        time_dist_mu=float(config.get("time_dist_mu", 0.0)),
        time_dist_sigma=float(config.get("time_dist_sigma", 1.0)),
        sample_steps=int(config.get("sample_steps", 10)),
        sampling_method=str(config.get("sampling_method", "euler")),
        use_time_shift=bool(config.get("use_time_shift", True)),
        time_shift=(
            float(config["time_shift"])
            if config.get("time_shift") is not None
            else None
        ),
    )


def _build_wam_for_inference(
    cfg: DictConfig,
    codec,
    device: torch.device,
    logger,
    rank: int,
) -> WAM:
    model_cfg = OmegaConf.to_container(cfg.get("model", {}), resolve=True)
    training_cfg = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    if model_cfg.get("action_mode") != "trajectory":
        raise ValueError("WAM inference requires trajectory action mode")
    if not bool(model_cfg.get("use_driving_command", True)):
        raise ValueError("WAM inference requires WAM driving-command conditioning")
    if not bool(model_cfg.get("use_ego_status", True)):
        raise ValueError("WAM inference requires WAM ego-status conditioning")

    tubelet_size = int(getattr(codec, "tubelet_size", 1))
    mot, action_encoder, _ = build_wam(
        cfg,
        device,
        logger,
        rank,
        video_tubelet_size=tubelet_size,
    )
    fm_video_cfg = dict(training_cfg.get("flow_matching_video", {}))
    fm_action_cfg = dict(training_cfg.get("flow_matching_action", {}))
    prediction, video_prediction, action_prediction = resolve_prediction_types(
        model_cfg,
        fm_video_cfg,
        fm_action_cfg,
    )
    guidance = dict(training_cfg.get("guidance", {}))
    kwargs = {
        "mot": mot,
        "action_encoder": action_encoder,
        "rae": codec,
        "fm_video": _flow_matcher(fm_video_cfg, "logit-normal"),
        "fm_action": _flow_matcher(fm_action_cfg, "uniform"),
        "num_hist_frames": int(
            training_cfg.get(
                "num_hist_frames", model_cfg.get("num_hist_frames", 4)
            )
        ),
        "prediction": prediction,
        "video_prediction": video_prediction,
        "action_prediction": action_prediction,
        "action_loss_weight": float(training_cfg.get("action_loss_weight", 1.0)),
        "timestep_sampling": str(
            training_cfg.get("timestep_sampling", "independent")
        ),
        "base_model_coeff": float(model_cfg.get("base_model_coeff", 0.0)),
        "mask_type": model_cfg["mask_type"],
        "action_mode": "trajectory",
        "video_tubelet_size": tubelet_size,
        "video_latent_patch_size": int(
            model_cfg.get("video_latent_patch_size", 1)
        ),
        "use_driving_command": True,
        "use_ego_status": True,
        "ig_scale": float(guidance.get("ig_scale", 1.0)),
        "ig_t_min": float(guidance.get("ig_t_min", 0.0)),
        "ig_t_max": float(guidance.get("ig_t_max", 1.0)),
    }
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
            kwargs[name] = value
    return instantiate_wam(model_cfg["wam_type"], training_cfg, **kwargs).to(device)


def load_model(config, checkpoint, device):
    cfg = _load_wam_config(config)
    rae = instantiate_from_config(OmegaConf.to_container(cfg.rae, resolve=True)).to(device)
    wam = _build_wam_for_inference(cfg, rae, device, logging.getLogger(__name__), rank=1)
    _load_checkpoint(wam, Path(checkpoint), use_ema=True)
    return wam.eval().requires_grad_(False)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--token", required=True, help="NAVSIM anchor token")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--commands", nargs="+", choices=("observed", "left", "straight", "right"), default=["observed"])
    args = parser.parse_args()
    data_root = os.environ.get("OPENSCENE_DATA_ROOT")
    if not data_root:
        parser.error("Source setup_uv_env.sh or set OPENSCENE_DATA_ROOT for NAVSIM comparisons")
    if len(set(args.commands)) > 1:
        from visualize_wam_counterfactual import visualize_counterfactual

        visualize_counterfactual(args, Path(data_root))
    else:
        from visualize_wam_comparison import visualize_comparison

        visualize_comparison(args, Path(data_root))


if __name__ == "__main__":
    main()
