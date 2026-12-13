"""WAM: World Action Model with MoT video+action experts.

Integrates:
- A frozen RAE/VAE representation codec for video encoding/decoding
- ActionEncoder for action tokenization
- MoTDDT for joint video+action processing with mixed attention
- FlowMatcher for video and action flow matching (configurable timestep coupling)
- REPA (optional) for representation alignment
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sampling import FlowMatcher, shift_t
from .condition_encoders import (
    CommandEncoder,
    EgoStatusEncoder,
    DEFAULT_EGO_STATUS_MEAN,
    DEFAULT_EGO_STATUS_STD,
    DEFAULT_EGO_STATUS_CLIP,
)


_PREDICTION_TYPES = ("x", "velocity")
_TIMESTEP_SAMPLING_TYPES = ("independent", "shared")


def _normalize_prediction_type(value: str, name: str) -> str:
    prediction = str(value).lower()
    if prediction not in _PREDICTION_TYPES:
        raise ValueError(f"Unknown {name}: {value}")
    return prediction


def resolve_prediction_types(
    model_config,
    flow_matching_video_config=None,
    flow_matching_action_config=None,
) -> tuple[str, str, str]:
    """Resolve shared and per-branch prediction types with legacy fallbacks."""
    if model_config is None:
        model_config = {}
    if flow_matching_video_config is None:
        flow_matching_video_config = {}
    if flow_matching_action_config is None:
        flow_matching_action_config = {}

    shared = model_config.get("prediction")
    if shared is None:
        shared = flow_matching_video_config.get("prediction", "x")
    shared = _normalize_prediction_type(shared, "prediction type")

    video_explicit = model_config.get("video_prediction")
    action_explicit = model_config.get("action_prediction")
    video = _normalize_prediction_type(
        shared if video_explicit is None else video_explicit,
        "video prediction type",
    )
    action = _normalize_prediction_type(
        shared if action_explicit is None else action_explicit,
        "action prediction type",
    )

    for name, explicit, resolved, legacy_config in (
        ("video", video_explicit, video, flow_matching_video_config),
        ("action", action_explicit, action, flow_matching_action_config),
    ):
        legacy = legacy_config.get("prediction")
        if explicit is None and legacy is not None:
            legacy = _normalize_prediction_type(
                legacy, f"training.flow_matching_{name}.prediction"
            )
            if legacy != resolved:
                raise ValueError(
                    f"model.prediction={shared} conflicts with legacy "
                    f"training.flow_matching_{name}.prediction={legacy}"
                )

    return shared, video, action


class WAM(nn.Module):
    """World Action Model with dual video/action experts and MoT mixed attention.

    Three inference modes:
    - ``infer_action()``: action-only denoising with video K/V cache (fastest)
    - ``infer_joint()``: joint video + action denoising
    - ``infer_video()``: video-only denoising
    """

    def __init__(
        self,
        mot: nn.Module,
        action_encoder: nn.Module,
        rae: nn.Module,
        fm_video: FlowMatcher,
        fm_action: FlowMatcher,
        num_hist_frames: int = 4,
        prediction: str = "x",
        video_prediction: str | None = None,
        action_prediction: str | None = None,
        repa_coeff: float = 0.0,
        base_model_coeff: float = 0.0,
        action_loss_weight: float = 1.0,
        timestep_sampling: str = "independent",
        mask_type: str = "wam",
        action_mode: str = "offset",
        video_tubelet_size: int = 1,
        video_latent_patch_size: int = 1,
        use_driving_command: bool = True,
        use_ego_status: bool = True,
        normalize_ego_status: bool = True,
        ego_status_mean: tuple[float, ...] = DEFAULT_EGO_STATUS_MEAN,
        ego_status_std: tuple[float, ...] = DEFAULT_EGO_STATUS_STD,
        ego_status_clip: float | None = DEFAULT_EGO_STATUS_CLIP,
        ig_scale: float = 1.0,
        ig_t_min: float = 0.0,
        ig_t_max: float = 1.0,
    ):
        super().__init__()
        self.mot = mot
        self.action_encoder = action_encoder
        self.rae = rae
        self.fm_video = fm_video
        self.fm_action = fm_action
        self.num_hist_frames = num_hist_frames
        self.prediction = _normalize_prediction_type(prediction, "prediction type")
        self.video_prediction = _normalize_prediction_type(
            self.prediction if video_prediction is None else video_prediction,
            "video prediction type",
        )
        self.action_prediction = _normalize_prediction_type(
            self.prediction if action_prediction is None else action_prediction,
            "action prediction type",
        )
        self.repa_coeff = repa_coeff
        self.base_model_coeff = base_model_coeff
        self.action_loss_weight = action_loss_weight
        self.feature_only = bool(getattr(rae, "feature_only", False))
        self.representation_only = self.feature_only
        self.representation_name = str(
            getattr(rae, "representation_name", "video")
        )
        self.timestep_sampling = str(timestep_sampling).lower()
        if self.timestep_sampling not in _TIMESTEP_SAMPLING_TYPES:
            raise ValueError(f"Unknown timestep_sampling: {timestep_sampling}")
        self.mask_type = mask_type
        self.action_mode = action_mode
        self.video_tubelet_size = video_tubelet_size
        self.video_latent_patch_size = int(video_latent_patch_size)
        if self.video_latent_patch_size < 1:
            raise ValueError("video_latent_patch_size must be positive")
        if self.video_tubelet_size > 1 and self.video_latent_patch_size > 1:
            raise ValueError(
                "video_latent_patch_size > 1 is not supported with video tubelets"
            )
        if self.feature_only and self.video_tubelet_size != 1:
            raise ValueError(
                "Feature-only WAM currently requires video_tubelet_size=1"
            )
        codec_latent_dim = getattr(rae, "latent_dim", None)
        model_latent_dim = getattr(mot.video_expert, "latent_dim", None)
        effective_latent_dim = (
            codec_latent_dim * self.video_latent_patch_size ** 2
            if codec_latent_dim is not None
            else None
        )
        if (
            effective_latent_dim is not None
            and model_latent_dim is not None
            and effective_latent_dim != model_latent_dim
        ):
            raise ValueError(
                f"Codec latent_dim {codec_latent_dim} with latent patch size "
                f"{self.video_latent_patch_size} produces dimension "
                f"{effective_latent_dim}, but video expert expects {model_latent_dim}"
            )
        if (
            model_latent_dim is not None
            and fm_video.latent_dim != model_latent_dim
        ):
            raise ValueError(
                f"Video FlowMatcher latent_dim {fm_video.latent_dim} does not match "
                f"video expert latent_dim {model_latent_dim}"
            )
        self.ig_scale = ig_scale
        self.ig_t_min = ig_t_min
        self.ig_t_max = ig_t_max

        self.use_driving_command = use_driving_command
        self.use_ego_status = use_ego_status
        hidden_dim = action_encoder.hidden_dim
        if self.use_driving_command:
            self.command_encoder = CommandEncoder(hidden_dim=hidden_dim)
        else:
            self.command_encoder = None
        if self.use_ego_status:
            self.ego_status_encoder = EgoStatusEncoder(
                hidden_dim=hidden_dim,
                normalize=normalize_ego_status,
                mean=ego_status_mean,
                std=ego_status_std,
                clip=ego_status_clip,
            )
        else:
            self.ego_status_encoder = None

    # ------------------------------------------------------------------
    # Action normalization (Epona-style)
    # ------------------------------------------------------------------

    def _normalize_action(self, a: torch.Tensor) -> torch.Tensor:
        """Normalize raw (dx, dy, dyaw) following Epona normalize_traj."""
        ae = self.action_encoder
        out = a.clone()
        out[..., 0:1] = 2.0 * out[..., 0:1] / ae.pose_x_bound - 1.0
        out[..., 1:2] = out[..., 1:2] / ae.pose_y_bound
        out[..., 2:3] = out[..., 2:3] / ae.yaw_bound
        return out

    def _denormalize_action(self, a: torch.Tensor) -> torch.Tensor:
        """Denormalize back to real-world scale."""
        ae = self.action_encoder
        out = a.clone()
        out[..., 0:1] = (out[..., 0:1] + 1.0) * ae.pose_x_bound / 2.0
        out[..., 1:2] = out[..., 1:2] * ae.pose_y_bound
        out[..., 2:3] = out[..., 2:3] * ae.yaw_bound
        return out

    # ------------------------------------------------------------------
    # Ego-status / driving-command helpers
    # ------------------------------------------------------------------

    def _encode_cmd(self, driving_command: torch.Tensor | None):
        """Encode driving command, or return None."""
        if driving_command is None or not self.use_driving_command:
            return None
        return self.command_encoder(driving_command)

    def _encode_ego(self, ego_status: torch.Tensor | None):
        """Encode ego status, or return None."""
        if ego_status is None or not self.use_ego_status:
            return None
        return self.ego_status_encoder(ego_status)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sample_training_timesteps(
        self,
        batch_size: int,
        video_device: torch.device,
        action_device: torch.device,
        num_video_tokens: int,
        num_action_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_v_raw = self.fm_video._sample_t(batch_size, video_device)
        if self.timestep_sampling == "shared":
            t_a_raw = t_v_raw.to(action_device)
        else:
            t_a_raw = self.fm_action._sample_t(batch_size, action_device)

        t_v = shift_t(t_v_raw, self.fm_video._time_dist_shift(num_video_tokens))
        t_a = shift_t(t_a_raw, self.fm_action._time_dist_shift(num_action_tokens))
        return t_v, t_a

    def _encode_video(self, images: torch.Tensor) -> torch.Tensor:
        """Codec encode.

        DINOv3: ``[B*S, 3, H, W]`` (4D) → ``[B, S, N, C]``.
        V-JEPA 2.1: ``[B, S, 3, H, W]`` (5D) → ``[B, S_v, N, C]`` (tubelet).
        Feature-only codecs: ``[B*S, C, H, W]`` → ``[B, S, N, C]``.
        """
        if self.video_tubelet_size > 1:
            B, S, _, H, W = images.shape
            # Encode in RAE-native clips. Long-context codecs may explicitly
            # accept a shorter history-only clip during inference.
            clip = self.rae.num_frames
            allow_short_context = (
                S < clip and bool(getattr(self.rae, "supports_short_context", False))
            )
            assert S % clip == 0 or allow_short_context, \
                f"num frames {S} not divisible by rae.num_frames {clip}"
            with torch.no_grad():
                zs = [self.rae.encode(c) for c in torch.split(images, clip, dim=1)]
            z = torch.cat(zs, dim=2)  # [B, C, grid_t, gh, gw]
            C_lat, gt, gh, gw = z.shape[1], z.shape[2], z.shape[3], z.shape[4]
            N = gh * gw
            z_flat = z.flatten(2).transpose(1, 2)  # [B, gt*N, C]
            return z_flat.view(B, gt, N, C_lat), C_lat, N, gh, gw

        B_S, _, H, W = images.shape
        with torch.no_grad():
            z = self.rae.encode(images)  # [B*S, C, gh, gw]
        if self.video_latent_patch_size > 1:
            patch_size = self.video_latent_patch_size
            if z.shape[-2] % patch_size or z.shape[-1] % patch_size:
                raise ValueError(
                    f"Codec latent grid {tuple(z.shape[-2:])} must be divisible by "
                    f"video_latent_patch_size {patch_size}"
                )
            z = F.pixel_unshuffle(z, patch_size)
        C_lat, gh, gw = z.shape[1], z.shape[2], z.shape[3]
        N = gh * gw
        return z.flatten(2).transpose(1, 2), C_lat, N, gh, gw

    def _decode_video(self, z: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """Codec decode.

        DINOv3: ``[B*S, N, C]`` (3D, per-frame) → ``[B*S, 3, H, W]``.
        V-JEPA 2.1: ``[B, S_v, N, C]`` (4D, tubelet) → ``[B*S, 3, H, W]``.
        When ``S_v > rae.grid_t``, chunk along T and decode independently.
        """
        if self.feature_only:
            if self.video_tubelet_size != 1:
                raise RuntimeError(
                    "Feature-only decoding does not support video tubelets"
                )
            batch_size_frames, num_tokens, latent_dim = z.shape
            z_4d = z.transpose(1, 2).reshape(
                batch_size_frames, latent_dim, gh, gw
            )
            if self.video_latent_patch_size > 1:
                patch_size = self.video_latent_patch_size
                if latent_dim % (patch_size ** 2) != 0:
                    raise ValueError(
                        f"Patched latent channels {latent_dim} must be divisible "
                        f"by {patch_size ** 2}"
                    )
                z_4d = F.pixel_shuffle(z_4d, patch_size)
            decoded = self.rae.decode(z_4d)
            if decoded.ndim != 4 or decoded.shape[1] != self.rae.latent_dim:
                raise ValueError(
                    "Feature-only codec returned an invalid representation shape: "
                    f"{tuple(decoded.shape)}"
                )
            return decoded

        if self.video_tubelet_size > 1:
            B, S_v, N, C = z.shape
            z_5d = z.reshape(B, S_v, gh, gw, C).permute(0, 4, 1, 2, 3)

            rae_grid_t = self.rae.grid_t
            if S_v <= rae_grid_t:
                with torch.no_grad():
                    out = self.rae.decode(z_5d)
                return out.permute(0, 2, 1, 3, 4).reshape(-1, 3, *out.shape[3:])

            # Chunk into training-sized clips and decode independently
            assert S_v % rae_grid_t == 0, \
                f"Video temporal positions {S_v} not divisible by RAE grid_t {rae_grid_t}"

            chunks = torch.split(z_5d, rae_grid_t, dim=2)
            outputs = []
            for chunk in chunks:
                with torch.no_grad():
                    out = self.rae.decode(chunk)
                outputs.append(out)
            out = torch.cat(outputs, dim=2)  # [B, 3, total_frames, H, W]
            return out.permute(0, 2, 1, 3, 4).reshape(-1, 3, *out.shape[3:])

        B_S, N, C = z.shape
        z_4d = z.transpose(1, 2).reshape(B_S, C, gh, gw)
        if self.video_latent_patch_size > 1:
            patch_size = self.video_latent_patch_size
            if C % (patch_size ** 2) != 0:
                raise ValueError(
                    f"Patched latent channels {C} must be divisible by "
                    f"{patch_size ** 2}"
                )
            z_4d = F.pixel_shuffle(z_4d, patch_size)
        with torch.no_grad():
            return self.rae.decode(z_4d)

    def _apply_rope_to_action_qk(self, q, k, rope, seq_len):
        """Apply 1D RoPE to action Q/K tensors."""
        return rope(q, k, seq_len)

    # ------------------------------------------------------------------
    # Training loss
    # ------------------------------------------------------------------

    def training_loss(
        self, images: torch.Tensor, actions: torch.Tensor,
        z_clean: torch.Tensor | None = None,
        mask_type: str | None = None,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute video + action flow matching loss.

        Args:
            images: [B, S, 3, H, W] all frames
            actions: [B, S, 3] all action steps (raw dx,dy,dyaw)
            z_clean: [B, S_pred, N, C] REPA target (optional)
            mask_type: "wam" | "wam_joint" | "wam_idm"

        Returns:
            loss, dict of per-term losses
        """
        B, S, _, H, W = images.shape
        S_pred = S - self.num_hist_frames
        S_pred_v = S_pred // self.video_tubelet_size

        # Encode video
        if self.video_tubelet_size > 1:
            # V-JEPA 2.1: encode all frames jointly, get tubelet tokens
            z, C_lat, N, gh, gw = self._encode_video(images)  # [B, S_v, N, C]
        else:
            # DINOv3: encode per-frame
            z_flat, C_lat, N, gh, gw = self._encode_video(
                images.reshape(B * S, images.shape[2], H, W)
            )
            z = z_flat.reshape(B, S, N, C_lat)

        num_hist_v = self.num_hist_frames // self.video_tubelet_size
        z_hist = z[:, :num_hist_v]
        z_target = z[:, num_hist_v:]

        a_hist = actions[:, :self.num_hist_frames]
        a_target_raw = actions[:, self.num_hist_frames:]

        # Normalize actions (Epona-style) for consistent loss scale
        a_hist_norm = self._normalize_action(a_hist)
        a_target = self._normalize_action(a_target_raw)

        n_v = self.fm_video._get_num_noisy_tokens(S_pred_v, N)
        n_a = self.fm_action._get_num_noisy_tokens(S_pred, 1)
        t_v, t_a = self._sample_training_timesteps(
            B, z_target.device, actions.device, n_v, n_a
        )

        eps_v = torch.randn_like(z_target)
        t_v_s = t_v.view(B, 1, 1, 1)
        z_noisy = (1 - t_v_s) * z_target + t_v_s * eps_v

        eps_a = torch.randn_like(a_target)
        t_a_s = t_a.view(B, 1, 1)
        a_noisy = (1 - t_a_s) * a_target + t_a_s * eps_a

        # Encode full action sequence (hist + noisy) for consistent RoPE positions
        a_full_norm = torch.cat([a_hist_norm, a_noisy], dim=1)
        a_input = self.action_encoder(a_full_norm)  # [B, S, input_dim]

        # Build video input
        z_input = torch.cat([z_hist, z_noisy], dim=1)

        # MoT forward
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)
        video_out, action_out, video_out_base = self.mot(
            z_input, a_input, t_v, t_a, mask_type=mask_type or self.mask_type,
            cmd_emb=cmd_emb, ego_emb=ego_emb)

        # ---- Video loss (v-space, same as I2V) ----
        t_eps = 0.05
        t_clamp = t_v_s.clamp_min(t_eps)
        if self.video_prediction == "x":
            vt_v = (z_noisy - z_target) / t_clamp
            v_pred_v = (z_noisy - video_out) / t_clamp
        else:
            vt_v = eps_v - z_target
            v_pred_v = video_out

        loss_video = F.mse_loss(v_pred_v, vt_v)
        loss_dict = {
            "bev" if self.feature_only else "video": loss_video.detach()
        }

        # ---- Base model loss (IG, RAEv2 pattern) ----
        if video_out_base is not None and self.base_model_coeff > 0:
            if self.video_prediction == "x":
                v_pred_base = (z_noisy - video_out_base) / t_clamp
            else:
                v_pred_base = video_out_base
            loss_base = self.base_model_coeff * F.mse_loss(v_pred_base, vt_v)
            loss_video = loss_video + loss_base
            loss_dict["base"] = loss_base.detach()

        # ---- Action loss (v-space) ----
        if self.action_prediction == "x":
            vt_a = (a_noisy - a_target) / t_a_s.clamp_min(t_eps)
            v_pred_a = (a_noisy - action_out) / t_a_s.clamp_min(t_eps)
        else:
            vt_a = eps_a - a_target
            v_pred_a = action_out

        loss_action = F.mse_loss(v_pred_a, vt_a)
        loss_dict["action"] = loss_action.detach()

        loss = loss_video + self.action_loss_weight * loss_action
        loss_dict["total"] = loss.detach()
        return loss, loss_dict

    # ------------------------------------------------------------------
    # Forward (for DDP compatibility — delegates to training_loss)
    # ------------------------------------------------------------------

    def forward(
        self, images: torch.Tensor, actions: torch.Tensor,
        z_clean: torch.Tensor | None = None,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        return self.training_loss(
            images, actions, z_clean=z_clean,
            driving_command=driving_command, ego_status=ego_status,
        )

    # ------------------------------------------------------------------
    # Inference: action-only
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_action(
        self, hist_images: torch.Tensor, hist_actions: torch.Tensor,
        num_pred_steps: int, num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Action-only inference with video K/V cache.

        Args:
            hist_images: [B, num_hist, 3, H, W]
            hist_actions: [B, num_hist, 3]
            num_pred_steps: number of future action steps
            driving_command: optional [B, 4] one-hot
            ego_status: optional [B, 4] [vx, vy, ax, ay]

        Returns:
            denoised actions [B, num_pred_steps, 3]
        """
        B, S_hist, _, H, W = hist_images.shape
        device = hist_images.device
        S_hist_v = S_hist // self.video_tubelet_size

        # Encode condition tokens (constant across denoising steps)
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)

        # Encode history video
        if self.video_tubelet_size > 1:
            z, C_lat, N, gh, gw = self._encode_video(hist_images)
            z_hist = z[:, :S_hist_v]
        else:
            z_flat, C_lat, N, gh, gw = self._encode_video(
                hist_images.reshape(B * S_hist, hist_images.shape[2], H, W)
            )
            z_hist = z_flat.reshape(B, S_hist, N, C_lat)

        # Normalize and encode history actions
        hist_actions_norm = self._normalize_action(hist_actions)
        a_hist_enc = self.action_encoder(hist_actions_norm)

        # Prefill video cache
        t_zero = torch.zeros(B, device=device)
        kv_cache = self.mot.prefill_video_cache(z_hist, t_zero)

        # Sample noise in normalized space
        a_init = torch.randn(B, num_pred_steps, 3, device=device)

        # Get inference schedule
        ts = 1.0 - torch.linspace(0, 1, num_inference_steps, device=device)
        # Shift for action
        n_a = self.fm_action._get_num_noisy_tokens(num_pred_steps, 1)
        s_a = self.fm_action._time_dist_shift(n_a)
        ts_a = shift_t(ts, s_a)

        z = a_init
        for i in range(num_inference_steps - 1):
            t_curr = ts_a[i]
            t_next = ts_a[i + 1]
            dt = t_next - t_curr

            a_full_norm = torch.cat([hist_actions_norm, z], dim=1)
            a_full_enc = self.action_encoder(a_full_norm)
            t_batch = torch.full((B,), t_curr, device=device)

            _, action_out, _ = self.mot(z_hist, a_full_enc, t_zero, t_batch, mask_type=self.mask_type,
                                      cmd_emb=cmd_emb, ego_emb=ego_emb)
            z_pred = action_out

            if self.action_prediction == "x":
                v = (z - z_pred) / t_curr.clamp(min=0.05)
            else:
                v = z_pred
            z = z + dt * v

        return self._denormalize_action(z)

    # ------------------------------------------------------------------
    # Inference: joint
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_joint(
        self, hist_images: torch.Tensor, hist_actions: torch.Tensor,
        num_pred_frames: int, num_pred_steps: int,
        num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
        decode_video: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Joint video + action denoising.

        Args:
            decode_video: Decode sampled video latents when ``True``. Set to
                ``False`` for action evaluation that still requires joint
                video/action denoising but does not consume generated images.

        Returns:
            RGB codecs return generated images and actions. Feature-only codecs
            return future representation maps ``[B, S_pred, C, H, W]`` and
            actions ``[B, S_pred, 3]``. When ``decode_video=False``, the first
            return value is ``None``.
        """
        B, S_hist, _, H, W = hist_images.shape
        device = hist_images.device
        S_hist_v = S_hist // self.video_tubelet_size
        num_pred_frames_v = num_pred_frames // self.video_tubelet_size

        # Encode condition tokens (constant across denoising steps)
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)

        # Normalize and encode history actions
        hist_actions_norm = self._normalize_action(hist_actions)

        # Encode history
        if self.video_tubelet_size > 1:
            z, C_lat, N, gh, gw = self._encode_video(hist_images)
            z_hist = z[:, :S_hist_v]
        else:
            z_flat, C_lat, N, gh, gw = self._encode_video(
                hist_images.reshape(B * S_hist, hist_images.shape[2], H, W)
            )
            z_hist = z_flat.reshape(B, S_hist, N, C_lat)

        # Init noise in normalized space (tubelet-aware for V-JEPA 2.1)
        z_init = torch.randn(B, num_pred_frames_v, N, C_lat, device=device)
        a_init = torch.randn(B, num_pred_steps, 3, device=device)

        # Inference schedules (video uses tubelet-aware frame count)
        ts = 1.0 - torch.linspace(0, 1, num_inference_steps, device=device)
        n_v = self.fm_video._get_num_noisy_tokens(num_pred_frames_v, N)
        s_v = self.fm_video._time_dist_shift(n_v)
        ts_v = shift_t(ts, s_v)
        n_a = self.fm_action._get_num_noisy_tokens(num_pred_steps, 1)
        s_a = self.fm_action._time_dist_shift(n_a)
        ts_a = shift_t(ts, s_a)

        z, a = z_init, a_init
        for i in range(num_inference_steps - 1):
            t_v_curr = ts_v[i]
            t_a_curr = ts_a[i]
            t_v_next = ts_v[i + 1]
            t_a_next = ts_a[i + 1]
            dt_v = t_v_next - t_v_curr
            dt_a = t_a_next - t_a_curr

            z_full = torch.cat([z_hist, z], dim=1)
            a_full_norm = torch.cat([hist_actions_norm, a], dim=1)
            a_full_enc = self.action_encoder(a_full_norm)
            t_v_batch = torch.full((B,), t_v_curr, device=device)
            t_a_batch = torch.full((B,), t_a_curr, device=device)

            video_out, action_out, video_out_base = self.mot(
                z_full, a_full_enc, t_v_batch, t_a_batch, mask_type=self.mask_type,
                cmd_emb=cmd_emb, ego_emb=ego_emb)

            # Internal Guidance: blend base and full predictions
            if video_out_base is not None and self.ig_scale != 1.0:
                t_where = (t_v_curr >= self.ig_t_min) & (t_v_curr <= self.ig_t_max)
                if isinstance(t_where, torch.Tensor):
                    t_where = t_where.item()
                if t_where:
                    video_out = video_out_base + self.ig_scale * (video_out - video_out_base)

            if self.video_prediction == "x":
                v_v = (z - video_out) / t_v_curr # .clamp(min=0.05)
            else:
                v_v = video_out
            if self.action_prediction == "x":
                v_a = (a - action_out) / t_a_curr # .clamp(min=0.05)
            else:
                v_a = action_out

            z = z + dt_v * v_v
            a = a + dt_a * v_a

        actions = self._denormalize_action(a)
        if not decode_video:
            return None, actions

        if self.feature_only:
            future_features = self._decode_video(
                z.reshape(B * num_pred_frames_v, N, C_lat),
                gh,
                gw,
            )
            feature_height, feature_width = future_features.shape[-2:]
            future_features = future_features.reshape(
                B,
                num_pred_frames_v,
                future_features.shape[1],
                feature_height,
                feature_width,
            )
            return future_features, actions

        # Decode video (history + prediction)
        z_all = torch.cat([z_hist, z], dim=1)  # [B, S_all, N, C] or [B, S_all_v, N, C]
        if self.video_tubelet_size > 1:
            images_all = self._decode_video(z_all, gh, gw)  # [B*(S_all), 3, H, W]
        else:
            z_all_flat = z_all.reshape(B * (S_hist + num_pred_frames), N, C_lat)
            images_all = self._decode_video(z_all_flat, gh, gw)
        _, _, H_out, W_out = images_all.shape
        if (H_out, W_out) != (H, W):
            images_all = F.interpolate(images_all, size=(H, W), mode='bicubic', align_corners=False)
        images_all = images_all.reshape(B, S_hist + num_pred_frames, 3, H, W)

        return images_all, actions



    # ------------------------------------------------------------------
    # Inference: video-only
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer_video(
        self, hist_images: torch.Tensor, hist_actions: torch.Tensor,
        num_pred_frames: int, num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Video-only inference (action side given but not denoised)."""
        B, S_hist, _, H, W = hist_images.shape
        device = hist_images.device
        S_hist_v = S_hist // self.video_tubelet_size
        num_pred_frames_v = num_pred_frames // self.video_tubelet_size

        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)

        if self.video_tubelet_size > 1:
            z, C_lat, N, gh, gw = self._encode_video(hist_images)
            z_hist = z[:, :S_hist_v]
        else:
            z_flat, C_lat, N, gh, gw = self._encode_video(
                hist_images.reshape(B * S_hist, hist_images.shape[2], H, W)
            )
            z_hist = z_flat.reshape(B, S_hist, N, C_lat)

        z_init = torch.randn(B, num_pred_frames_v, N, C_lat, device=device)
        a_dummy = torch.randn(B, num_pred_frames, 3, device=device)
        hist_actions_norm = self._normalize_action(hist_actions)
        a_full_enc = self.action_encoder(torch.cat([hist_actions_norm, a_dummy], dim=1))

        ts = 1.0 - torch.linspace(0, 1, num_inference_steps, device=device)
        n_v = self.fm_video._get_num_noisy_tokens(num_pred_frames_v, N)
        s_v = self.fm_video._time_dist_shift(n_v)
        ts_v = shift_t(ts, s_v)

        z = z_init
        for i in range(num_inference_steps - 1):
            t_curr = ts_v[i]
            t_next = ts_v[i + 1]
            dt = t_next - t_curr

            z_full = torch.cat([z_hist, z], dim=1)
            t_batch = torch.full((B,), t_curr, device=device)

            video_out, _, video_out_base = self.mot(
                z_full, a_full_enc, t_batch, t_batch, mask_type=self.mask_type,
                cmd_emb=cmd_emb, ego_emb=ego_emb)

            if video_out_base is not None and self.ig_scale != 1.0:
                t_where = (t_curr >= self.ig_t_min) & (t_curr <= self.ig_t_max)
                if isinstance(t_where, torch.Tensor):
                    t_where = t_where.item()
                if t_where:
                    video_out = video_out_base + self.ig_scale * (video_out - video_out_base)

            if self.video_prediction == "x":
                v = (z - video_out) / t_curr.clamp(min=0.05)
            else:
                v = video_out
            z = z + dt * v

        if self.feature_only:
            future_features = self._decode_video(
                z.reshape(B * num_pred_frames_v, N, C_lat),
                gh,
                gw,
            )
            feature_height, feature_width = future_features.shape[-2:]
            return future_features.reshape(
                B,
                num_pred_frames_v,
                future_features.shape[1],
                feature_height,
                feature_width,
            )

        z_all = torch.cat([z_hist, z], dim=1)
        if self.video_tubelet_size > 1:
            images_out = self._decode_video(z_all, gh, gw)
        else:
            z_all_flat = z_all.reshape(B * (S_hist + num_pred_frames), N, C_lat)
            images_out = self._decode_video(z_all_flat, gh, gw)
        _, _, H_out, W_out = images_out.shape
        if (H_out, W_out) != (H, W):
            images_out = F.interpolate(images_out, size=(H, W), mode='bicubic', align_corners=False)
        images_out = images_out.reshape(B, S_hist + num_pred_frames, 3, H, W)
        return images_out[:, S_hist:]
