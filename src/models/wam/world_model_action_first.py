"""Action-conditioned world model aligned with action-first WAM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mot_action_first import ACTION_FIRST_MASK_TYPE, MoTDDTActionFirst
from .sampling import shift_t
from .wam import WAM
from .world_model import WorldModel


class ActionFirstWorldModel(WorldModel):
    """Generate future video from history and a clean future action plan."""

    requires_future_actions = True

    def __init__(self, *args, **kwargs):
        kwargs["mask_type"] = ACTION_FIRST_MASK_TYPE
        kwargs.setdefault("ig_scale", 1.78)
        kwargs.setdefault("ig_t_min", 0.1)
        WAM.__init__(self, *args, **kwargs)
        if not isinstance(self.mot, MoTDDTActionFirst):
            raise TypeError("ActionFirstWorldModel requires MoTDDTActionFirst")
        if self.num_hist_frames % self.video_tubelet_size:
            raise ValueError("num_hist_frames must be divisible by video_tubelet_size")
        if self.mot.num_hist_frames != self.num_hist_frames:
            raise ValueError("WM and MoT num_hist_frames must match")
        if self.mot.action_expert.num_hist_steps != self.num_hist_frames:
            raise ValueError("WM and action expert history lengths must match")
        self._freeze_unused_action_prediction_modules()

    def _freeze_unused_action_prediction_modules(self) -> None:
        """Freeze action outputs that cannot affect the video prediction."""
        action_expert = self.mot.action_expert
        if hasattr(action_expert, "dec_blocks"):
            last_block = action_expert.dec_blocks[-1]
        elif hasattr(action_expert, "blocks"):
            last_block = action_expert.blocks[-1]
        else:
            raise TypeError(
                "Unsupported action-first WM action expert: "
                f"{type(action_expert).__name__}"
            )
        for module in (
            action_expert.final_layer,
            last_block.attn.q,
            last_block.attn.q_norm,
            last_block.attn.o,
            last_block.norm2,
            last_block.mlp,
        ):
            module.requires_grad_(False)

    def _encode_action_condition(
        self,
        condition_actions: torch.Tensor,
        num_pred_frames: int,
    ) -> torch.Tensor:
        expected_steps = self.num_hist_frames + num_pred_frames
        if condition_actions.shape[1] != expected_steps:
            raise ValueError(
                "Action-first WM expects history and clean future actions: "
                f"expected {expected_steps} steps, got {condition_actions.shape[1]}"
            )
        return self.action_encoder(self._normalize_action(condition_actions))

    def training_loss_from_latents(
        self,
        z_hist: torch.Tensor,
        z_target: torch.Tensor,
        hist_actions: torch.Tensor,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        expected_hist_video = self.num_hist_frames // self.video_tubelet_size
        if z_hist.shape[1] != expected_hist_video:
            raise ValueError(
                f"Expected {expected_hist_video} history video positions, "
                f"got {z_hist.shape[1]}"
            )
        batch_size, num_pred_video, num_tokens, _ = z_target.shape
        num_pred_frames = num_pred_video * self.video_tubelet_size
        action_condition = self._encode_action_condition(
            hist_actions,
            num_pred_frames,
        )

        num_noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video,
            num_tokens,
        )
        t_video = self.fm_video._sample_t(batch_size, z_target.device)
        t_video = shift_t(
            t_video,
            self.fm_video._time_dist_shift(num_noisy_tokens),
        )
        t_video_scaled = t_video.view(batch_size, 1, 1, 1)
        noise = torch.randn_like(z_target)
        z_noisy = (1 - t_video_scaled) * z_target + t_video_scaled * noise

        video_out, _, video_out_base = self.mot(
            torch.cat([z_hist, z_noisy], dim=1),
            action_condition,
            t_video,
            torch.zeros_like(t_video),
            mask_type=self.mask_type,
            cmd_emb=self._encode_cmd(driving_command),
            ego_emb=self._encode_ego(ego_status),
        )

        t_clamp = t_video_scaled.clamp_min(0.05)
        if self.video_prediction == "x":
            target_velocity = (z_noisy - z_target) / t_clamp
            pred_velocity = (z_noisy - video_out) / t_clamp
            clean_prediction = video_out
        else:
            target_velocity = noise - z_target
            pred_velocity = video_out
            clean_prediction = z_noisy - t_video_scaled * video_out
        loss_video = F.mse_loss(pred_velocity, target_velocity)
        loss_dict = {"video": loss_video.detach()}

        loss = loss_video
        if video_out_base is not None and self.base_model_coeff > 0:
            if self.video_prediction == "x":
                base_velocity = (z_noisy - video_out_base) / t_clamp
            else:
                base_velocity = video_out_base
            loss_base = self.base_model_coeff * F.mse_loss(
                base_velocity,
                target_velocity,
            )
            loss = loss + loss_base
            loss_dict["base"] = loss_base.detach()
        loss_dict["total"] = loss.detach()
        return loss, loss_dict, clean_prediction

    def training_loss(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        z_clean: torch.Tensor | None = None,
        mask_type: str | None = None,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        del z_clean
        if mask_type is not None and mask_type != self.mask_type:
            raise ValueError(
                f"ActionFirstWorldModel requires mask_type={self.mask_type}"
            )
        z, _ = self.encode_video_sequence(images)
        num_hist_video = self.num_hist_frames // self.video_tubelet_size
        num_pred_video = z.shape[1] - num_hist_video
        num_condition_actions = (
            self.num_hist_frames + num_pred_video * self.video_tubelet_size
        )
        return self.training_loss_from_latents(
            z[:, :num_hist_video],
            z[:, num_hist_video:],
            actions[:, :num_condition_actions],
            driving_command=driving_command,
            ego_status=ego_status,
        )

    def forward(
        self,
        images: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        z_hist: torch.Tensor | None = None,
        z_target: torch.Tensor | None = None,
        hist_actions: torch.Tensor | None = None,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ):
        if z_hist is not None:
            if z_target is None or hist_actions is None:
                raise ValueError("z_target and condition actions are required with z_hist")
            return self.training_loss_from_latents(
                z_hist,
                z_target,
                hist_actions,
                driving_command=driving_command,
                ego_status=ego_status,
            )
        if images is None or actions is None:
            raise ValueError("images and actions are required for image-space training")
        return self.training_loss(
            images,
            actions,
            driving_command=driving_command,
            ego_status=ego_status,
        )

    @torch.no_grad()
    def infer_video_latents(
        self,
        z_hist: torch.Tensor,
        hist_actions: torch.Tensor,
        num_pred_frames: int,
        num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if num_inference_steps < 2:
            raise ValueError("num_inference_steps must be at least 2")
        if num_pred_frames % self.video_tubelet_size:
            raise ValueError("num_pred_frames must be divisible by video_tubelet_size")
        batch_size, _, num_tokens, latent_dim = z_hist.shape
        expected_hist_video = self.num_hist_frames // self.video_tubelet_size
        if z_hist.shape[1] != expected_hist_video:
            raise ValueError(
                f"Expected {expected_hist_video} history video positions, "
                f"got {z_hist.shape[1]}"
            )
        action_condition = self._encode_action_condition(
            hist_actions,
            num_pred_frames,
        )
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)

        num_pred_video = num_pred_frames // self.video_tubelet_size
        z = torch.randn(
            batch_size,
            num_pred_video,
            num_tokens,
            latent_dim,
            device=z_hist.device,
            dtype=z_hist.dtype,
        )
        times = 1.0 - torch.linspace(
            0,
            1,
            num_inference_steps,
            device=z_hist.device,
        )
        noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video,
            num_tokens,
        )
        times = shift_t(times, self.fm_video._time_dist_shift(noisy_tokens))
        for index in range(num_inference_steps - 1):
            time = times[index]
            next_time = times[index + 1]
            time_batch = torch.full(
                (batch_size,),
                time,
                device=z_hist.device,
                dtype=times.dtype,
            )
            video_out, _, video_out_base = self.mot(
                torch.cat([z_hist, z], dim=1),
                action_condition,
                time_batch,
                torch.zeros_like(time_batch),
                mask_type=self.mask_type,
                cmd_emb=cmd_emb,
                ego_emb=ego_emb,
            )
            if video_out_base is not None and self.ig_scale != 1.0:
                if self.ig_t_min <= float(time) <= self.ig_t_max:
                    video_out = video_out_base + self.ig_scale * (
                        video_out - video_out_base
                    )
            if self.video_prediction == "x":
                velocity = (z - video_out) / time.clamp_min(0.05)
            else:
                velocity = video_out
            z = z + (next_time - time) * velocity
        return z
