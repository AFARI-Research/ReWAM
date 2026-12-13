"""Execute-then-imagine with cached actions and differentiable action sampling."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .mot_action_first import ACTION_FIRST_MASK_TYPE, MoTDDTActionFirst
from .sampling import shift_t
from .wam import WAM


class WAMETICache(WAM):
    """Train video on sampled clean actions and plan from history at inference."""

    inference_mode = "eti_cache"

    def __init__(self, *args, action_sampling_steps: int, **kwargs):
        kwargs["mask_type"] = ACTION_FIRST_MASK_TYPE
        super().__init__(*args, **kwargs)
        if not isinstance(self.mot, MoTDDTActionFirst):
            raise TypeError("WAMETICache requires MoTDDTActionFirst")
        self.action_sampling_steps = int(action_sampling_steps)
        if self.action_sampling_steps < 2:
            raise ValueError("action_sampling_steps must be at least 2")

    def _encode_history_video(self, hist_images: torch.Tensor):
        batch_size, num_hist_frames, _, height, width = hist_images.shape
        if num_hist_frames != self.num_hist_frames:
            raise ValueError(
                f"Expected {self.num_hist_frames} history frames, got {num_hist_frames}"
            )
        if num_hist_frames % self.video_tubelet_size:
            raise ValueError("History frames must be divisible by video_tubelet_size")

        num_hist_video_frames = num_hist_frames // self.video_tubelet_size
        if self.video_tubelet_size > 1:
            z_hist, latent_dim, num_tokens, grid_h, grid_w = self._encode_video(
                hist_images
            )
            z_hist = z_hist[:, :num_hist_video_frames]
        else:
            z_flat, latent_dim, num_tokens, grid_h, grid_w = self._encode_video(
                hist_images.reshape(
                    batch_size * num_hist_frames, hist_images.shape[2], height, width
                )
            )
            z_hist = z_flat.reshape(
                batch_size, num_hist_frames, num_tokens, latent_dim
            )
        return z_hist, latent_dim, num_tokens, grid_h, grid_w

    def _decode_all_video_latents(
        self,
        z_all: torch.Tensor,
        num_output_frames: int,
        grid_h: int,
        grid_w: int,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        batch_size, _, num_tokens, latent_dim = z_all.shape
        if self.video_tubelet_size > 1:
            images = self._decode_video(z_all, grid_h, grid_w)
        else:
            images = self._decode_video(
                z_all.reshape(
                    batch_size * num_output_frames, num_tokens, latent_dim
                ),
                grid_h,
                grid_w,
            )
        if images.shape[-2:] != output_size:
            images = F.interpolate(
                images,
                size=output_size,
                mode="bicubic",
                align_corners=False,
            )
        return images.reshape(batch_size, num_output_frames, 3, *output_size)

    def _sample_action(
        self,
        hist_actions_norm: torch.Tensor,
        num_pred_steps: int,
        num_inference_steps: int,
        predict_action: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if num_inference_steps < 2:
            raise ValueError("num_inference_steps must be at least 2")
        batch_size = hist_actions_norm.shape[0]
        device = hist_actions_norm.device
        action = torch.randn(
            batch_size,
            num_pred_steps,
            self.action_encoder.action_dim,
            device=device,
            dtype=hist_actions_norm.dtype,
        )
        timesteps = 1.0 - torch.linspace(
            0,
            1,
            num_inference_steps,
            device=device,
        )
        num_noisy_tokens = self.fm_action._get_num_noisy_tokens(
            num_pred_steps,
            1,
        )
        timesteps = shift_t(
            timesteps,
            self.fm_action._time_dist_shift(num_noisy_tokens),
        )

        for index in range(num_inference_steps - 1):
            t_current = timesteps[index]
            t_next = timesteps[index + 1]
            action_input = self.action_encoder(
                torch.cat([hist_actions_norm, action], dim=1)
            )
            t_action = torch.full((batch_size,), t_current, device=device)
            action_out = predict_action(action_input, t_action)
            if self.action_prediction == "x":
                velocity = (action - action_out) / t_current
            else:
                velocity = action_out
            action = action + (t_next - t_current) * velocity
        return action

    def _differentiable_action_rollout(
        self, z_hist, hist_actions_norm, num_pred_steps, cmd_emb, ego_emb,
    ):
        t_video_zero = torch.zeros(z_hist.shape[0], device=z_hist.device)

        def predict_action(action_input, t_action):
            _, action_out, _ = self.mot(
                z_hist,
                action_input,
                t_video_zero,
                t_action,
                mask_type=self.mask_type,
                cmd_emb=cmd_emb,
                ego_emb=ego_emb,
            )
            return action_out

        return self._sample_action(
            hist_actions_norm, num_pred_steps, self.action_sampling_steps, predict_action,
        )

    def training_loss(
        self,
        images: torch.Tensor,
        actions: torch.Tensor,
        z_clean: torch.Tensor | None = None,
        mask_type: str | None = None,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        del z_clean
        if mask_type is not None and mask_type != self.mask_type:
            raise ValueError(
                f"WAMETICache requires mask_type={self.mask_type}"
            )

        batch_size, num_frames, _, height, width = images.shape
        num_pred_frames = num_frames - self.num_hist_frames
        if num_pred_frames <= 0:
            raise ValueError("ETI-cache training requires future frames")
        if num_pred_frames % self.video_tubelet_size:
            raise ValueError("Future frames must be divisible by video_tubelet_size")

        if self.video_tubelet_size > 1:
            z, latent_dim, num_video_tokens, _, _ = self._encode_video(images)
        else:
            z_flat, latent_dim, num_video_tokens, _, _ = self._encode_video(
                images.reshape(batch_size * num_frames, 3, height, width)
            )
            z = z_flat.reshape(
                batch_size,
                num_frames,
                num_video_tokens,
                latent_dim,
            )

        num_hist_video_frames = self.num_hist_frames // self.video_tubelet_size
        num_pred_video_frames = num_pred_frames // self.video_tubelet_size
        z_hist = z[:, :num_hist_video_frames]
        z_target = z[:, num_hist_video_frames:]

        hist_actions_norm = self._normalize_action(
            actions[:, :self.num_hist_frames]
        )
        action_target = self._normalize_action(
            actions[:, self.num_hist_frames:]
        )
        num_pred_steps = action_target.shape[1]
        if num_pred_steps <= 0:
            raise ValueError("ETI-cache training requires future actions")

        num_video_noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video_frames,
            num_video_tokens,
        )
        num_action_noisy_tokens = self.fm_action._get_num_noisy_tokens(
            num_pred_steps,
            1,
        )
        t_video, t_action = self._sample_training_timesteps(
            batch_size,
            z_target.device,
            action_target.device,
            num_video_noisy_tokens,
            num_action_noisy_tokens,
        )
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)
        t_video_zero = torch.zeros(batch_size, device=z_hist.device)

        action_noise = torch.randn_like(action_target)
        t_action_view = t_action.view(batch_size, 1, 1)
        action_noisy = (
            (1 - t_action_view) * action_target
            + t_action_view * action_noise
        )
        action_fm_input = self.action_encoder(
            torch.cat([hist_actions_norm, action_noisy], dim=1)
        )
        _, action_out, _ = self.mot(
            z_hist,
            action_fm_input,
            t_video_zero,
            t_action,
            mask_type=self.mask_type,
            cmd_emb=cmd_emb,
            ego_emb=ego_emb,
        )

        t_eps = 0.05
        if self.action_prediction == "x":
            action_t_clamped = t_action_view.clamp_min(t_eps)
            target_velocity_action = (
                action_noisy - action_target
            ) / action_t_clamped
            pred_velocity_action = (
                action_noisy - action_out
            ) / action_t_clamped
        else:
            target_velocity_action = action_noise - action_target
            pred_velocity_action = action_out
        loss_action = F.mse_loss(
            pred_velocity_action,
            target_velocity_action,
        )

        predicted_action = self._differentiable_action_rollout(
            z_hist,
            hist_actions_norm,
            num_pred_steps,
            cmd_emb,
            ego_emb,
        )
        action_condition_input = self.action_encoder(
            torch.cat([hist_actions_norm, predicted_action], dim=1)
        )

        video_noise = torch.randn_like(z_target)
        t_video_view = t_video.view(batch_size, 1, 1, 1)
        z_noisy = (
            (1 - t_video_view) * z_target
            + t_video_view * video_noise
        )
        video_out, _, video_out_base = self.mot(
            torch.cat([z_hist, z_noisy], dim=1),
            action_condition_input,
            t_video,
            torch.zeros_like(t_action),
            mask_type=self.mask_type,
            cmd_emb=cmd_emb,
            ego_emb=ego_emb,
        )

        video_t_clamped = t_video_view.clamp_min(t_eps)
        if self.video_prediction == "x":
            target_velocity_video = (
                z_noisy - z_target
            ) / video_t_clamped
            pred_velocity_video = (
                z_noisy - video_out
            ) / video_t_clamped
        else:
            target_velocity_video = video_noise - z_target
            pred_velocity_video = video_out
        loss_video = F.mse_loss(
            pred_velocity_video,
            target_velocity_video,
        )
        loss_dict = {
            "video": loss_video.detach(),
            "action": loss_action.detach(),
            "action_condition_mse": F.mse_loss(
                predicted_action.detach(),
                action_target.detach(),
            ),
        }

        if video_out_base is not None and self.base_model_coeff > 0:
            if self.video_prediction == "x":
                pred_velocity_base = (
                    z_noisy - video_out_base
                ) / video_t_clamped
            else:
                pred_velocity_base = video_out_base
            loss_base = self.base_model_coeff * F.mse_loss(
                pred_velocity_base,
                target_velocity_video,
            )
            loss_video = loss_video + loss_base
            loss_dict["base"] = loss_base.detach()

        loss = loss_video + self.action_loss_weight * loss_action
        loss_dict["total"] = loss.detach()
        return loss, loss_dict

    def _sample_cached_action(
        self, z_hist, hist_actions_norm, num_pred_steps, num_inference_steps, cmd_emb, ego_emb,
    ):
        history_cache = self.mot.prefill_history_cache(
            z_hist, self.action_encoder(hist_actions_norm), cmd_emb=cmd_emb, ego_emb=ego_emb,
        )

        def predict_action(action_input, t_action):
            return self.mot.forward_action_with_history_cache(
                action_input[:, self.num_hist_frames:], t_action, history_cache,
            )

        return self._sample_action(
            hist_actions_norm, num_pred_steps, num_inference_steps, predict_action,
        )

    @torch.no_grad()
    def infer_action(
        self,
        hist_images: torch.Tensor,
        hist_actions: torch.Tensor,
        num_pred_steps: int,
        num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_hist, *_ = self._encode_history_video(hist_images)
        action = self._sample_cached_action(
            z_hist, self._normalize_action(hist_actions), num_pred_steps,
            num_inference_steps, self._encode_cmd(driving_command), self._encode_ego(ego_status),
        )
        return self._denormalize_action(action)

    @torch.no_grad()
    def infer_joint(
        self,
        hist_images: torch.Tensor,
        hist_actions: torch.Tensor,
        num_pred_frames: int,
        num_pred_steps: int,
        num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
        decode_video: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if not decode_video:
            return None, self.infer_action(
                hist_images, hist_actions, num_pred_steps, num_inference_steps,
                driving_command, ego_status,
            )
        if num_pred_frames % self.video_tubelet_size:
            raise ValueError("Prediction frames must be divisible by video_tubelet_size")

        batch_size, num_hist_frames, _, height, width = hist_images.shape
        device = hist_images.device
        z_hist, latent_dim, num_video_tokens, grid_h, grid_w = self._encode_history_video(
            hist_images
        )
        hist_actions_norm = self._normalize_action(hist_actions)
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)
        action_norm = self._sample_cached_action(
            z_hist, hist_actions_norm, num_pred_steps, num_inference_steps, cmd_emb, ego_emb,
        )
        predicted_actions = self._denormalize_action(action_norm)
        action_condition_input = self.action_encoder(
            torch.cat([hist_actions_norm, self._normalize_action(predicted_actions)], dim=1)
        )
        action_cache = self.mot.build_clean_action_cache(
            z_hist,
            action_condition_input,
            torch.zeros(batch_size, device=device),
            cmd_emb=cmd_emb,
            ego_emb=ego_emb,
        )

        num_pred_video_frames = num_pred_frames // self.video_tubelet_size
        z_future = torch.randn(
            batch_size,
            num_pred_video_frames,
            num_video_tokens,
            latent_dim,
            device=device,
            dtype=z_hist.dtype,
        )
        timesteps = 1.0 - torch.linspace(
            0,
            1,
            num_inference_steps,
            device=device,
        )
        num_noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video_frames,
            num_video_tokens,
        )
        timesteps = shift_t(
            timesteps,
            self.fm_video._time_dist_shift(num_noisy_tokens),
        )

        for index in range(num_inference_steps - 1):
            t_current = timesteps[index]
            t_next = timesteps[index + 1]
            t_video = torch.full((batch_size,), t_current, device=device)
            video_out, video_out_base = self.mot.forward_video_with_action_cache(
                z_future,
                t_video,
                action_cache,
            )
            if video_out_base is not None and self.ig_scale != 1.0:
                if bool(self.ig_t_min <= t_current <= self.ig_t_max):
                    video_out = video_out_base + self.ig_scale * (
                        video_out - video_out_base
                    )
            if self.video_prediction == "x":
                velocity = (z_future - video_out) / t_current
            else:
                velocity = video_out
            z_future = z_future + (t_next - t_current) * velocity

        z_all = torch.cat([z_hist, z_future], dim=1)
        images = self._decode_all_video_latents(
            z_all,
            num_hist_frames + num_pred_frames,
            grid_h,
            grid_w,
            (height, width),
        )
        return images, predicted_actions

    @torch.no_grad()
    def infer_video(
        self,
        hist_images: torch.Tensor,
        hist_actions: torch.Tensor,
        num_pred_frames: int,
        num_inference_steps: int = 50,
        driving_command: torch.Tensor | None = None,
        ego_status: torch.Tensor | None = None,
    ) -> torch.Tensor:
        images, _ = self.infer_joint(
            hist_images, hist_actions, num_pred_frames, num_pred_frames,
            num_inference_steps, driving_command, ego_status,
        )
        return images[:, hist_images.shape[1]:]
