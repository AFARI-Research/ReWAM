"""RAE-based video world model built from the joint WAM modules."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .sampling import shift_t
from .wam import WAM


def build_rollout_conditions(
    actions: torch.Tensor,
    driving_commands: torch.Tensor,
    ego_statuses: torch.Tensor,
    num_hist_frames: int,
    num_pred_frames: int,
    num_rollouts: int,
    action_mode: str,
    include_future_actions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create GT condition windows for autoregressive rollout chunks.

    The default returns history-only action windows for the original WM.
    Action-first WM requests a history+future window, with both parts expressed
    relative to the last history frame in trajectory mode.
    """
    required = num_hist_frames + num_pred_frames * num_rollouts
    if actions.shape[1] < required:
        raise ValueError(f"Need at least {required} action steps, got {actions.shape[1]}")
    if driving_commands.shape[1] < required or ego_statuses.shape[1] < required:
        raise ValueError("Full command and ego-status sequences are required for rollout")

    action_windows = []
    commands = []
    statuses = []
    for rollout_idx in range(num_rollouts):
        start = rollout_idx * num_pred_frames
        window_size = num_hist_frames + (
            num_pred_frames if include_future_actions else 0
        )
        window = actions[:, start:start + window_size].clone()
        if action_mode == "trajectory":
            reference = window[:, num_hist_frames - 1]
            delta_xy = window[..., :2] - reference[:, None, :2]
            cos_yaw = torch.cos(reference[:, 2])[:, None]
            sin_yaw = torch.sin(reference[:, 2])[:, None]
            x = cos_yaw * delta_xy[..., 0] + sin_yaw * delta_xy[..., 1]
            y = -sin_yaw * delta_xy[..., 0] + cos_yaw * delta_xy[..., 1]
            yaw = window[..., 2] - reference[:, None, 2]
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            window = torch.stack([x, y, yaw], dim=-1)
        elif action_mode == "offset":
            window[:, 0] = 0
        else:
            raise ValueError(f"Unknown action_mode: {action_mode}")
        condition_idx = start + num_hist_frames - 1
        action_windows.append(window)
        commands.append(driving_commands[:, condition_idx])
        statuses.append(ego_statuses[:, condition_idx])

    return (
        torch.stack(action_windows, dim=1),
        torch.stack(commands, dim=1),
        torch.stack(statuses, dim=1),
    )


class WorldModel(WAM):
    """Video-only WM whose state-dict layout matches the corresponding WAM."""

    requires_future_actions = False

    def __init__(self, *args, **kwargs):
        kwargs["mask_type"] = "wm"
        kwargs.setdefault("ig_scale", 1.78)
        kwargs.setdefault("ig_t_min", 0.1)
        super().__init__(*args, **kwargs)
        if self.num_hist_frames % self.video_tubelet_size:
            raise ValueError("num_hist_frames must be divisible by video_tubelet_size")
        if self.mot.num_hist_frames != self.num_hist_frames:
            raise ValueError("WM and MoT num_hist_frames must match")
        if self.mot.action_expert.num_hist_steps != self.num_hist_frames:
            raise ValueError("WM and action expert history lengths must match")
        self._freeze_unused_action_prediction_modules()

    def _freeze_unused_action_prediction_modules(self) -> None:
        action_expert = self.mot.action_expert
        if hasattr(action_expert, "enc_blocks"):
            last_encoder_block = action_expert.enc_blocks[-1]
            for module in (
                action_expert.x_embedder,
                action_expert.s_projector,
                action_expert.dec_blocks,
                action_expert.final_layer,
                last_encoder_block.norm2,
                last_encoder_block.attn.o,
                last_encoder_block.mlp,
            ):
                module.requires_grad_(False)
        elif hasattr(action_expert, "blocks"):
            last_block = action_expert.blocks[-1]
            for module in (
                action_expert.final_layer,
                last_block.norm2,
                last_block.attn.o,
                last_block.mlp,
            ):
                module.requires_grad_(False)
        else:
            raise TypeError(
                f"Unsupported WM action expert: {type(action_expert).__name__}"
            )

    def encode_video_sequence(self, images: torch.Tensor):
        batch_size, num_frames, _, height, width = images.shape
        if self.video_tubelet_size > 1:
            z, latent_dim, num_tokens, grid_h, grid_w = self._encode_video(images)
        else:
            z_flat, latent_dim, num_tokens, grid_h, grid_w = self._encode_video(
                images.reshape(batch_size * num_frames, 3, height, width)
            )
            z = z_flat.reshape(batch_size, num_frames, num_tokens, latent_dim)
        return z, (grid_h, grid_w, height, width)

    def decode_video_sequence(
        self,
        z: torch.Tensor,
        grid_h: int,
        grid_w: int,
        output_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch_size, num_frames = z.shape[:2]
        if self.video_tubelet_size > 1:
            images = self._decode_video(z, grid_h, grid_w)
            decoded_frames = images.shape[0] // batch_size
        else:
            images = self._decode_video(
                z.reshape(batch_size * num_frames, z.shape[2], z.shape[3]),
                grid_h,
                grid_w,
            )
            decoded_frames = num_frames
        if output_size is not None and images.shape[-2:] != output_size:
            images = F.interpolate(
                images, size=output_size, mode="bicubic", align_corners=False
            )
        return images.reshape(batch_size, decoded_frames, 3, *images.shape[-2:])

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
        num_noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video, num_tokens
        )
        t_video = self.fm_video._sample_t(batch_size, z_target.device)
        t_video = shift_t(
            t_video, self.fm_video._time_dist_shift(num_noisy_tokens)
        )
        t_video_scaled = t_video.view(batch_size, 1, 1, 1)
        noise = torch.randn_like(z_target)
        z_noisy = (1 - t_video_scaled) * z_target + t_video_scaled * noise

        hist_actions = self.action_encoder(self._normalize_action(hist_actions))
        z_input = torch.cat([z_hist, z_noisy], dim=1)
        video_out, _, video_out_base = self.mot(
            z_input,
            hist_actions,
            t_video,
            torch.zeros_like(t_video),
            mask_type="wm",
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
                base_velocity, target_velocity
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
        z, _ = self.encode_video_sequence(images)
        num_hist_video = self.num_hist_frames // self.video_tubelet_size
        return self.training_loss_from_latents(
            z[:, :num_hist_video],
            z[:, num_hist_video:],
            actions[:, :self.num_hist_frames],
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
                raise ValueError("z_target and hist_actions are required with z_hist")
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
        batch_size, _, num_tokens, latent_dim = z_hist.shape
        if num_pred_frames % self.video_tubelet_size:
            raise ValueError("num_pred_frames must be divisible by video_tubelet_size")
        expected_hist_video = self.num_hist_frames // self.video_tubelet_size
        if z_hist.shape[1] != expected_hist_video:
            raise ValueError(
                f"Expected {expected_hist_video} history video positions, "
                f"got {z_hist.shape[1]}"
            )
        num_pred_video = num_pred_frames // self.video_tubelet_size
        z = torch.randn(
            batch_size,
            num_pred_video,
            num_tokens,
            latent_dim,
            device=z_hist.device,
            dtype=z_hist.dtype,
        )
        hist_actions = self.action_encoder(self._normalize_action(hist_actions))
        cmd_emb = self._encode_cmd(driving_command)
        ego_emb = self._encode_ego(ego_status)

        times = 1.0 - torch.linspace(
            0, 1, num_inference_steps, device=z_hist.device
        )
        noisy_tokens = self.fm_video._get_num_noisy_tokens(
            num_pred_video, num_tokens
        )
        times = shift_t(times, self.fm_video._time_dist_shift(noisy_tokens))
        for index in range(num_inference_steps - 1):
            time = times[index]
            next_time = times[index + 1]
            time_batch = torch.full(
                (batch_size,), time, device=z_hist.device, dtype=times.dtype
            )
            video_out, _, video_out_base = self.mot(
                torch.cat([z_hist, z], dim=1),
                hist_actions,
                time_batch,
                torch.zeros_like(time_batch),
                mask_type="wm",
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
        z_hist, (grid_h, grid_w, height, width) = self.encode_video_sequence(
            hist_images
        )
        z_pred = self.infer_video_latents(
            z_hist,
            hist_actions,
            num_pred_frames,
            num_inference_steps,
            driving_command,
            ego_status,
        )
        return self.decode_video_sequence(
            z_pred, grid_h, grid_w, output_size=(height, width)
        )

    @torch.no_grad()
    def rollout_video(
        self,
        hist_images: torch.Tensor,
        hist_action_windows: torch.Tensor,
        driving_commands: torch.Tensor,
        ego_statuses: torch.Tensor,
        num_pred_frames: int,
        num_rollouts: int,
        num_inference_steps: int = 50,
    ) -> torch.Tensor:
        if hist_action_windows.shape[1] < num_rollouts:
            raise ValueError("Not enough rollout condition windows")
        z_hist, (grid_h, grid_w, height, width) = self.encode_video_sequence(
            hist_images
        )
        predictions = []
        num_hist_video = self.num_hist_frames // self.video_tubelet_size
        for rollout_idx in range(num_rollouts):
            z_pred = self.infer_video_latents(
                z_hist,
                hist_action_windows[:, rollout_idx],
                num_pred_frames,
                num_inference_steps,
                driving_commands[:, rollout_idx],
                ego_statuses[:, rollout_idx],
            )
            predictions.append(z_pred)
            z_hist = torch.cat([z_hist, z_pred], dim=1)[:, -num_hist_video:]
        return self.decode_video_sequence(
            torch.cat(predictions, dim=1),
            grid_h,
            grid_w,
            output_size=(height, width),
        )
