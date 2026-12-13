"""DDT Mixture-of-Transformers variant for video-only world modeling."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .mot import MoTDDT, _build_masks


def build_wm_mask(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_hist_frames: int,
    device: torch.device,
    num_hist_video_frames: int | None = None,
) -> torch.Tensor:
    """Build the WM encoder mask over history/future video and conditions.

    Future video can attend to every token. History video and condition tokens
    can attend to each other, but cannot attend to future video.
    """
    if num_hist_video_frames is None:
        num_hist_video_frames = num_hist_frames
    hist_v_end = num_hist_video_frames * video_tokens_per_frame
    future_v_end = video_seq_len
    all_tokens_end = video_seq_len + action_seq_len
    return _build_masks(
        all_tokens_end,
        hist_v_end,
        future_v_end,
        all_tokens_end,
        all_tokens_end,
        device,
        hv_hv=True,
        hv_fv=False,
        hv_ha=True,
        fv_hv=True,
        fv_fv=True,
        fv_ha=True,
        ha_hv=True,
        ha_fv=False,
        ha_ha=True,
    )


class MoTDDTWM(MoTDDT):
    """MoTDDT with clean history actions and no future action tokens."""

    def _video_decoder_forward(self, video_x, video_c, dec_pos):
        ve = self.video_expert
        for index, block in enumerate(ve.dec_blocks):
            checkpoint_block = (
                ve.gradient_checkpointing
                and self.training
                and self._checkpoint_block_selected(
                    self._decoder_block_index(index)
                )
            )
            if checkpoint_block:
                video_x = checkpoint(
                    block,
                    video_x,
                    video_c,
                    ve.dec_rope,
                    dec_pos,
                    use_reentrant=False,
                )
            else:
                video_x = block(video_x, video_c, ve.dec_rope, dec_pos)
        return video_x

    def forward(
        self,
        z_input: torch.Tensor,
        a_input: torch.Tensor,
        t_video: torch.Tensor,
        t_action: torch.Tensor | None = None,
        mask_type: str = "wm",
        return_intermediate: bool = False,
        cmd_emb=None,
        ego_emb=None,
    ):
        if mask_type != "wm":
            raise ValueError(f"MoTDDTWM only supports mask_type='wm', got {mask_type}")
        if a_input.shape[1] != self.num_hist_frames:
            raise ValueError(
                f"WM expects {self.num_hist_frames} clean history action tokens, "
                f"got {a_input.shape[1]}"
            )

        ve = self.video_expert
        ae = self.action_expert
        batch_size, num_video_frames, num_tokens, latent_dim = z_input.shape
        num_hist_video = self.num_hist_frames // self.video_tubelet_size
        num_pred_video = num_video_frames - num_hist_video
        if num_pred_video <= 0:
            raise ValueError("WM forward requires at least one future video frame")
        if t_action is None:
            t_action = torch.zeros_like(t_video)

        video_seq, enc_pos, t_emb_video, _, _ = self._build_encoder_sequence_video(
            z_input, t_video
        )
        action_seq, _, _, action_pos = self._build_encoder_sequence_action(
            a_input, t_action, cmd_emb=cmd_emb, ego_emb=ego_emb
        )
        attn_mask = build_wm_mask(
            video_seq.shape[1],
            action_seq.shape[1],
            self.video_tokens_per_frame,
            self.num_hist_frames,
            z_input.device,
            num_hist_video_frames=num_hist_video,
        )

        video_seq, _, base_features = self._encoder_forward(
            video_seq,
            enc_pos,
            action_seq,
            action_pos,
            num_video_frames,
            num_tokens,
            attn_mask,
            video_num_hist=num_hist_video,
        )

        video_out_base = None
        if base_features is not None and hasattr(ve, "base_final_layer"):
            base_features = F.silu(t_emb_video + base_features)
            video_out_base = ve.base_final_layer(base_features, base_features)
            video_out_base = video_out_base.reshape(
                batch_size, num_pred_video, num_tokens, latent_dim
            )

        future_features = video_seq[
            :, num_hist_video * num_tokens:num_video_frames * num_tokens
        ]
        video_c = ve.s_projector(F.silu(t_emb_video + future_features))
        video_flat = z_input.reshape(
            batch_size, num_video_frames * num_tokens, latent_dim
        )
        video_x = ve.x_embedder(video_flat[:, num_hist_video * num_tokens:])
        dec_pos = ve._get_spacetime_positions(
            batch_size,
            num_pred_video,
            num_tokens,
            z_input.device,
            temporal_scale=self.video_tubelet_size,
        )
        video_x = self._video_decoder_forward(video_x, video_c, dec_pos)
        video_out = ve.final_layer(video_x, video_c).reshape(
            batch_size, num_pred_video, num_tokens, latent_dim
        )
        action_out = z_input.new_zeros((batch_size, 0, ae.action_dim))
        return video_out, action_out, video_out_base
