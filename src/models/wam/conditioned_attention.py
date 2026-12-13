"""DDT attention utilities for an action-conditioned world model."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mot import (
    MoTDDT,
    _build_decoder_block_qkv,
    _build_encoder_block_qkv,
    build_wam_joint_mask,
    build_wam_mask,
)


_MASK_BUILDERS = {
    "wam": build_wam_mask,
    "wam_joint": build_wam_joint_mask,
}


def _build_action_encoder_qkv(action_expert, block, x, positions):
    x_norm = block.norm1(x)
    q = block.attn.q(x_norm)
    k = block.attn.k(x_norm)
    v = block.attn.v(x_norm)
    batch_size, seq_len, _ = q.shape

    q = q.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    q = block.attn.q_norm(q)
    k = block.attn.k_norm(k)
    q, k = action_expert.enc_rope_1d(q, k, positions)
    q = q.transpose(1, 2).reshape(batch_size, seq_len, -1)
    k = k.transpose(1, 2).reshape(batch_size, seq_len, -1)
    v = v.transpose(1, 2).reshape(batch_size, seq_len, -1)
    return q, k, v


def _build_action_decoder_qkv(action_expert, block, x, c, positions):
    modulation = block.adaln_modulation(c)
    shift_msa, scale_msa, _, _, _, _ = modulation.chunk(6, dim=-1)
    x_norm = block.norm1(x)
    attn_input = x_norm * (1 + scale_msa) + shift_msa
    q = block.attn.q(attn_input)
    k = block.attn.k(attn_input)
    v = block.attn.v(attn_input)
    batch_size, seq_len, _ = q.shape

    q = q.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    k = k.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    v = v.view(batch_size, seq_len, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    q = block.attn.q_norm(q)
    k = block.attn.k_norm(k)
    q, k = action_expert.dec_rope_1d(q, k, positions)
    q = q.transpose(1, 2).reshape(batch_size, seq_len, -1)
    k = k.transpose(1, 2).reshape(batch_size, seq_len, -1)
    v = v.transpose(1, 2).reshape(batch_size, seq_len, -1)
    return q, k, v, modulation


def _apply_action_decoder_block(block, x, c, mixed_attention, modulation):
    _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
    x = x + gate_msa * block.attn.o(mixed_attention)
    x = x + gate_mlp * block.mlp(block.norm2(x) * (1 + scale_mlp) + shift_mlp)
    return x


class ConditionedMoT(MoTDDT):
    """DDT MoT with FastWAM-safe decoder masks and condition K/V caching.

    The DDT encoder and decoder use different hidden sizes, so the original
    homogeneous FastWAM cache cannot be reused directly. Encoder K/V caches
    contain history video and fixed driving-condition tokens. IDM additionally
    caches future-video decoder K/V before action denoising.
    """

    def _get_mask_builder(self, mask_type: str):
        mask_builder = _MASK_BUILDERS.get(mask_type)
        if mask_builder is None:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        return mask_builder

    def _cached_cross_attention(self, q, k, v, mask, num_heads):
        batch_size, query_len, attn_dim = q.shape
        key_len = k.shape[1]
        head_dim = attn_dim // num_heads
        q = q.view(batch_size, query_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, key_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, key_len, num_heads, head_dim).transpose(1, 2)
        if mask is not None:
            if mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(
                    ~mask, float("-inf")
                )
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return output.transpose(1, 2).reshape(batch_size, query_len, attn_dim)

    def _video_decoder_only(self, video_x, video_c, dec_pos):
        video_expert = self.video_expert
        for block in video_expert.dec_blocks:
            video_x = block(video_x, video_c, video_expert.dec_rope, dec_pos)
        return video_x

    def _action_decoder_only(self, action_x, action_c, action_pos):
        action_expert = self.action_expert
        for block in action_expert.dec_blocks:
            action_x = block(action_x, action_c, action_expert.dec_rope_1d, action_pos)
        return action_x

    def forward(
        self,
        z_input: torch.Tensor,
        a_input: torch.Tensor,
        t_video: torch.Tensor,
        t_action: torch.Tensor,
        mask_type: str = "wam",
        return_intermediate: bool = False,
        cmd_emb=None,
        ego_emb=None,
    ):
        del return_intermediate
        video_expert = self.video_expert
        action_expert = self.action_expert
        batch_size, num_video_frames, num_video_tokens, latent_dim = z_input.shape
        num_action_steps = a_input.shape[1]
        num_hist_video_frames = self.num_hist_frames // self.video_tubelet_size
        num_pred_video_frames = num_video_frames - num_hist_video_frames
        num_pred_action_steps = num_action_steps - self.num_hist_frames

        if num_pred_video_frames < 0 or num_pred_action_steps < 0:
            raise ValueError("Input sequence is shorter than the configured history")

        video_seq, enc_pos, t_emb_base_v, _, _ = self._build_encoder_sequence_video(
            z_input, t_video
        )
        action_seq, t_emb_base_a, extra, action_pos = self._build_encoder_sequence_action(
            a_input, t_action, cmd_emb=cmd_emb, ego_emb=ego_emb
        )

        mask_builder = self._get_mask_builder(mask_type)
        encoder_mask = mask_builder(
            video_seq.shape[1],
            action_seq.shape[1],
            self.video_tokens_per_frame,
            self.num_hist_frames,
            z_input.device,
            extra_hist_tokens=extra,
            num_hist_video_frames=num_hist_video_frames,
        )
        video_seq, action_seq, s_base = self._encoder_forward(
            video_seq,
            enc_pos,
            action_seq,
            action_pos,
            num_video_frames,
            num_video_tokens,
            encoder_mask,
            video_num_hist=num_hist_video_frames,
        )

        video_out_base = None
        if (
            num_pred_video_frames > 0
            and s_base is not None
            and hasattr(video_expert, "base_final_layer")
        ):
            s_base_out = F.silu(t_emb_base_v + s_base)
            video_out_base = video_expert.base_final_layer(s_base_out, s_base_out)
            video_out_base = video_out_base.reshape(
                batch_size, num_pred_video_frames, num_video_tokens, latent_dim
            )

        video_c = None
        video_x = None
        dec_pos = None
        if num_pred_video_frames > 0:
            video_features = video_seq[
                :,
                num_hist_video_frames * num_video_tokens:num_video_frames * num_video_tokens,
            ]
            video_c = video_expert.s_projector(F.silu(t_emb_base_v + video_features))
            video_x = video_expert.x_embedder(
                z_input.reshape(batch_size, num_video_frames * num_video_tokens, latent_dim)[
                    :, num_hist_video_frames * num_video_tokens:
                ]
            )
            dec_pos = video_expert._get_spacetime_positions(
                batch_size,
                num_pred_video_frames,
                num_video_tokens,
                z_input.device,
                temporal_scale=self.video_tubelet_size,
            )

        action_c = None
        action_x = None
        action_dec_pos = None
        if num_pred_action_steps > 0:
            action_features = action_seq[
                :, self.num_hist_frames + extra:num_action_steps + extra
            ]
            action_c = action_expert.s_projector(F.silu(t_emb_base_a + action_features))
            action_x = action_expert.x_embedder(a_input[:, self.num_hist_frames:])
            action_dec_pos = torch.arange(
                self.num_hist_frames, num_action_steps, device=a_input.device
            )

        if video_x is not None and action_x is not None:
            decoder_mask = mask_builder(
                video_x.shape[1],
                action_x.shape[1],
                self.video_tokens_per_frame,
                0,
                z_input.device,
                num_hist_video_frames=0,
            )
            video_x, action_x = self._decoder_forward(
                video_x,
                video_c,
                dec_pos,
                action_x,
                action_c,
                action_dec_pos,
                num_pred_video_frames,
                decoder_mask,
            )
        elif video_x is not None:
            video_x = self._video_decoder_only(video_x, video_c, dec_pos)
        elif action_x is not None:
            action_x = self._action_decoder_only(action_x, action_c, action_dec_pos)

        if video_x is None:
            video_out = z_input.new_zeros(
                batch_size, 0, num_video_tokens, latent_dim
            )
        else:
            video_out = video_expert.final_layer(video_x, video_c).reshape(
                batch_size, num_pred_video_frames, num_video_tokens, latent_dim
            )

        if action_x is None:
            action_out = a_input.new_zeros(
                batch_size, 0, action_expert.action_dim
            )
        else:
            action_out = action_expert.final_layer(action_x, action_c).reshape(
                batch_size, num_pred_action_steps, action_expert.action_dim
            )
        return video_out, action_out, video_out_base
