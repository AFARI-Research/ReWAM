"""Action-first asymmetric MoT and clean-action cache support."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mot import _build_decoder_block_qkv, _build_encoder_block_qkv, _build_masks
from .conditioned_attention import (
    ConditionedMoT,
    _apply_action_decoder_block,
    _build_action_decoder_qkv,
    _build_action_encoder_qkv,
)


ACTION_FIRST_MASK_TYPE = "wam_action_first"


def build_wam_action_first_mask(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_hist_frames: int,
    device: torch.device,
    extra_hist_tokens: int = 0,
    num_hist_video_frames: int | None = None,
) -> torch.Tensor:
    """Future video attends future action, while future action cannot see future video.

    Rows are queries and columns are keys/values:

    |          | Hist V | Future V | Hist A | Future A |
    | Hist V   |   T    |    F     |   T    |    F     |
    | Future V |   T    |    T     |   T    |    T     |
    | Hist A   |   T    |    F     |   T    |    F     |
    | Future A |   T    |    F     |   T    |    T     |
    """
    if num_hist_video_frames is None:
        num_hist_video_frames = num_hist_frames
    hist_v_end = num_hist_video_frames * video_tokens_per_frame
    future_v_end = video_seq_len
    hist_a_end = video_seq_len + num_hist_frames + extra_hist_tokens
    future_a_end = video_seq_len + action_seq_len
    return _build_masks(
        future_a_end,
        hist_v_end,
        future_v_end,
        hist_a_end,
        future_a_end,
        device,
        hv_hv=True,
        hv_fv=False,
        hv_ha=True,
        hv_fa=False,
        fv_hv=True,
        fv_fv=True,
        fv_ha=True,
        fv_fa=True,
        ha_hv=True,
        ha_fv=False,
        ha_ha=True,
        ha_fa=False,
        fa_hv=True,
        fa_fv=False,
        fa_ha=True,
        fa_fa=True,
    )


class MoTDDTActionFirst(ConditionedMoT):
    """DDT MoT for action-first training and optional action-cached video sampling."""

    def _get_mask_builder(self, mask_type: str):
        if mask_type == ACTION_FIRST_MASK_TYPE:
            return build_wam_action_first_mask
        return super()._get_mask_builder(mask_type)

    def _cache_encoder_prefix(self, video_hist, video_hist_pos, action_seq, action_pos, fixed_mask):
        video_expert = self.video_expert
        action_expert = self.action_expert
        video_hist_len = video_hist.shape[1]
        encoder_cache = []

        for index in range(self.num_enc_blocks):
            video_block = video_expert.enc_blocks[index]
            action_block = action_expert.enc_blocks[index]
            q_video, k_video, v_video, _ = _build_encoder_block_qkv(
                video_block,
                video_hist,
                video_expert.enc_rope,
                video_hist_pos,
            )
            q_action, k_action, v_action = _build_action_encoder_qkv(
                action_expert,
                action_block,
                action_seq,
                action_pos,
            )
            q_fixed = torch.cat([q_video, q_action], dim=1)
            k_fixed = torch.cat([k_video, k_action], dim=1)
            v_fixed = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_fixed,
                k_fixed,
                v_fixed,
                fixed_mask,
                video_block.attn.num_heads,
            )
            mixed_video = mixed[:, :video_hist_len]
            mixed_action = mixed[:, video_hist_len:]
            video_hist = video_hist + video_block.attn.o(mixed_video)
            video_hist = video_hist + video_block.mlp(
                video_block.norm2(video_hist)
            )
            action_seq = action_seq + action_block.attn.o(mixed_action)
            action_seq = action_seq + action_block.mlp(
                action_block.norm2(action_seq)
            )
            encoder_cache.append({"k": k_fixed, "v": v_fixed})

        return action_seq, encoder_cache

    @torch.no_grad()
    def prefill_history_cache(self, z_hist, a_hist_input, cmd_emb=None, ego_emb=None):
        """Cache the read-only history for action sampling."""
        t_zero = z_hist.new_zeros(z_hist.shape[0], dtype=torch.float32)
        video, video_pos, _, num_hist_video, _ = self._build_encoder_sequence_video(
            z_hist, t_zero
        )
        action, _, extra, action_pos = self._build_encoder_sequence_action(
            a_hist_input, t_zero, cmd_emb=cmd_emb, ego_emb=ego_emb,
        )
        history_len = self.num_hist_frames + extra
        action = action[:, :history_len]
        action_pos = action_pos[:history_len]
        mask = build_wam_action_first_mask(
            video.shape[1], history_len, self.video_tokens_per_frame,
            self.num_hist_frames, z_hist.device, extra_hist_tokens=extra,
            num_hist_video_frames=num_hist_video,
        )
        _, layers = self._cache_encoder_prefix(video, video_pos, action, action_pos, mask)
        return {
            "layers": layers,
            "video_length": video.shape[1],
            "num_hist_video": num_hist_video,
            "extra": extra,
        }

    @torch.no_grad()
    def forward_action_with_history_cache(self, a_future_input, t_action, history_cache):
        """Evaluate the action field using history K/V and current noisy actions."""
        action_expert = self.action_expert
        num_pred_steps = a_future_input.shape[1]
        future_seq = action_expert.s_embedder(a_future_input)
        t_emb, t_tokens = action_expert.t_embedder(t_action, return_base_embed=True)
        action_seq = torch.cat([future_seq, t_tokens], dim=1)
        action_pos = torch.arange(
            self.num_hist_frames, self.num_hist_frames + action_seq.shape[1],
            device=a_future_input.device,
        )

        video_len = history_cache["video_length"]
        extra = history_cache["extra"]
        history_len = self.num_hist_frames + extra
        mask = build_wam_action_first_mask(
            video_len, history_len + action_seq.shape[1], self.video_tokens_per_frame,
            self.num_hist_frames, a_future_input.device, extra_hist_tokens=extra,
            num_hist_video_frames=history_cache["num_hist_video"],
        )[video_len + history_len:]
        for block, layer in zip(action_expert.enc_blocks, history_cache["layers"], strict=True):
            q, k, v = _build_action_encoder_qkv(action_expert, block, action_seq, action_pos)
            mixed = self._cached_cross_attention(
                q, torch.cat([layer["k"], k], dim=1), torch.cat([layer["v"], v], dim=1),
                mask, block.attn.num_heads,
            )
            action_seq = action_seq + block.attn.o(mixed)
            action_seq = action_seq + block.mlp(block.norm2(action_seq))

        action_c = action_expert.s_projector(F.silu(t_emb + action_seq[:, :num_pred_steps]))
        action_x = action_expert.x_embedder(a_future_input)
        action_x = self._action_decoder_only(action_x, action_c, action_pos[:num_pred_steps])
        return action_expert.final_layer(action_x, action_c)

    def build_clean_action_cache(
        self,
        z_hist: torch.Tensor,
        a_full_input: torch.Tensor,
        t_action: torch.Tensor,
        cmd_emb=None,
        ego_emb=None,
    ) -> dict:
        """Build per-layer fixed K/V for video sampling from a clean action plan.

        This method intentionally does not set a grad mode. Training callers may
        retain the graph, while inference callers invoke it under ``no_grad``.
        """
        video_expert = self.video_expert
        action_expert = self.action_expert
        batch_size, num_hist_video_frames, num_video_tokens, latent_dim = z_hist.shape
        num_action_steps = a_full_input.shape[1]
        if num_action_steps <= self.num_hist_frames:
            raise ValueError("Clean-action cache requires future action steps")

        video_hist = video_expert.s_embedder(
            z_hist.reshape(
                batch_size,
                num_hist_video_frames * num_video_tokens,
                latent_dim,
            )
        )
        video_hist_pos = video_expert._get_spacetime_positions(
            batch_size,
            num_hist_video_frames,
            num_video_tokens,
            z_hist.device,
            temporal_scale=self.video_tubelet_size,
        )
        (
            action_seq,
            action_t_emb_base,
            extra_hist_tokens,
            action_pos,
        ) = self._build_encoder_sequence_action(
            a_full_input,
            t_action,
            cmd_emb=cmd_emb,
            ego_emb=ego_emb,
        )

        fixed_mask = build_wam_action_first_mask(
            video_hist.shape[1],
            action_seq.shape[1],
            self.video_tokens_per_frame,
            self.num_hist_frames,
            z_hist.device,
            extra_hist_tokens=extra_hist_tokens,
            num_hist_video_frames=num_hist_video_frames,
        )
        action_seq, encoder_cache = self._cache_encoder_prefix(
            video_hist, video_hist_pos, action_seq, action_pos, fixed_mask
        )

        action_features = action_seq[
            :,
            self.num_hist_frames + extra_hist_tokens:num_action_steps + extra_hist_tokens,
        ]
        action_c = action_expert.s_projector(
            F.silu(action_t_emb_base + action_features)
        )
        action_x = action_expert.x_embedder(
            a_full_input[:, self.num_hist_frames:]
        )
        action_dec_pos = torch.arange(
            self.num_hist_frames,
            num_action_steps,
            device=a_full_input.device,
        )
        decoder_cache = []
        for block in action_expert.dec_blocks:
            q_action, k_action, v_action, modulation = _build_action_decoder_qkv(
                action_expert,
                block,
                action_x,
                action_c,
                action_dec_pos,
            )
            mixed = self._cached_cross_attention(
                q_action,
                k_action,
                v_action,
                None,
                block.attn.num_heads,
            )
            decoder_cache.append({"k": k_action, "v": v_action})
            action_x = _apply_action_decoder_block(
                block,
                action_x,
                action_c,
                mixed,
                modulation,
            )

        return {
            "encoder": encoder_cache,
            "decoder": decoder_cache,
            "batch_size": batch_size,
            "num_hist_video_frames": num_hist_video_frames,
            "num_video_tokens": num_video_tokens,
            "latent_dim": latent_dim,
        }

    def forward_video_with_action_cache(
        self,
        z_future_input: torch.Tensor,
        t_video: torch.Tensor,
        action_cache: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict future video while reusing fixed history/action K/V."""
        video_expert = self.video_expert
        batch_size, num_pred_video_frames, num_video_tokens, latent_dim = (
            z_future_input.shape
        )
        if batch_size != action_cache["batch_size"]:
            raise ValueError("Action cache batch size does not match video input")
        if num_video_tokens != action_cache["num_video_tokens"]:
            raise ValueError("Action cache token count does not match video input")
        if latent_dim != action_cache["latent_dim"]:
            raise ValueError("Action cache latent dimension does not match video input")
        if len(action_cache["encoder"]) != self.num_enc_blocks:
            raise ValueError("Action cache encoder depth does not match MoT")
        if len(action_cache["decoder"]) != self.num_dec_blocks:
            raise ValueError("Action cache decoder depth does not match MoT")

        num_hist_video_frames = action_cache["num_hist_video_frames"]
        z_future_flat = z_future_input.reshape(
            batch_size,
            num_pred_video_frames * num_video_tokens,
            latent_dim,
        )
        video_seq = video_expert.s_embedder(z_future_flat)
        video_t_emb_base, video_t_tokens = video_expert.t_embedder(
            t_video,
            return_base_embed=True,
        )
        video_seq = torch.cat([video_seq, video_t_tokens], dim=1)

        full_video_pos = video_expert._get_spacetime_positions(
            batch_size,
            num_hist_video_frames + num_pred_video_frames,
            num_video_tokens,
            z_future_input.device,
            temporal_scale=self.video_tubelet_size,
        )
        future_start = num_hist_video_frames * num_video_tokens
        video_pos = full_video_pos[:, future_start:]
        timestep_pos = torch.zeros(
            batch_size,
            video_t_tokens.shape[1],
            3,
            device=z_future_input.device,
            dtype=video_pos.dtype,
        )
        video_pos = torch.cat([video_pos, timestep_pos], dim=1)

        video_out_base = None
        base_model_depth = getattr(video_expert, "base_model_depth", None)
        for index in range(self.num_enc_blocks):
            block = video_expert.enc_blocks[index]
            q_video, k_video, v_video, _ = _build_encoder_block_qkv(
                block,
                video_seq,
                video_expert.enc_rope,
                video_pos,
            )
            fixed = action_cache["encoder"][index]
            k_all = torch.cat([fixed["k"], k_video], dim=1)
            v_all = torch.cat([fixed["v"], v_video], dim=1)
            mixed = self._cached_cross_attention(
                q_video,
                k_all,
                v_all,
                None,
                block.attn.num_heads,
            )
            video_seq = video_seq + block.attn.o(mixed)
            video_seq = video_seq + block.mlp(block.norm2(video_seq))

            if base_model_depth is not None and index + 1 == base_model_depth:
                base_features = video_seq[
                    :, :num_pred_video_frames * num_video_tokens
                ]
                base_features = F.silu(video_t_emb_base + base_features)
                if hasattr(video_expert, "base_final_layer"):
                    video_out_base = video_expert.base_final_layer(
                        base_features,
                        base_features,
                    ).reshape(
                        batch_size,
                        num_pred_video_frames,
                        num_video_tokens,
                        latent_dim,
                    )

        video_features = video_seq[
            :, :num_pred_video_frames * num_video_tokens
        ]
        video_c = video_expert.s_projector(
            F.silu(video_t_emb_base + video_features)
        )
        video_x = video_expert.x_embedder(z_future_flat)
        decoder_pos = video_expert._get_spacetime_positions(
            batch_size,
            num_pred_video_frames,
            num_video_tokens,
            z_future_input.device,
            temporal_scale=self.video_tubelet_size,
        )

        for index in range(self.num_dec_blocks):
            block = video_expert.dec_blocks[index]
            q_video, k_video, v_video, _, _, _ = _build_decoder_block_qkv(
                block,
                video_x,
                video_c,
                video_expert.dec_rope,
                decoder_pos,
            )
            fixed = action_cache["decoder"][index]
            k_all = torch.cat([k_video, fixed["k"]], dim=1)
            v_all = torch.cat([v_video, fixed["v"]], dim=1)
            mixed = self._cached_cross_attention(
                q_video,
                k_all,
                v_all,
                None,
                block.attn.num_heads,
            )
            modulation = block.adaln_modulation(video_c)
            _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(
                6,
                dim=-1,
            )
            video_x = video_x + gate_msa * block.attn.o(mixed)
            video_x = video_x + gate_mlp * block.mlp(
                block.norm2(video_x) * (1 + scale_mlp) + shift_mlp
            )

        video_out = video_expert.final_layer(video_x, video_c).reshape(
            batch_size,
            num_pred_video_frames,
            num_video_tokens,
            latent_dim,
        )
        return video_out, video_out_base
