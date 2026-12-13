"""MoT (Mixture of Transformers) for DDT video + action experts.

Reference: FastWAM ``thirdparty/FastWAM/src/fastwam/models/wan22/mot.py``.
Adapted for DDT encoder-decoder architecture with 3D RoPE (video) and
1D RoPE (action), and AdaLN modulation in decoder blocks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Attention mask builders
# ---------------------------------------------------------------------------

def _set_region(mask, row_s, row_e, col_s, col_e, value=True):
    mask[row_s:row_e, col_s:col_e] = value


def _build_masks(
    total: int,
    hist_v_end: int,
    future_v_end: int,
    hist_a_end: int,
    future_a_end: int,
    device: torch.device,
    hv_hv=True, hv_fv=False, hv_ha=True,  hv_fa=False,
    fv_hv=True,  fv_fv=True,  fv_ha=True,  fv_fa=False,
    ha_hv=True,  ha_fv=False, ha_ha=True,  ha_fa=False,
    fa_hv=True,  fa_fv=False, fa_ha=True,  fa_fa=True,
) -> torch.Tensor:
    """Generic block-structured attention mask builder.

    Region indices: [0, hist_v_end)=HistV, [hist_v_end, future_v_end)=FutureV,
    [future_v_end, hist_a_end)=HistA, [hist_a_end, future_a_end)=FutureA.
    """
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    _set_region(mask, 0, hist_v_end, 0, hist_v_end, hv_hv)
    _set_region(mask, 0, hist_v_end, hist_v_end, future_v_end, hv_fv)
    _set_region(mask, 0, hist_v_end, future_v_end, hist_a_end, hv_ha)
    _set_region(mask, 0, hist_v_end, hist_a_end, future_a_end, hv_fa)
    _set_region(mask, hist_v_end, future_v_end, 0, hist_v_end, fv_hv)
    _set_region(mask, hist_v_end, future_v_end, hist_v_end, future_v_end, fv_fv)
    _set_region(mask, hist_v_end, future_v_end, future_v_end, hist_a_end, fv_ha)
    _set_region(mask, hist_v_end, future_v_end, hist_a_end, future_a_end, fv_fa)
    _set_region(mask, future_v_end, hist_a_end, 0, hist_v_end, ha_hv)
    _set_region(mask, future_v_end, hist_a_end, hist_v_end, future_v_end, ha_fv)
    _set_region(mask, future_v_end, hist_a_end, future_v_end, hist_a_end, ha_ha)
    _set_region(mask, future_v_end, hist_a_end, hist_a_end, future_a_end, ha_fa)
    _set_region(mask, hist_a_end, future_a_end, 0, hist_v_end, fa_hv)
    _set_region(mask, hist_a_end, future_a_end, hist_v_end, future_v_end, fa_fv)
    _set_region(mask, hist_a_end, future_a_end, future_v_end, hist_a_end, fa_ha)
    _set_region(mask, hist_a_end, future_a_end, hist_a_end, future_a_end, fa_fa)
    return mask


def build_wam_mask(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_hist_frames: int,
    device: torch.device,
    extra_hist_tokens: int = 0,
    num_hist_video_frames: int | None = None,
) -> torch.Tensor:
    """WAM mask:
    |          | Hist V | Future V | Hist A | Future A |
    | Hist V   |   T    |    F     |   T    |    F     |
    | Future V |   T    |    T     |   T    |    F     |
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
        future_a_end, hist_v_end, future_v_end, hist_a_end, future_a_end, device,
        hv_hv=True, hv_fv=False, hv_ha=True,  hv_fa=False,
        fv_hv=True,  fv_fv=True,  fv_ha=True,  fv_fa=False,
        ha_hv=True,  ha_fv=False, ha_ha=True,  ha_fa=False,
        fa_hv=True,  fa_fv=False, fa_ha=True,  fa_fa=True,
    )


def build_wam_joint_mask(
    video_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    num_hist_frames: int,
    device: torch.device,
    extra_hist_tokens: int = 0,
    num_hist_video_frames: int | None = None,
) -> torch.Tensor:
    """WAMJoint mask:
    |          | Hist V | Future V | Hist A | Future A |
    | Hist V   |   T    |    F     |   T    |    F     |
    | Future V |   T    |    T     |   T    |    F     |
    | Hist A   |   T    |    F     |   T    |    F     |
    | Future A |   T    |    T     |   T    |    T     |
    """
    if num_hist_video_frames is None:
        num_hist_video_frames = num_hist_frames
    hist_v_end = num_hist_video_frames * video_tokens_per_frame
    future_v_end = video_seq_len
    hist_a_end = video_seq_len + num_hist_frames + extra_hist_tokens
    future_a_end = video_seq_len + action_seq_len
    return _build_masks(
        future_a_end, hist_v_end, future_v_end, hist_a_end, future_a_end, device,
        hv_hv=True, hv_fv=False, hv_ha=True,  hv_fa=False,
        fv_hv=True,  fv_fv=True,  fv_ha=True,  fv_fa=False,
        ha_hv=True,  ha_fv=False, ha_ha=True,  ha_fa=False,
        fa_hv=True,  fa_fv=True,  fa_ha=True,  fa_fa=True,
    )




# ---------------------------------------------------------------------------
# Helper: build per-expert Q/K/V for a single block
# ---------------------------------------------------------------------------

def _build_encoder_block_qkv(block, x, rope, pos):
    """Build Q/K/V for an encoder block (no AdaLN)."""
    attn_input = block.norm1(x)
    q = block.attn.q(attn_input)
    k = block.attn.k(attn_input)
    v = block.attn.v(attn_input)

    B_q, N_q, _ = q.shape
    q = q.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    k = k.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    v = v.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)

    q = block.attn.q_norm(q)
    k = block.attn.k_norm(k)

    if rope is not None and pos is not None:
        q = rope(q, pos)
        k = rope(k, pos)

    q = q.transpose(1, 2).reshape(B_q, N_q, -1)
    k = k.transpose(1, 2).reshape(B_q, N_q, -1)
    v = v.transpose(1, 2).reshape(B_q, N_q, -1)

    return q, k, v, block


def _build_decoder_block_qkv(block, x, c, rope, pos):
    """Build Q/K/V for a decoder block (with AdaLN from c)."""
    mod = block.adaln_modulation(c)
    shift_msa, scale_msa, _, _, _, _ = mod.chunk(6, dim=-1)
    attn_input = (block.norm1(x) * (1 + scale_msa) + shift_msa) if c.dim() == 3 else (
        block.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
    )

    q = block.attn.q(attn_input)
    k = block.attn.k(attn_input)
    v = block.attn.v(attn_input)

    B_q, N_q, _ = q.shape
    q = q.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    k = k.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)
    v = v.view(B_q, N_q, block.attn.num_heads, block.attn.head_dim).transpose(1, 2)

    q = block.attn.q_norm(q)
    k = block.attn.k_norm(k)

    if rope is not None and pos is not None:
        q = rope(q, pos)
        k = rope(k, pos)

    q = q.transpose(1, 2).reshape(B_q, N_q, -1)
    k = k.transpose(1, 2).reshape(B_q, N_q, -1)
    v = v.transpose(1, 2).reshape(B_q, N_q, -1)

    return q, k, v, block, shift_msa, scale_msa


# ---------------------------------------------------------------------------
# MoT module
# ---------------------------------------------------------------------------

class MoTDDT(nn.Module):
    """Mixture-of-Transformers for DDT video + action experts.

    Manages per-layer mixed attention across encoder and decoder blocks.
    Supports three mask variants: WAM, WAMJoint, WAMIDM.
    """

    def __init__(
        self,
        video_expert: nn.Module,
        action_expert: nn.Module,
        num_hist_frames: int = 4,
        video_tokens_per_frame: int = 286,  # grid_h * grid_w
        video_tubelet_size: int = 1,
        checkpoint_block_indices: list[int] | tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.num_hist_frames = num_hist_frames
        self.video_tokens_per_frame = video_tokens_per_frame
        self.video_tubelet_size = video_tubelet_size

        self.num_enc_blocks = len(video_expert.enc_blocks)
        self.num_dec_blocks = len(video_expert.dec_blocks)
        # Selective checkpoint indices follow execution order: encoder, then decoder.
        self.num_blocks = self.num_enc_blocks + self.num_dec_blocks
        if checkpoint_block_indices is None:
            self.checkpoint_block_indices = None
        else:
            indices = tuple(int(index) for index in checkpoint_block_indices)
            if len(indices) != len(set(indices)):
                raise ValueError(f"Duplicate checkpoint block indices: {indices}")
            invalid = [
                index for index in indices if not 0 <= index < self.num_blocks
            ]
            if invalid:
                raise ValueError(
                    f"Checkpoint block indices {invalid} outside [0, {self.num_blocks})"
                )
            self.checkpoint_block_indices = frozenset(indices)

        # Verify compatibility
        assert len(action_expert.enc_blocks) == self.num_enc_blocks, \
            f"Encoder depth mismatch: {len(action_expert.enc_blocks)} vs {self.num_enc_blocks}"
        assert len(action_expert.dec_blocks) == self.num_dec_blocks, \
            f"Decoder depth mismatch: {len(action_expert.dec_blocks)} vs {self.num_dec_blocks}"

    def _checkpoint_block_selected(self, block_index: int) -> bool:
        return (
            self.checkpoint_block_indices is None
            or block_index in self.checkpoint_block_indices
        )

    def _decoder_block_index(self, decoder_index: int) -> int:
        return self.num_enc_blocks + decoder_index

    def _build_encoder_sequence_video(self, z_input: torch.Tensor, t: torch.Tensor):
        """Build video encoder sequence: s_embed + t_tokens."""
        B, S_video, N, C = z_input.shape
        z_flat = z_input.reshape(B, S_video * N, C)
        ve = self.video_expert

        s = ve.s_embedder(z_flat)
        t_emb_base, t_tokens = ve.t_embedder(t, return_base_embed=True)
        seq = torch.cat([s, t_tokens], dim=1)

        enc_pos = ve._get_spacetime_positions(B, S_video, N, z_input.device,
                                              temporal_scale=self.video_tubelet_size)
        t_zero = torch.zeros(B, t_tokens.shape[1], 3, device=z_input.device, dtype=enc_pos.dtype)
        enc_pos = torch.cat([enc_pos, t_zero], dim=1)

        return seq, enc_pos, t_emb_base, S_video, N

    def _build_encoder_sequence_action(self, a_input: torch.Tensor, t: torch.Tensor,
                                        cmd_emb=None, ego_emb=None):
        """Build action encoder sequence: s_embed + optional cmd/ego + t_tokens.

        Extra tokens (cmd_emb, ego_emb) are inserted between history and
        prediction action tokens so they fall in the Hist A mask region.
        """
        ae = self.action_expert
        s = ae.s_embedder(a_input)
        t_emb_base, t_tokens = ae.t_embedder(t, return_base_embed=True)
        action_positions = torch.arange(a_input.shape[1], device=a_input.device)

        extra = 0
        if cmd_emb is not None:
            extra += 1
        if ego_emb is not None:
            extra += 1

        if extra > 0:
            s_hist = s[:, :self.num_hist_frames, :]
            s_pred = s[:, self.num_hist_frames:, :]
            pieces = [s_hist]
            position_pieces = [action_positions[:self.num_hist_frames]]
            if cmd_emb is not None:
                pieces.append(ae.s_embedder(cmd_emb.unsqueeze(1)))
                position_pieces.append(action_positions[self.num_hist_frames - 1:self.num_hist_frames])
            if ego_emb is not None:
                pieces.append(ae.s_embedder(ego_emb.unsqueeze(1)))
                position_pieces.append(action_positions[self.num_hist_frames - 1:self.num_hist_frames])
            pieces.append(s_pred)
            position_pieces.append(action_positions[self.num_hist_frames:])
            s = torch.cat(pieces, dim=1)
            action_positions = torch.cat(position_pieces)

        seq = torch.cat([s, t_tokens], dim=1)
        t_positions = torch.arange(
            a_input.shape[1], a_input.shape[1] + t_tokens.shape[1], device=a_input.device)
        action_positions = torch.cat([action_positions, t_positions])
        return seq, t_emb_base, extra, action_positions

    def _mixed_attention(self, q_cat, k_cat, v_cat, mask, num_heads):
        """Joint flash attention with optional mask."""
        B, total_seq, attn_dim = q_cat.shape

        head_dim = attn_dim // num_heads
        q_cat = q_cat.view(B, total_seq, num_heads, head_dim).transpose(1, 2)
        k_cat = k_cat.view(B, total_seq, num_heads, head_dim).transpose(1, 2)
        v_cat = v_cat.view(B, total_seq, num_heads, head_dim).transpose(1, 2)

        if mask is not None:
            attn_mask = (~mask).float().masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else mask
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
        else:
            attn_mask = None

        out = F.scaled_dot_product_attention(q_cat, k_cat, v_cat, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, total_seq, attn_dim)
        return out

    # ------------------------------------------------------------------
    # Encoder-phase mixed forward
    # ------------------------------------------------------------------

    def _encoder_forward(self, video_seq, enc_pos, action_seq, action_pos,
                         video_S, video_N, attn_mask,
                         video_num_hist: int | None = None):
        """Process all encoder blocks with mixed attention.

        Returns:
            video_seq, action_seq, and optionally s_base (if IG is enabled).
            s_base: encoder features at base_model_depth for prediction frames only.
        """
        ve = self.video_expert
        ae = self.action_expert
        video_len = video_seq.shape[1]
        if video_num_hist is None:
            video_num_hist = self.num_hist_frames

        use_gc = (
            getattr(ve, 'gradient_checkpointing', False)
            and getattr(ae, 'gradient_checkpointing', False)
            and self.training
        )
        base_model_depth = getattr(ve, 'base_model_depth', None)
        s_base = None

        def _block_fn(i, v_seq, a_seq):
            v_blk = ve.enc_blocks[i]
            a_blk = ae.enc_blocks[i]

            q_v, k_v, v_v, _ = _build_encoder_block_qkv(v_blk, v_seq, ve.enc_rope, enc_pos)

            a_norm = a_blk.norm1(a_seq)
            a_q = a_blk.attn.q(a_norm)
            a_k = a_blk.attn.k(a_norm)
            a_v = a_blk.attn.v(a_norm)
            B_a, N_a, _ = a_q.shape
            a_q = a_q.view(B_a, N_a, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_k = a_k.view(B_a, N_a, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_v = a_v.view(B_a, N_a, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_q = a_blk.attn.q_norm(a_q)
            a_k = a_blk.attn.k_norm(a_k)
            a_q, a_k = ae.enc_rope_1d(a_q, a_k, action_pos)
            a_q = a_q.transpose(1, 2).reshape(B_a, N_a, -1)
            a_k = a_k.transpose(1, 2).reshape(B_a, N_a, -1)
            a_v = a_v.transpose(1, 2).reshape(B_a, N_a, -1)

            q_cat = torch.cat([q_v, a_q], dim=1)
            k_cat = torch.cat([k_v, a_k], dim=1)
            v_cat = torch.cat([v_v, a_v], dim=1)
            num_heads_enc = ve.enc_blocks[0].attn.num_heads
            mixed = self._mixed_attention(q_cat, k_cat, v_cat, attn_mask, num_heads_enc)

            mixed_v = mixed[:, :video_len, :]
            mixed_a = mixed[:, video_len:, :]

            v_out = v_seq + v_blk.attn.o(mixed_v)
            v_out = v_out + v_blk.mlp(v_blk.norm2(v_out))
            a_out = a_seq + a_blk.attn.o(mixed_a)
            a_out = a_out + a_blk.mlp(a_blk.norm2(a_out))
            return v_out, a_out

        for i in range(self.num_enc_blocks):
            if use_gc and self._checkpoint_block_selected(i):
                video_seq, action_seq = torch.utils.checkpoint.checkpoint(
                    _block_fn, i, video_seq, action_seq, use_reentrant=False)
            else:
                video_seq, action_seq = _block_fn(i, video_seq, action_seq)

            # Capture base prediction features (VideoTransformerWithGuidance pattern)
            if base_model_depth is not None and (i + 1) == base_model_depth:
                s_base = video_seq[:, video_num_hist * video_N:video_S * video_N, :]

        return video_seq, action_seq, s_base

    # ------------------------------------------------------------------
    # Decoder-phase mixed forward
    # ------------------------------------------------------------------

    def _decoder_forward(self, video_x, video_c, dec_pos, action_x, action_c, action_pos,
                         video_S_pred, attn_mask):
        """Process all decoder blocks with mixed attention."""
        ve = self.video_expert
        ae = self.action_expert
        video_len = video_x.shape[1]

        use_gc = (
            getattr(ve, 'gradient_checkpointing', False)
            and getattr(ae, 'gradient_checkpointing', False)
            and self.training
        )

        def _block_fn(i, v_x, a_x):
            v_blk = ve.dec_blocks[i]
            a_blk = ae.dec_blocks[i]

            q_v, k_v, v_v, _, _, _ = _build_decoder_block_qkv(v_blk, v_x, video_c, ve.dec_rope, dec_pos)

            a_mod = a_blk.adaln_modulation(action_c)
            a_shift, a_scale, _, _, _, _ = a_mod.chunk(6, dim=-1)
            a_norm = a_blk.norm1(a_x)
            a_attn_input = (a_norm * (1 + a_scale) + a_shift) if action_c.dim() == 3 else (
                a_norm * (1 + a_scale.unsqueeze(1)) + a_shift.unsqueeze(1))
            a_q = a_blk.attn.q(a_attn_input)
            a_k = a_blk.attn.k(a_attn_input)
            a_v = a_blk.attn.v(a_attn_input)
            B_a2, N_a2, _ = a_q.shape
            a_q = a_q.view(B_a2, N_a2, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_k = a_k.view(B_a2, N_a2, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_v = a_v.view(B_a2, N_a2, a_blk.attn.num_heads, a_blk.attn.head_dim).transpose(1, 2)
            a_q = a_blk.attn.q_norm(a_q)
            a_k = a_blk.attn.k_norm(a_k)
            a_q, a_k = ae.dec_rope_1d(a_q, a_k, action_pos)
            a_q = a_q.transpose(1, 2).reshape(B_a2, N_a2, -1)
            a_k = a_k.transpose(1, 2).reshape(B_a2, N_a2, -1)
            a_v = a_v.transpose(1, 2).reshape(B_a2, N_a2, -1)

            q_cat = torch.cat([q_v, a_q], dim=1)
            k_cat = torch.cat([k_v, a_k], dim=1)
            v_cat = torch.cat([v_v, a_v], dim=1)
            num_heads_dec = ve.dec_blocks[0].attn.num_heads
            mixed = self._mixed_attention(q_cat, k_cat, v_cat, attn_mask, num_heads_dec)

            mixed_v = mixed[:, :video_len, :]
            mixed_a = mixed[:, video_len:, :]

            v_mod = v_blk.adaln_modulation(video_c)
            _, _, v_gate_msa, v_shift_mlp, v_scale_mlp, v_gate_mlp = v_mod.chunk(6, dim=-1)
            v_out = v_x + v_gate_msa * v_blk.attn.o(mixed_v)
            v_out = v_out + v_gate_mlp * v_blk.mlp(
                v_blk.norm2(v_out) * (1 + v_scale_mlp) + v_shift_mlp if video_c.dim() == 3 else
                v_blk.norm2(v_out) * (1 + v_scale_mlp.unsqueeze(1)) + v_shift_mlp.unsqueeze(1))

            _, _, a_gate_msa, a_shift_mlp, a_scale_mlp, a_gate_mlp = a_mod.chunk(6, dim=-1)
            a_out = a_x + a_gate_msa * a_blk.attn.o(mixed_a)
            a_out = a_out + a_gate_mlp * a_blk.mlp(
                a_blk.norm2(a_out) * (1 + a_scale_mlp) + a_shift_mlp if action_c.dim() == 3 else
                a_blk.norm2(a_out) * (1 + a_scale_mlp.unsqueeze(1)) + a_shift_mlp.unsqueeze(1))
            return v_out, a_out

        for i in range(self.num_dec_blocks):
            if use_gc and self._checkpoint_block_selected(
                self._decoder_block_index(i)
            ):
                video_x, action_x = torch.utils.checkpoint.checkpoint(
                    _block_fn, i, video_x, action_x, use_reentrant=False)
            else:
                video_x, action_x = _block_fn(i, video_x, action_x)

        return video_x, action_x

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------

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
        """Full MoT forward through encoder + decoder.

        Args:
            z_input: [B, S, N, C] video latent input (cond + noisy)
            a_input: [B, S, 3] action input (hist + noisy)
            t_video: [B] video flow time
            t_action: [B] action flow time
            mask_type: "wam" | "wam_joint"
            cmd_emb: optional [B, hidden_dim] driving command token
            ego_emb: optional [B, hidden_dim] ego status token

        Returns:
            video_out: [B, S_pred, N, C]
            action_out: [B, S_pred, 3]
        """
        ve = self.video_expert
        ae = self.action_expert
        B, S_video, N, C = z_input.shape
        S_action = a_input.shape[1]  # total action frames (per-frame, not tubelet)
        S_pred_video = S_video - self.num_hist_frames // self.video_tubelet_size
        S_pred_action = S_action - self.num_hist_frames
        video_num_hist = self.num_hist_frames // self.video_tubelet_size

        # === Build encoder sequences ===
        video_seq, enc_pos, t_emb_base_v, _, _ = self._build_encoder_sequence_video(z_input, t_video)
        action_seq, t_emb_base_a, extra, action_pos = self._build_encoder_sequence_action(
            a_input, t_action, cmd_emb=cmd_emb, ego_emb=ego_emb)
        video_len = video_seq.shape[1]
        action_len = action_seq.shape[1]

        # === Attention mask ===
        mask_builder = {"wam": build_wam_mask, "wam_joint": build_wam_joint_mask}.get(mask_type)
        if mask_builder is None:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        attn_mask = mask_builder(video_len, action_len, self.video_tokens_per_frame,
                                 self.num_hist_frames, z_input.device,
                                 extra_hist_tokens=extra,
                                 num_hist_video_frames=video_num_hist)

        # === Encoder forward ===
        video_seq, action_seq, s_base = self._encoder_forward(
            video_seq, enc_pos, action_seq, action_pos, S_video, N, attn_mask,
            video_num_hist=video_num_hist,
        )

        # === Base prediction (IG, VideoTransformerWithGuidance pattern) ===
        video_out_base = None
        if s_base is not None and hasattr(ve, 'base_final_layer'):
            s_base_out = F.silu(t_emb_base_v + s_base)
            video_out_base = ve.base_final_layer(s_base_out, s_base_out)
            video_out_base = video_out_base.reshape(B, S_pred_video, N, C)

        # === Bridge: encoder output → decoder modulation (RAEv2 pattern) ===
        # Video bridge: only prediction frame tokens (exclude all history frames)
        s_v_noisy = video_seq[:, video_num_hist * N:S_video * N, :]
        video_c = F.silu(t_emb_base_v + s_v_noisy)
        video_c = ve.s_projector(video_c)

        # Action bridge: only prediction steps (skip hist actions + extra tokens)
        s_a_noisy = action_seq[:, ae.num_hist_steps + extra:S_action + extra, :]
        action_c = F.silu(t_emb_base_a + s_a_noisy)
        action_c = ae.s_projector(action_c)

        # === Decoder inputs (prediction frames/steps only) ===
        # Handle action-only inference (no video prediction frames)
        if S_pred_video <= 0:
            action_x = ae.x_embedder(a_input[:, ae.num_hist_steps:, :])
            # Pass-through: no encoder-bridge modulation for action-only
            B_a, N_a, _ = action_x.shape
            dummy_c = torch.zeros(B_a, N_a, ae.dec_hidden_size, device=action_x.device, dtype=action_x.dtype)
            action_out = ae.final_layer(action_x, dummy_c)
            action_out = action_out.reshape(B, S_pred_action, ae.action_dim)
            return torch.zeros(B, 0, N, C, device=z_input.device), action_out, None

        video_x = ve.x_embedder(z_input.reshape(B, S_video * N, C)[:, video_num_hist * N:, :])
        action_x = ae.x_embedder(a_input[:, ae.num_hist_steps:, :])
        action_dec_pos = torch.arange(ae.num_hist_steps, S_action, device=a_input.device)

        dec_pos = ve._get_spacetime_positions(B, S_pred_video, N, z_input.device,
                                              temporal_scale=self.video_tubelet_size)

        # === Decoder forward ===
        video_dec_len = video_x.shape[1]
        action_dec_len = action_x.shape[1]
        dec_mask = build_wam_joint_mask(video_dec_len, action_dec_len,
                                        self.video_tokens_per_frame, 0, z_input.device,
                                        num_hist_video_frames=0)

        video_x, action_x = self._decoder_forward(
            video_x, video_c, dec_pos, action_x, action_c, action_dec_pos,
            S_pred_video, dec_mask,
        )

        # === Final layers ===
        video_out = ve.final_layer(video_x, video_c)
        action_out = ae.final_layer(action_x, action_c)

        video_out = video_out.reshape(B, S_pred_video, N, C)
        return video_out, action_out, video_out_base

    # ------------------------------------------------------------------
    # Video K/V cache for action-only inference
    # ------------------------------------------------------------------

    def prefill_video_cache(
        self, z_hist: torch.Tensor, t_video: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video encoder+decoder and cache per-layer K/V.

        Args:
            z_hist: [B, num_hist, N, C] clean history frames
            t_video: [B] timestep (typically 0 for clean history)

        Returns:
            List of per-layer {k, v} pairs (encoder layers, then decoder layers).
        """
        ve = self.video_expert
        B, S_hist, N_hist, C_hist = z_hist.shape
        video_num_hist = self.num_hist_frames // self.video_tubelet_size

        # Build video encoder sequence
        video_seq, enc_pos, t_emb_base_v, _, _ = self._build_encoder_sequence_video(z_hist, t_video)

        kv_cache = []

        # Process encoder layers, cache K/V
        for i in range(self.num_enc_blocks):
            v_blk = ve.enc_blocks[i]
            q_v, k_v, v_v, _ = _build_encoder_block_qkv(v_blk, video_seq, ve.enc_rope, enc_pos)

            # Video self-attention only (no action)
            B_v, N_v, _ = q_v.shape
            q_v_4d = q_v.view(B_v, N_v, v_blk.attn.num_heads, -1).transpose(1, 2)
            k_v_4d = k_v.view(B_v, N_v, v_blk.attn.num_heads, -1).transpose(1, 2)
            v_v_4d = v_v.view(B_v, N_v, v_blk.attn.num_heads, -1).transpose(1, 2)
            out = F.scaled_dot_product_attention(q_v_4d, k_v_4d, v_v_4d)
            out = out.transpose(1, 2).reshape(B_v, N_v, -1)

            video_seq = video_seq + v_blk.attn.o(out)
            video_seq = video_seq + v_blk.mlp(v_blk.norm2(video_seq))

            kv_cache.append({"k": k_v, "v": v_v})

        # Bridge and decoder (also cached)
        s_v_noisy = video_seq[:, video_num_hist * N_hist:S_hist * N_hist, :]
        video_c = F.silu(t_emb_base_v + s_v_noisy)
        video_c = ve.s_projector(video_c)

        S_pred_video = S_hist - video_num_hist
        if S_pred_video <= 0:
            # No prediction frames to decode (pure history prefill)
            kv_cache.append({"_decoder_meta": {"S_hist": S_hist, "N_hist": N_hist}})
            return kv_cache
        video_x = ve.x_embedder(z_hist.reshape(B, S_hist * N_hist, C_hist)[:, self.num_hist_frames * N_hist:, :])
        dec_pos = ve._get_spacetime_positions(B, S_pred_video, N_hist, z_hist.device)

        # Store decoder metadata for reconstruction
        kv_cache.append({
            "_decoder_meta": {
                "video_c_shape": video_c.shape,
                "video_c_dtype": video_c.dtype,
                "video_c": video_c.detach().cpu(),
                "dec_pos_shape": dec_pos.shape,
                "dec_pos": dec_pos.detach().cpu(),
                "video_x_shape": video_x.shape,
                "S_hist": S_hist,
                "N_hist": N_hist,
            }
        })

        for i in range(self.num_dec_blocks):
            v_blk = ve.dec_blocks[i]
            q_v, k_v, v_v, _, _, _ = _build_decoder_block_qkv(v_blk, video_x, video_c, ve.dec_rope, dec_pos)

            B_v2, N_v2, _ = q_v.shape
            q_v_4d = q_v.view(B_v2, N_v2, v_blk.attn.num_heads, -1).transpose(1, 2)
            k_v_4d = k_v.view(B_v2, N_v2, v_blk.attn.num_heads, -1).transpose(1, 2)
            v_v_4d = v_v.view(B_v2, N_v2, v_blk.attn.num_heads, -1).transpose(1, 2)
            out = F.scaled_dot_product_attention(q_v_4d, k_v_4d, v_v_4d)
            out = out.transpose(1, 2).reshape(B_v2, N_v2, -1)

            v_mod = v_blk.adaln_modulation(video_c)
            _, _, v_gate_msa, v_shift_mlp, v_scale_mlp, v_gate_mlp = v_mod.chunk(6, dim=-1)
            video_x = video_x + v_gate_msa * v_blk.attn.o(out)
            video_x = video_x + v_gate_mlp * v_blk.mlp(
                v_blk.norm2(video_x) * (1 + v_scale_mlp) + v_shift_mlp if video_c.dim() == 3 else
                v_blk.norm2(video_x) * (1 + v_scale_mlp.unsqueeze(1)) + v_shift_mlp.unsqueeze(1)
            )

            kv_cache.append({"k": k_v, "v": v_v})

        return kv_cache
