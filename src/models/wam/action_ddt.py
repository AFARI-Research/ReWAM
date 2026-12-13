"""Action Expert: DDT encoder-decoder for action (dx, dy, dyaw) denoising.

Same VideoTransformer architecture as Video Expert, but with:
- 1D RoPE (not 3D)
- Cross-dim attention: Q/K/V project to video expert's attention space for MoT
- Weight initialization from Video DDT via interpolation
- No IG (simplified, can be added later)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .transformer_layers import RMSNorm, SwiGLUFFN


# ---------------------------------------------------------------------------
# Gaussian Fourier timestep embedding (same as video_transformer.py)
# ---------------------------------------------------------------------------

class GaussianFourierEmbedding(nn.Module):
    """Random Fourier feature timestep embedding with learnable tokens."""

    def __init__(self, hidden_size: int, n_tokens: int = 4, embedding_size: int = 256, scale: float = 1.0):
        super().__init__()
        self.W = nn.Parameter(torch.normal(0, scale, (embedding_size,)), requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size * 2, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.learnable_tokens = nn.Parameter(
            torch.randn(n_tokens, hidden_size) / hidden_size ** 0.5
        )

    def forward(self, t: torch.Tensor, return_base_embed: bool = False):
        t = t[:, None] * self.W[None, :] * 2 * torch.pi
        t_embed = torch.cat([torch.sin(t), torch.cos(t)], dim=-1)
        base_embed = self.mlp(t_embed).unsqueeze(1)
        tokens = base_embed + self.learnable_tokens
        if return_base_embed:
            return base_embed, tokens
        return tokens


# ---------------------------------------------------------------------------
# 1D RoPE for action tokens
# ---------------------------------------------------------------------------

class RotaryPositionEmbedding1D(nn.Module):
    """1D RoPE for temporal positions."""

    def __init__(self, freq: float = 100.0):
        super().__init__()
        self.freq = freq

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply 1D RoPE to q, k along temporal axis.

        Args:
            q: [B, num_heads, seq_len, head_dim]
            k: [B, num_heads, seq_len, head_dim]
            positions: number of consecutive timesteps, or explicit positions [seq_len]
        """
        seq_len = q.shape[2]
        head_dim = q.shape[-1]
        device = q.device
        rope_dim = head_dim - (head_dim % 2)

        freqs = 1.0 / (self.freq ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
        if isinstance(positions, int):
            if positions != seq_len:
                raise ValueError(f"RoPE sequence length mismatch: {positions} != {seq_len}")
            t = torch.arange(positions, device=device, dtype=torch.float32)
        else:
            if positions.ndim != 1 or positions.numel() != seq_len:
                raise ValueError(f"Expected {seq_len} RoPE positions, got {tuple(positions.shape)}")
            t = positions.to(device=device, dtype=torch.float32)
        freqs = torch.outer(t, freqs)  # [seq_len, rope_dim//2]
        cos = freqs.cos().view(1, 1, seq_len, -1)
        sin = freqs.sin().view(1, 1, seq_len, -1)

        def rotate(x):
            x_rot = x[:, :, :, :rope_dim]
            x_pass = x[:, :, :, rope_dim:]
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x_pass], dim=-1)

        return rotate(q), rotate(k)


# ---------------------------------------------------------------------------
# Cross-dim self-attention (attention-space alignment for MoT)
# ---------------------------------------------------------------------------

class CrossDimSelfAttention(nn.Module):
    """Self-attention where Q/K/V project to ``attn_dim`` for MoT compatibility.

    The token hidden dim and attention space dim can differ.  Q/K/V all project
    to ``attn_dim`` so that different experts can share mixed attention.  O
    projects back to ``dim``.
    """

    def __init__(self, dim: int, num_heads: int, attn_dim: int, qk_norm: bool = True):
        super().__init__()
        assert attn_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads

        self.q = nn.Linear(dim, attn_dim, bias=True)
        self.k = nn.Linear(dim, attn_dim, bias=True)
        self.v = nn.Linear(dim, attn_dim, bias=True)
        self.o = nn.Linear(attn_dim, dim, bias=True)

        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, rope_1d: RotaryPositionEmbedding1D | None = None,
                positions: int | torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = x.shape

        q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope_1d is not None:
            q, k = rope_1d(q, k, positions)

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, self.num_heads * self.head_dim)
        return self.o(x)


# ---------------------------------------------------------------------------
# DDT building blocks (adapted for action)
# ---------------------------------------------------------------------------

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ActionDDTEncoderBlock(nn.Module):
    """Pre-norm self-attn + SwiGLU FFN, no AdaLN, with cross-dim attention."""

    def __init__(self, hidden_size: int, num_heads: int, attn_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = CrossDimSelfAttention(hidden_size, num_heads=num_heads, attn_dim=attn_dim, qk_norm=True)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))

    def forward(self, x: torch.Tensor, rope_1d: RotaryPositionEmbedding1D,
                positions: int | torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_1d, positions)
        x = x + self.mlp(self.norm2(x))
        return x


class ActionDDTDecoderBlock(nn.Module):
    """Pre-norm self-attn + SwiGLU FFN with AdaLN modulation from encoder output."""

    def __init__(self, hidden_size: int, num_heads: int, attn_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = CrossDimSelfAttention(hidden_size, num_heads=num_heads, attn_dim=attn_dim, qk_norm=True)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope_1d: RotaryPositionEmbedding1D,
                positions: int | torch.Tensor) -> torch.Tensor:
        mod = self.adaln_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), rope_1d, positions,
        )
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp),
        )
        return x


class ActionDDTFinalLayer(nn.Module):
    """AdaLN-modulated final projection."""

    def __init__(self, hidden_size: int, out_dim: int):
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_dim, bias=True)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if len(c.shape) < len(x.shape):
            c = c.unsqueeze(1)
        shift, scale = self.adaln_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        x = self.linear(x)
        return x


# ---------------------------------------------------------------------------
# ActionDDT — main action expert
# ---------------------------------------------------------------------------

class ActionDDT(nn.Module):
    """DDT-style Action Expert for flow-matching action denoising.

    Architecture matches Video Expert (VideoTransformer) for MoT layer-by-layer coupling,
    but uses:
    - Smaller hidden sizes (enc_hidden, dec_hidden)
    - Cross-dim attention (Q/K/V project to video attention space)
    - 1D RoPE (not 3D)
    - No IG (simplified)
    """

    def __init__(
        self,
        action_dim: int = 3,
        input_dim: int | None = None,  # action_encoder output dim; defaults to action_dim
        enc_hidden_size: int = 512,
        dec_hidden_size: int = 1024,
        enc_depth: int = 12,
        dec_depth: int = 2,
        enc_num_heads: int = 16,
        dec_num_heads: int = 16,
        enc_attn_dim: int = 1024,   # must match video enc_hidden_size
        dec_attn_dim: int = 2048,   # must match video dec_hidden_size
        mlp_ratio: float = 4.0,
        num_t_tokens: int = 4,
        num_hist_steps: int = 4,    # number of clean history steps
        rope_freq_t: float = 100.0,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.input_dim = input_dim if input_dim is not None else action_dim
        self.enc_hidden_size = enc_hidden_size
        self.dec_hidden_size = dec_hidden_size
        self.enc_attn_dim = enc_attn_dim
        self.dec_attn_dim = dec_attn_dim
        self.num_enc_blocks = enc_depth
        self.num_dec_blocks = dec_depth
        self.num_hist_steps = num_hist_steps

        # Embedders
        self.s_embedder = nn.Linear(self.input_dim, enc_hidden_size, bias=True)
        self.x_embedder = nn.Linear(self.input_dim, dec_hidden_size, bias=True)
        self.s_projector = (
            nn.Linear(enc_hidden_size, dec_hidden_size, bias=True)
            if enc_hidden_size != dec_hidden_size else nn.Identity()
        )

        self.t_embedder = GaussianFourierEmbedding(enc_hidden_size, n_tokens=num_t_tokens)

        # Encoder blocks
        self.enc_blocks = nn.ModuleList([
            ActionDDTEncoderBlock(enc_hidden_size, enc_num_heads, enc_attn_dim, mlp_ratio)
            for _ in range(enc_depth)
        ])

        # Decoder blocks
        self.dec_blocks = nn.ModuleList([
            ActionDDTDecoderBlock(dec_hidden_size, dec_num_heads, dec_attn_dim, mlp_ratio)
            for _ in range(dec_depth)
        ])

        self.final_layer = ActionDDTFinalLayer(dec_hidden_size, action_dim)

        # 1D RoPE
        self.enc_rope_1d = RotaryPositionEmbedding1D(freq=rope_freq_t)
        self.dec_rope_1d = RotaryPositionEmbedding1D(freq=rope_freq_t)

        self.gradient_checkpointing = gradient_checkpointing
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.xavier_uniform_(self.s_embedder.weight)
        nn.init.constant_(self.s_embedder.bias, 0)
        nn.init.xavier_uniform_(self.x_embedder.weight)
        nn.init.constant_(self.x_embedder.bias, 0)
        if isinstance(self.s_projector, nn.Linear):
            nn.init.xavier_uniform_(self.s_projector.weight)
            nn.init.constant_(self.s_projector.bias, 0)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for blk in self.dec_blocks:
            nn.init.constant_(blk.adaln_modulation[-1].weight, 0)
            nn.init.constant_(blk.adaln_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaln_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaln_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def init_from_video_ddt(self, video_ddt, alpha: float | None = None):
        """Initialize weights from a trained Video DDT (VideoTransformer) via interpolation.

        Only copies encoder/decoder attention and FFN weights where shapes
        match.  Cross-dim Q/K/V/O projections are interpolated linearly.
        """
        if alpha is None:
            alpha = math.sqrt(video_ddt.enc_hidden_size / self.enc_hidden_size)

        def _interp_linear(src_weight, src_bias, tgt_linear):
            """Linearly interpolate Linear weights: (out_src, in_src) → (out_tgt, in_tgt)."""
            tgt_out, tgt_in = tgt_linear.weight.shape
            src_out, src_in = src_weight.shape
            if (tgt_out, tgt_in) == (src_out, src_in):
                tgt_linear.weight.data.copy_(src_weight * alpha)
                if src_bias is not None and tgt_linear.bias is not None:
                    tgt_linear.bias.data.copy_(src_bias * alpha)
            else:
                # Interpolate both dimensions
                src_w = src_weight.float()
                interp_w = F.interpolate(
                    src_w.unsqueeze(0).unsqueeze(0),
                    size=(tgt_out, tgt_in),
                    mode='bilinear', align_corners=False,
                ).squeeze(0).squeeze(0)
                tgt_linear.weight.data.copy_(interp_w * alpha)
                if src_bias is not None and tgt_linear.bias is not None:
                    interp_b = F.interpolate(
                        src_bias.float().view(1, 1, -1, 1),
                        size=(tgt_out, 1), mode='bilinear', align_corners=False,
                    ).squeeze()
                    tgt_linear.bias.data.copy_(interp_b * alpha)

        # Copy s_embedder (interpolate)
        _interp_linear(video_ddt.s_embedder.weight, video_ddt.s_embedder.bias, self.s_embedder)
        _interp_linear(video_ddt.x_embedder.weight, video_ddt.x_embedder.bias, self.x_embedder)
        if isinstance(self.s_projector, nn.Linear):
            _interp_linear(video_ddt.s_projector.weight, video_ddt.s_projector.bias, self.s_projector)

        # Copy t_embedder (interpolate MLP layers, bilinear for learnable_tokens)
        _interp_linear(video_ddt.t_embedder.mlp[0].weight, video_ddt.t_embedder.mlp[0].bias,
                       self.t_embedder.mlp[0])
        _interp_linear(video_ddt.t_embedder.mlp[2].weight, video_ddt.t_embedder.mlp[2].bias,
                       self.t_embedder.mlp[2])
        # learnable_tokens: [n_tokens, src_hidden] → [n_tokens, tgt_hidden]
        src_tok = video_ddt.t_embedder.learnable_tokens.float()
        if src_tok.shape[1] != self.enc_hidden_size:
            interp_tok = F.interpolate(
                src_tok.T.unsqueeze(0).unsqueeze(0),  # [1, 1, src_hidden, n_tokens]
                size=(self.enc_hidden_size, src_tok.shape[0]),
                mode='bilinear', align_corners=False,
            ).squeeze(0).squeeze(0).T  # [n_tokens, tgt_hidden]
            self.t_embedder.learnable_tokens.data.copy_(interp_tok * alpha)
        else:
            self.t_embedder.learnable_tokens.data.copy_(src_tok * alpha)

        # Copy encoder blocks (attention Q/K/V/O all interpolated)
        for i in range(min(self.num_enc_blocks, video_ddt.num_enc_blocks)):
            src_blk = video_ddt.enc_blocks[i]
            tgt_blk = self.enc_blocks[i]
            # Attention projections
            for src_qkv, tgt_qkv in [
                (src_blk.attn.q, tgt_blk.attn.q),
                (src_blk.attn.k, tgt_blk.attn.k),
                (src_blk.attn.v, tgt_blk.attn.v),
                (src_blk.attn.o, tgt_blk.attn.o),
            ]:
                _interp_linear(src_qkv.weight, src_qkv.bias, tgt_qkv)
            # FFN
            _interp_linear(src_blk.mlp.w1.weight, src_blk.mlp.w1.bias, tgt_blk.mlp.w1)
            _interp_linear(src_blk.mlp.w2.weight, src_blk.mlp.w2.bias, tgt_blk.mlp.w2)
            _interp_linear(src_blk.mlp.w3.weight, src_blk.mlp.w3.bias, tgt_blk.mlp.w3)

        # Copy decoder blocks
        for i in range(min(self.num_dec_blocks, video_ddt.num_dec_blocks)):
            src_blk = video_ddt.dec_blocks[i]
            tgt_blk = self.dec_blocks[i]
            for src_qkv, tgt_qkv in [
                (src_blk.attn.q, tgt_blk.attn.q),
                (src_blk.attn.k, tgt_blk.attn.k),
                (src_blk.attn.v, tgt_blk.attn.v),
                (src_blk.attn.o, tgt_blk.attn.o),
            ]:
                _interp_linear(src_qkv.weight, src_qkv.bias, tgt_qkv)
            _interp_linear(src_blk.mlp.w1.weight, src_blk.mlp.w1.bias, tgt_blk.mlp.w1)
            _interp_linear(src_blk.mlp.w2.weight, src_blk.mlp.w2.bias, tgt_blk.mlp.w2)
            _interp_linear(src_blk.mlp.w3.weight, src_blk.mlp.w3.bias, tgt_blk.mlp.w3)

        # AdaLN modulation stays zeroed (same as video init)
        # final_layer stays zeroed

    def forward(self, a: torch.Tensor, t: torch.Tensor):
        """
        Args:
            a: [B, S, action_dim] — concat([a_hist (clean), a_noisy])
            t: [B] — flow time
        Returns:
            output: [B, S_pred, action_dim] — only prediction steps
        """
        B, S, _ = a.shape
        S_pred = S - self.num_hist_steps  # only noisy steps

        # ---- Encoder (all steps + t_tokens) ----
        s = self.s_embedder(a)
        t_emb_base, t_tokens = self.t_embedder(t, return_base_embed=True)

        seq = torch.cat([s, t_tokens], dim=1)
        enc_seq_len = S + t_tokens.shape[1]
        enc_positions = torch.arange(enc_seq_len, device=a.device)
        for blk in self.enc_blocks:
            if self.gradient_checkpointing and self.training:
                seq = checkpoint(blk, seq, self.enc_rope_1d, enc_positions, use_reentrant=False)
            else:
                seq = blk(seq, self.enc_rope_1d, enc_positions)

        # Bridge: only prediction steps + raw timestep (matching VideoTransformer pattern)
        s_noisy = seq[:, self.num_hist_steps:S, :]
        c = F.silu(t_emb_base + s_noisy)
        c = self.s_projector(c)

        # ---- Decoder (prediction steps only) ----
        x = self.x_embedder(a[:, self.num_hist_steps:, :])
        dec_positions = torch.arange(self.num_hist_steps, S, device=a.device)
        for blk in self.dec_blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, c, self.dec_rope_1d, dec_positions, use_reentrant=False)
            else:
                x = blk(x, c, self.dec_rope_1d, dec_positions)

        x = self.final_layer(x, c)
        return x
