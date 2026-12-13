"""DDT-style DiT for I2V with 3D RoPE, REPA projector, and IG support.

Follows RAEv2 ``thirdparty/RAEv2/src/stage2/models/DDT.py`` architecture,
adapted for I2V (multi-frame) with 3D rotary position embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .transformer_layers import RMSNorm, WanSelfAttention, SwiGLUFFN
from .rope3d import RotaryPositionEmbedding3D, PositionGetter3D


# ---------------------------------------------------------------------------
# Gaussian Fourier timestep embedding (RAEv2 model_utils)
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
        base_embed = self.mlp(t_embed).unsqueeze(1)  # [B, 1, D]
        tokens = base_embed + self.learnable_tokens   # [B, n_tokens, D]
        if return_base_embed:
            return base_embed, tokens
        return tokens


# ---------------------------------------------------------------------------
# DDT building blocks
# ---------------------------------------------------------------------------

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class DDTEncoderBlock(nn.Module):
    """Pre-norm self-attention + SwiGLU FFN, no AdaLN (RAEv2 DDTEncoderBlock)."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = WanSelfAttention(hidden_size, num_heads=num_heads, qk_norm=True)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))

    def forward(self, x: torch.Tensor, rope: nn.Module, pos: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope, pos)
        x = x + self.mlp(self.norm2(x))
        return x


class DDTDecoderBlock(nn.Module):
    """Pre-norm self-attn + SwiGLU FFN with AdaLN modulation from encoder (RAEv2 DDTDecoderBlock)."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = WanSelfAttention(hidden_size, num_heads=num_heads, qk_norm=True)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope: nn.Module, pos: torch.Tensor) -> torch.Tensor:
        mod = self.adaln_modulation(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), rope, pos,
        )
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp),
        )
        return x


class DDTFinalLayer(nn.Module):
    """AdaLN-modulated final projection (RAEv2 DDTFinalLayer)."""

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
# VideoTransformer — main I2V model (RAEv2 DiTwDDTHead adapted for video)
# ---------------------------------------------------------------------------

class VideoTransformer(nn.Module):
    """DDT-style I2V model with encoder-decoder architecture and 3D RoPE.

    Encoder processes all frames (cond + noisy) → produces modulation signals
    for noisy frame positions only.  Decoder processes noisy frames modulated
    by encoder output → predicts clean latents.
    """

    def __init__(
        self,
        latent_dim: int = 1024,
        enc_hidden_size: int = 1024,
        dec_hidden_size: int = 2048,
        enc_depth: int = 20,
        dec_depth: int = 2,
        enc_num_heads: int = 16,
        dec_num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_t_tokens: int = 4,
        rope_freq_t: float = 100.0,
        rope_freq_h: float = 100.0,
        rope_freq_w: float = 100.0,
        encoder_input_size: tuple = (272, 480),
        patch_size: int = 16,
        gradient_checkpointing: bool = True,
        # REPA
        enable_repa: bool = False,
        repa_layer_depth: int = 8,
        repa_proj_dim: int | None = None,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc_hidden_size = enc_hidden_size
        self.dec_hidden_size = dec_hidden_size
        self.num_enc_blocks = enc_depth
        self.num_dec_blocks = dec_depth
        input_h, input_w = encoder_input_size
        self.patch_h = input_h // patch_size
        self.patch_w = input_w // patch_size
        self.num_patches = self.patch_h * self.patch_w

        # Patch embedders (1×1 — latents are already patch tokens)
        self.s_embedder = nn.Linear(latent_dim, enc_hidden_size, bias=True)
        self.x_embedder = nn.Linear(latent_dim, dec_hidden_size, bias=True)
        self.s_projector = (
            nn.Linear(enc_hidden_size, dec_hidden_size, bias=True)
            if enc_hidden_size != dec_hidden_size else nn.Identity()
        )

        # Gaussian Fourier timestep embedding (RAEv2-style)
        self.t_embedder = GaussianFourierEmbedding(enc_hidden_size, n_tokens=num_t_tokens)

        # Encoder blocks (no AdaLN)
        self.enc_blocks = nn.ModuleList([
            DDTEncoderBlock(enc_hidden_size, enc_num_heads, mlp_ratio)
            for _ in range(enc_depth)
        ])
        # Decoder blocks (AdaLN from encoder output)
        self.dec_blocks = nn.ModuleList([
            DDTDecoderBlock(dec_hidden_size, dec_num_heads, mlp_ratio)
            for _ in range(dec_depth)
        ])

        self.final_layer = DDTFinalLayer(dec_hidden_size, latent_dim)

        # 3D RoPE
        self.enc_rope = RotaryPositionEmbedding3D(
            freq_t=rope_freq_t, freq_h=rope_freq_h, freq_w=rope_freq_w,
        )
        self.dec_rope = RotaryPositionEmbedding3D(
            freq_t=rope_freq_t, freq_h=rope_freq_h, freq_w=rope_freq_w,
        )
        self.pos_getter = PositionGetter3D()

        # REPA
        self.enable_repa = enable_repa
        self.repa_layer_depth = repa_layer_depth
        if enable_repa:
            self.repa_projector = nn.Linear(enc_hidden_size, repa_proj_dim or latent_dim, bias=True)

        self.gradient_checkpointing = gradient_checkpointing
        self.initialize_weights()

    def initialize_weights(self):
        # Patch embedders
        nn.init.xavier_uniform_(self.s_embedder.weight)
        nn.init.constant_(self.s_embedder.bias, 0)
        nn.init.xavier_uniform_(self.x_embedder.weight)
        nn.init.constant_(self.x_embedder.bias, 0)
        if isinstance(self.s_projector, nn.Linear):
            nn.init.xavier_uniform_(self.s_projector.weight)
            nn.init.constant_(self.s_projector.bias, 0)

        # t_embedder MLP: Normal(0, 0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out AdaLN in decoder blocks
        for blk in self.dec_blocks:
            nn.init.constant_(blk.adaln_modulation[-1].weight, 0)
            nn.init.constant_(blk.adaln_modulation[-1].bias, 0)

        # Zero-out final layer
        nn.init.constant_(self.final_layer.adaln_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaln_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # REPA
        if self.enable_repa:
            nn.init.xavier_uniform_(self.repa_projector.weight)
            nn.init.constant_(self.repa_projector.bias, 0)

    # ------------------------------------------------------------------
    # Position helpers
    # ------------------------------------------------------------------

    def _get_spacetime_positions(self, B: int, S: int, N: int, device: torch.device,
                                   temporal_scale: int = 1) -> torch.Tensor:
        grid_tokens = self.num_patches
        pos_grid = self.pos_getter(B, S, self.patch_h, self.patch_w, device)
        if temporal_scale != 1:
            pos_grid = pos_grid.clone()
            pos_grid[:, :, 0] *= temporal_scale
        if N == grid_tokens:
            return pos_grid
        extra = N - grid_tokens
        pos_grid = pos_grid.view(B, S, grid_tokens, 3)
        if extra > 0:
            extra_pos = torch.zeros(B, S, extra, 3, device=device, dtype=pos_grid.dtype)
            pos_grid = torch.cat([pos_grid, extra_pos], dim=2)
        return pos_grid.view(B, S * N, 3)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, z: torch.Tensor, t: torch.Tensor, return_intermediate: bool = False):
        """
        Args:
            z: [B, S, N, C] — concat([z_cond, z_noisy])
            t: [B] — flow time
        Returns:
            output: [B, S-1, N, C]
        """
        B, S, N, C = z.shape
        z_flat = z.reshape(B, S * N, C)
        N_noisy = (S - 1) * N

        # ---- Encoder (all frames for context, only noisy for bridge) ----
        s = self.s_embedder(z_flat)  # [B, S*N, enc_hidden]
        t_emb_base, t_tokens = self.t_embedder(t, return_base_embed=True)
        # t_emb_base: [B, 1, enc_hidden], t_tokens: [B, num_t, enc_hidden]

        seq = torch.cat([s, t_tokens], dim=1)  # [B, S*N + num_t, enc_hidden]
        enc_pos = self._get_spacetime_positions(B, S, N, z.device)
        t_zero = torch.zeros(B, t_tokens.shape[1], 3, device=z.device, dtype=enc_pos.dtype)
        enc_pos = torch.cat([enc_pos, t_zero], dim=1)

        zt_intermediate = None
        for i, blk in enumerate(self.enc_blocks):
            if self.gradient_checkpointing and self.training:
                seq = checkpoint(blk, seq, self.enc_rope, enc_pos, use_reentrant=False)
            else:
                seq = blk(seq, self.enc_rope, enc_pos)
            if return_intermediate and self.enable_repa and (i + 1) == self.repa_layer_depth:
                zt_intermediate = self.repa_projector(seq[:, N:S * N, :])

        # Bridge: noisy-frame encoder features + raw timestep (RAEv2 pattern)
        s_noisy = seq[:, N:S * N, :]  # [B, N_noisy, enc_hidden]
        c = F.silu(t_emb_base + s_noisy)  # [B, N_noisy, enc_hidden]
        c = self.s_projector(c)  # [B, N_noisy, dec_hidden]

        # ---- Decoder (noisy frames only) ----
        x = self.x_embedder(z_flat[:, N:, :])  # [B, N_noisy, dec_hidden]
        dec_pos = self._get_spacetime_positions(B, S - 1, N, z.device)

        for blk in self.dec_blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, c, self.dec_rope, dec_pos, use_reentrant=False)
            else:
                x = blk(x, c, self.dec_rope, dec_pos)

        x = self.final_layer(x, c)  # [B, N_noisy, C]
        out = x.reshape(B, S - 1, N, C)

        if return_intermediate:
            return out, zt_intermediate
        return out


# ---------------------------------------------------------------------------
# VideoTransformerWithGuidance — VideoTransformer with Internal Guidance (RAEv2 DiTwDDTHeadIG)
# ---------------------------------------------------------------------------

class VideoTransformerWithGuidance(VideoTransformer):
    """DDT with Internal Guidance: outputs both full and base predictions.

    At ``base_model_depth``, extracts intermediate features for a shallow
    (base) prediction via a separate final layer.
    """

    def __init__(self, base_model_depth: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.base_model_depth = base_model_depth

        self.base_final_layer = DDTFinalLayer(self.enc_hidden_size, self.latent_dim)
        nn.init.constant_(self.base_final_layer.adaln_modulation[-1].weight, 0)
        nn.init.constant_(self.base_final_layer.adaln_modulation[-1].bias, 0)
        nn.init.constant_(self.base_final_layer.linear.weight, 0)
        nn.init.constant_(self.base_final_layer.linear.bias, 0)

    def forward(self, z: torch.Tensor, t: torch.Tensor, return_intermediate: bool = False):
        B, S, N, C = z.shape
        z_flat = z.reshape(B, S * N, C)
        N_noisy = (S - 1) * N

        # ---- Encoder ----
        s = self.s_embedder(z_flat)
        t_emb_base, t_tokens = self.t_embedder(t, return_base_embed=True)
        seq = torch.cat([s, t_tokens], dim=1)
        enc_pos = self._get_spacetime_positions(B, S, N, z.device)
        t_zero = torch.zeros(B, t_tokens.shape[1], 3, device=z.device, dtype=enc_pos.dtype)
        enc_pos = torch.cat([enc_pos, t_zero], dim=1)

        zt_intermediate = None
        s_base = None

        for i, blk in enumerate(self.enc_blocks):
            if self.gradient_checkpointing and self.training:
                seq = checkpoint(blk, seq, self.enc_rope, enc_pos, use_reentrant=False)
            else:
                seq = blk(seq, self.enc_rope, enc_pos)

            if return_intermediate and self.enable_repa and (i + 1) == self.repa_layer_depth:
                zt_intermediate = self.repa_projector(seq[:, N:S * N, :])

            if (i + 1) == self.base_model_depth:
                s_base = seq[:, N:S * N, :]  # noisy frames only

        # ---- Base prediction (shallow, noisy frames only) ----
        s_base_out = F.silu(t_emb_base + s_base)
        out_base = self.base_final_layer(s_base_out, s_base_out)
        out_base = out_base.reshape(B, S - 1, N, C)

        # ---- Full prediction (deep) ----
        s_noisy = seq[:, N:S * N, :]
        c = F.silu(t_emb_base + s_noisy)
        c = self.s_projector(c)

        x = self.x_embedder(z_flat[:, N:, :])
        dec_pos = self._get_spacetime_positions(B, S - 1, N, z.device)
        for blk in self.dec_blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, c, self.dec_rope, dec_pos, use_reentrant=False)
            else:
                x = blk(x, c, self.dec_rope, dec_pos)

        x = self.final_layer(x, c)
        out_full = x.reshape(B, S - 1, N, C)

        if return_intermediate:
            return (out_full, out_base), zt_intermediate
        return out_full, out_base
