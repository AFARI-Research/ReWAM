"""Condition encoders for driving command and ego status.

Reference: ``ActionEncoder`` in action_encoder.py — same Fourier + MLP + 1D RoPE
pattern, but outputs a single token with RoPE at a fixed temporal position
(default: last history frame, position = num_hist_frames - 1 = 3).
"""

from __future__ import annotations

import torch
import torch.nn as nn


DEFAULT_EGO_STATUS_MEAN = (4.743507, -0.049458, -0.032625, 0.124292)
DEFAULT_EGO_STATUS_STD = (3.168489, 0.093259, 0.778593, 0.660646)
DEFAULT_EGO_STATUS_CLIP = 5.0


def _build_rope_cache(hidden_dim: int, rope_freq: float, max_steps: int):
    rope_dim = hidden_dim if hidden_dim % 2 == 0 else hidden_dim - 1
    freqs = 1.0 / (rope_freq ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    t = torch.arange(max_steps, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs), rope_dim


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position: int) -> torch.Tensor:
    """Apply 1D RoPE to a single-timestep batch of tokens at *position*."""
    # x: [B, D], cos/sin: [max_steps, rope_dim//2]
    c = cos[position:position + 1, :].unsqueeze(0)  # [1, 1, rope_dim//2]
    s = sin[position:position + 1, :].unsqueeze(0)
    rope_d = c.shape[2] * 2
    x_rot = x[:, :rope_d]
    x_pass = x[:, rope_d:]
    x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
    r1 = x1 * c.squeeze(1) - x2 * s.squeeze(1)
    r2 = x2 * c.squeeze(1) + x1 * s.squeeze(1)
    x_rotated = torch.stack([r1, r2], dim=-1).flatten(-2)
    return torch.cat([x_rotated, x_pass], dim=-1)


class CommandEncoder(nn.Module):
    """Encode one-hot driving command [4] → hidden_dim token.

    Each command component gets its own Fourier embedding → small MLP.
    Results are concatenated and projected to ``hidden_dim``, then 1D RoPE
    is applied at a fixed temporal position.
    """

    def __init__(
        self,
        cmd_dim: int = 4,
        hidden_dim: int = 512,
        fourier_dim: int = 128,
        rope_freq: float = 100.0,
        max_steps: int = 32,
    ):
        super().__init__()
        self.cmd_dim = cmd_dim
        self.hidden_dim = hidden_dim
        self.fourier_dim = fourier_dim
        sub_dim = hidden_dim // cmd_dim

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, sub_dim),
                nn.SiLU(),
                nn.Linear(sub_dim, sub_dim),
            )
            for _ in range(cmd_dim)
        ])

        cat_dim = sub_dim * cmd_dim
        self.final_proj = nn.Linear(cat_dim, hidden_dim) if cat_dim != hidden_dim else nn.Identity()

        cos, sin, rope_dim = _build_rope_cache(hidden_dim, rope_freq, max_steps)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, cmd: torch.Tensor, position: int = 3) -> torch.Tensor:
        """
        Args:
            cmd: [B, cmd_dim] one-hot driving command.
            position: temporal RoPE position.

        Returns:
            [B, hidden_dim]
        """
        B = cmd.shape[0]
        half = self.fourier_dim // 2
        freqs = 100.0 ** (torch.arange(half, dtype=torch.float32, device=cmd.device) / half)
        freqs = freqs.view(1, 1, half)

        tokens = []
        for i in range(self.cmd_dim):
            comp = cmd[:, i:i + 1]  # [B, 1]
            emb = comp.unsqueeze(-1) * freqs  # [B, 1, half]
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # [B, 1, fourier_dim]
            proj = self.projectors[i](emb.squeeze(1))  # [B, sub_dim]
            tokens.append(proj)

        x = self.final_proj(torch.cat(tokens, dim=-1))  # [B, hidden_dim]
        return _apply_rope_single(x, self.rope_cos, self.rope_sin, position)


class EgoStatusEncoder(nn.Module):
    """Encode ego status [vx, vy, ax, ay] → hidden_dim token.

    Follows the same Fourier + MLP + 1D RoPE pattern as ``CommandEncoder``.
    Velocity and acceleration are normalized before Fourier embedding.
    """

    def __init__(
        self,
        ego_dim: int = 4,
        hidden_dim: int = 512,
        fourier_dim: int = 128,
        rope_freq: float = 100.0,
        max_steps: int = 32,
        normalize: bool = True,
        mean: tuple[float, ...] = DEFAULT_EGO_STATUS_MEAN,
        std: tuple[float, ...] = DEFAULT_EGO_STATUS_STD,
        clip: float | None = DEFAULT_EGO_STATUS_CLIP,
    ):
        super().__init__()
        self.ego_dim = ego_dim
        self.hidden_dim = hidden_dim
        self.fourier_dim = fourier_dim
        self.normalize = normalize
        self.clip = clip

        mean_tensor = torch.as_tensor(mean, dtype=torch.float32)
        std_tensor = torch.as_tensor(std, dtype=torch.float32)
        if mean_tensor.shape != (ego_dim,) or std_tensor.shape != (ego_dim,):
            raise ValueError(f"Ego status mean/std must have shape ({ego_dim},)")
        if torch.any(std_tensor <= 0):
            raise ValueError("Ego status std values must be positive")
        if clip is not None and clip <= 0:
            raise ValueError("Ego status clip must be positive or None")
        self.register_buffer("input_mean", mean_tensor)
        self.register_buffer("input_std", std_tensor)

        sub_dim = hidden_dim // ego_dim

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, sub_dim),
                nn.SiLU(),
                nn.Linear(sub_dim, sub_dim),
            )
            for _ in range(ego_dim)
        ])

        cat_dim = sub_dim * ego_dim
        self.final_proj = nn.Linear(cat_dim, hidden_dim) if cat_dim != hidden_dim else nn.Identity()

        cos, sin, rope_dim = _build_rope_cache(hidden_dim, rope_freq, max_steps)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, ego_status: torch.Tensor, position: int = 3) -> torch.Tensor:
        """
        Args:
            ego_status: [B, ego_dim] raw [vx, vy, ax, ay].
            position: temporal RoPE position.

        Returns:
            [B, hidden_dim]
        """
        if self.normalize:
            ego_status = (ego_status - self.input_mean) / self.input_std
            if self.clip is not None:
                ego_status = ego_status.clamp(-self.clip, self.clip)

        B = ego_status.shape[0]
        half = self.fourier_dim // 2
        freqs = 100.0 ** (torch.arange(half, dtype=torch.float32, device=ego_status.device) / half)
        freqs = freqs.view(1, 1, half)

        tokens = []
        for i in range(self.ego_dim):
            comp = ego_status[:, i:i + 1]
            emb = comp.unsqueeze(-1) * freqs
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
            proj = self.projectors[i](emb.squeeze(1))
            tokens.append(proj)

        x = self.final_proj(torch.cat(tokens, dim=-1))
        return _apply_rope_single(x, self.rope_cos, self.rope_sin, position)
