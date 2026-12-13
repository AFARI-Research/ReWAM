"""Action encoder: Fourier embedding + per-component MLP projector + 1D RoPE.

Reference: Epona's ``get_fourier_embeds_from_coordinates`` and per-component
projectors (yaw/pose_x/pose_y) in ``thirdparty/Epona/models/stt.py``.

Note: normalization is NOT done here — the caller (WAM) is responsible for
pre-normalizing actions via ``_normalize_action`` before passing to this module.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionEncoder(nn.Module):
    """Encode (dx, dy, dyaw) actions into token sequences with temporal RoPE.

    Each action component is independently normalized (Epona-style),
    Fourier-embedded, and projected through a small MLP.  The three
    projections are concatenated and projected to ``hidden_dim``.
    1D RoPE adds temporal position information.
    """

    def __init__(
        self,
        action_dim: int = 3,
        hidden_dim: int = 512,
        fourier_dim: int = 128,
        pose_x_bound: float = 50.0,
        pose_y_bound: float = 10.0,
        yaw_bound: float = 12.0,
        rope_freq: float = 100.0,
        max_steps: int = 32,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.fourier_dim = fourier_dim
        # stored for WAM._normalize_action / _denormalize_action
        self.pose_x_bound = pose_x_bound
        self.pose_y_bound = pose_y_bound
        self.yaw_bound = yaw_bound
        sub_dim = hidden_dim // action_dim

        self.projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fourier_dim, sub_dim, bias=True),
                nn.SiLU(),
                nn.Linear(sub_dim, sub_dim, bias=True),
            )
            for _ in range(action_dim)
        ])

        cat_dim = sub_dim * action_dim
        self.final_proj = nn.Linear(cat_dim, hidden_dim, bias=True) if cat_dim != hidden_dim else nn.Identity()

        # RoPE cache: [max_steps, hidden_dim // 2]
        rope_dim = hidden_dim
        if rope_dim % 2 != 0:
            rope_dim -= 1
        freqs = 1.0 / (rope_freq ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
        t = torch.arange(max_steps, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(freqs))
        self.register_buffer("rope_sin", torch.sin(freqs))

    def _apply_rope(
        self, x: torch.Tensor, position_offset: int = 0
    ) -> torch.Tensor:
        B, T, D = x.shape
        position_offset = int(position_offset)
        if position_offset < 0:
            raise ValueError("position_offset must be non-negative")
        position_end = position_offset + T
        if position_end > self.rope_cos.shape[0]:
            raise ValueError(
                f"Action positions [{position_offset}, {position_end}) exceed "
                f"max_steps={self.rope_cos.shape[0]}"
            )
        rope_d = self.rope_cos.shape[1] * 2  # hidden_dim (even)
        if rope_d > D:
            rope_d = D - (D % 2)
        x_rot = x[:, :, :rope_d]
        x_pass = x[:, :, rope_d:]

        cos = (
            self.rope_cos[position_offset:position_end, :]
            .to(x.device)
            .unsqueeze(0)
        )
        sin = (
            self.rope_sin[position_offset:position_end, :]
            .to(x.device)
            .unsqueeze(0)
        )

        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        x_rotated_1 = x1 * cos - x2 * sin
        x_rotated_2 = x2 * cos + x1 * sin
        x_rotated = torch.stack([x_rotated_1, x_rotated_2], dim=-1).flatten(-2)

        return torch.cat([x_rotated, x_pass], dim=-1)

    def forward(
        self, actions: torch.Tensor, position_offset: int = 0
    ) -> torch.Tensor:
        """
        Args:
            actions: [B, T, 3] — pre-normalized actions (caller must normalize).
            position_offset: first temporal RoPE index; defaults to zero for
                compatibility with existing WAM callers.

        Returns:
            [B, T, hidden_dim] encoded action tokens with 1D RoPE.
        """
        tokens = []
        for i in range(self.action_dim):
            comp = actions[:, :, i:i + 1]
            half = self.fourier_dim // 2
            freqs = 100.0 ** (torch.arange(half, dtype=torch.float32, device=comp.device) / half)
            freqs = freqs.view(1, 1, 1, half)
            emb = comp.unsqueeze(-1) * freqs
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
            emb = emb.squeeze(2)
            proj = self.projectors[i](emb)
            tokens.append(proj)

        x = torch.cat(tokens, dim=-1)
        x = self.final_proj(x)
        x = self._apply_rope(x, position_offset=position_offset)
        return x
