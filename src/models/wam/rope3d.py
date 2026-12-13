"""3D Rotary Position Embedding (T/H/W independent frequencies)."""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionGetter3D:
    """Generates 3D spatiotemporal positions (t, y, x) for video patch tokens."""

    def __init__(self):
        self.position_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}

    def __call__(
        self,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        cache_key = (num_frames, height, width)
        if cache_key not in self.position_cache:
            t_coords = torch.arange(num_frames, device=device)
            y_coords = torch.arange(height, device=device)
            x_coords = torch.arange(width, device=device)
            positions = torch.cartesian_prod(t_coords, y_coords, x_coords)
            self.position_cache[cache_key] = positions

        cached = self.position_cache[cache_key]
        return cached.view(1, num_frames * height * width, 3).expand(batch_size, -1, -1).clone()


class RotaryPositionEmbedding3D(nn.Module):
    """3D RoPE: frequency split across T, H, W dimensions independently."""

    def __init__(
        self,
        freq_t: float = 100.0,
        freq_h: float = 100.0,
        freq_w: float = 100.0,
    ):
        super().__init__()
        self.freq_t = freq_t
        self.freq_h = freq_h
        self.freq_w = freq_w
        self.frequency_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _compute_frequency_components(
        self, dim: int, seq_len: int, frequency: float, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (dim, seq_len, frequency, device, dtype)
        if cache_key not in self.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inv_freq = 1.0 / (frequency ** exponents)
            positions = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            angles = torch.einsum("i,j->ij", positions, inv_freq)
            angles = angles.to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            cos_components = angles.cos().to(dtype)
            sin_components = angles.sin().to(dtype)
            self.frequency_cache[cache_key] = (cos_components, sin_components)
        return self.frequency_cache[cache_key]

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        dim = x.shape[-1]
        x1, x2 = x[..., : dim // 2], x[..., dim // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_1d_rope(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        cos = F.embedding(positions, cos_comp)[:, None, :, :]
        sin = F.embedding(positions, sin_comp)[:, None, :, :]
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, n_heads, N, dim) — any even feature dim (auto-padded to multiple of 6)
            positions: (B, N, 3) — (t, y, x) coordinates
        Returns:
            tokens with 3D RoPE applied
        """
        assert tokens.size(-1) % 2 == 0, "Feature dim must be even for RoPE"
        assert positions.ndim == 3 and positions.shape[-1] == 3

        orig_dim = tokens.size(-1)
        if orig_dim % 6 != 0:
            pad_dim = 6 - (orig_dim % 6)
            tokens = F.pad(tokens, (0, pad_dim))

        head_dim = tokens.size(-1)
        feature_dim = head_dim // 3  # dim per spatial/temporal axis

        t_feat, h_feat, w_feat = tokens.chunk(3, dim=-1)

        max_t = int(positions[..., 0].max()) + 1
        max_h = int(positions[..., 1].max()) + 1
        max_w = int(positions[..., 2].max()) + 1

        cos_t, sin_t = self._compute_frequency_components(
            feature_dim, max_t, self.freq_t, tokens.device, tokens.dtype
        )
        cos_h, sin_h = self._compute_frequency_components(
            feature_dim, max_h, self.freq_h, tokens.device, tokens.dtype
        )
        cos_w, sin_w = self._compute_frequency_components(
            feature_dim, max_w, self.freq_w, tokens.device, tokens.dtype
        )

        t_feat = self._apply_1d_rope(t_feat, positions[..., 0], cos_t, sin_t)
        h_feat = self._apply_1d_rope(h_feat, positions[..., 1], cos_h, sin_h)
        w_feat = self._apply_1d_rope(w_feat, positions[..., 2], cos_w, sin_w)

        result = torch.cat((t_feat, h_feat, w_feat), dim=-1)
        if orig_dim != head_dim:
            result = result[..., :orig_dim].contiguous()
        return result
