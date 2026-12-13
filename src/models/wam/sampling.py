"""Flow matching utilities: time sampling, path interpolation, ODE sampling.

Based on RAE's Transport + Sampler (stage2/transport/).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Time warping & sampling
# ---------------------------------------------------------------------------

def shift_t(t: torch.Tensor, s: float) -> torch.Tensor:
    """Time warping: t -> s*t / (1 + (s-1)*t). s >= 1."""
    return s * t / (1 + (s - 1) * t)


def truncated_logitnormal_sample(
    shape: tuple,
    mu: float = 0.0,
    sigma: float = 1.0,
    low: float = 0.0,
    high: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Sample from logit-normal distribution truncated to [low, high].

    Draws X = sigmoid(Z) where Z ~ N(mu, sigma) truncated to [logit(low), logit(high)].
    Uses torch.special.ndtri for inverse normal CDF.
    """
    if low <= 0:
        z_low = float("-inf")
    else:
        z_low = math.log(low / (1 - low))
    if high >= 1:
        z_high = float("inf")
    else:
        z_high = math.log(high / (1 - high))

    alpha = (z_low - mu) / sigma
    beta = (z_high - mu) / sigma

    # Phi(x) = 0.5 * (1 + erf(x / sqrt2))
    sqrt2 = math.sqrt(2)
    phi_alpha = 0.0 if math.isinf(alpha) and alpha < 0 else (
        1.0 if math.isinf(alpha) and alpha > 0 else 0.5 * (1 + math.erf(alpha / sqrt2))
    )
    phi_beta = 1.0 if math.isinf(beta) and beta > 0 else (
        0.0 if math.isinf(beta) and beta < 0 else 0.5 * (1 + math.erf(beta / sqrt2))
    )

    U = torch.rand(shape, device=device) * (phi_beta - phi_alpha) + phi_alpha
    U = U.clamp(1e-10, 1 - 1e-10)
    Z = mu + sigma * torch.special.ndtri(U)
    X = torch.sigmoid(Z)
    return X.clamp(low, high)


# ---------------------------------------------------------------------------
# FlowMatcher
# ---------------------------------------------------------------------------

class FlowMatcher:
    """Flow matching trainer & ODE sampler, aligned with RAE's Transport + Sampler.

    Parameters
    ----------
    latent_dim:
        Latent channel dimension (C).
    reference_dim:
        Reference dimension for time-dist shifting (SD-VAE: 4096).
        shift = sqrt(latent_dim * num_noisy_tokens / reference_dim).
    per_frame:
        If True, num_noisy_tokens = N (per-frame tokens, like RAE which uses
        prod(latent_size) per sample). If False, num_noisy_tokens = (S-1)*N
        (all noisy tokens across frames).
    time_dist_type:
        "uniform" or "logit-normal".
    time_dist_mu, time_dist_sigma:
        Logit-normal parameters (used only when time_dist_type == "logit-normal").
    t0, t1:
        Time interval endpoints.
    train_eps, sample_eps:
        Small epsilon for numerical stability (not used for velocity+Linear path).
    sample_steps:
        Number of ODE integration steps.
    sampling_method:
        ODE solver method ("euler" or "heun").
    time_shift:
        Optional fixed timestep shift. When set, overrides the dynamic shift
        derived from latent/token dimensions.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        reference_dim: int = 4096,
        per_frame: bool = True,
        time_dist_type: str = "logit-normal",
        time_dist_mu: float = 0.0,
        time_dist_sigma: float = 1.0,
        t0: float = 0.0,
        t1: float = 1.0,
        train_eps: float = 0.0,
        sample_eps: float = 0.0,
        sample_steps: int = 50,
        sampling_method: str = "euler",
        use_time_shift: bool = True,
        time_shift: Optional[float] = None,
    ):
        if time_shift is not None and time_shift <= 0:
            raise ValueError(f"time_shift must be positive, got {time_shift}")
        self.latent_dim = latent_dim
        self.reference_dim = reference_dim
        self.per_frame = per_frame
        self.time_dist_type = time_dist_type
        self.time_dist_mu = time_dist_mu
        self.time_dist_sigma = time_dist_sigma
        self.t0 = t0
        self.t1 = t1
        self.train_eps = train_eps
        self.sample_eps = sample_eps
        self.sample_steps = sample_steps
        self.sampling_method = sampling_method
        self.use_time_shift = use_time_shift
        self.time_shift = float(time_shift) if time_shift is not None else None

    def _time_dist_shift(self, num_noisy_tokens: int) -> float:
        if self.time_shift is not None:
            return self.time_shift
        if not self.use_time_shift:
            return 1.0
        s = (self.latent_dim * num_noisy_tokens) / self.reference_dim
        return math.sqrt(s)

    def _get_num_noisy_tokens(self, S_minus_1: int, N: int) -> int:
        if self.per_frame:
            return N
        return S_minus_1 * N

    def _sample_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        t_interval = self.t1 - self.t0
        if self.time_dist_type == "uniform":
            t = torch.rand(batch_size, device=device) * t_interval + self.t0
        elif self.time_dist_type == "logit-normal":
            t = truncated_logitnormal_sample(
                (batch_size,),
                mu=self.time_dist_mu,
                sigma=self.time_dist_sigma,
                low=self.t0,
                high=self.t1,
                device=device,
            )
        else:
            raise NotImplementedError(f"Unknown time_dist_type: {self.time_dist_type}")
        return t

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_losses(
        self,
        model,
        z_cond: torch.Tensor,
        z_target: torch.Tensor,
        **model_kwargs,
    ) -> torch.Tensor:
        """Compute flow matching velocity loss.

        Args:
            model: callable(z_input, t, **model_kwargs) -> v_pred
                   z_input: [B, S, N, C] (cond + noisy concat)
                   t: [B] warped time
                   v_pred: [B, S-1, N, C]
            z_cond: [B, 1, N, C] clean first-frame latents
            z_target: [B, S-1, N, C] target future-frame latents
            **model_kwargs: passed to model

        Returns:
            scalar MSE loss
        """
        B, S_minus_1, N, C = z_target.shape
        device = z_target.device

        num_noisy_tokens = self._get_num_noisy_tokens(S_minus_1, N)
        s = self._time_dist_shift(num_noisy_tokens)

        t = self._sample_t(B, device)
        t = shift_t(t, s)

        eps = torch.randn_like(z_target)
        t_s = t.view(B, 1, 1, 1)
        z_noisy = (1 - t_s) * z_target + t_s * eps
        target_velocity = eps - z_target

        z_input = torch.cat([z_cond, z_noisy], dim=1)
        v_pred = model(z_input, t, **model_kwargs)

        return F.mse_loss(v_pred, target_velocity)

    # ------------------------------------------------------------------
    # ODE Sampling
    # ------------------------------------------------------------------

    def sample_ode(
        self,
        model,
        z_cond: torch.Tensor,
        num_frames: int,
        **model_kwargs,
    ) -> torch.Tensor:
        """Generate future frames via ODE integration (Euler/Heun).

        Integrates dz/dt = v(z, t) from t≈1 to t≈0 using a warped time grid.

        Args:
            model: callable(z_input, t, **model_kwargs) -> v_pred
            z_cond: [B, 1, N, C]
            num_frames: S-1 (number of future frames)
            **model_kwargs: passed to model

        Returns:
            z_samples: [B, num_frames, N, C]
        """
        B, _, N, C = z_cond.shape
        device = z_cond.device

        num_noisy_tokens = self._get_num_noisy_tokens(num_frames, N)
        s = self._time_dist_shift(num_noisy_tokens)

        # Build warped time grid: 1 → 0 (after warping)
        ts = 1.0 - torch.linspace(self.t0, self.t1, self.sample_steps, device=device)
        ts = shift_t(ts, s)

        z = torch.randn(B, num_frames, N, C, device=device, dtype=z_cond.dtype)

        for i in range(self.sample_steps - 1):
            t_curr = ts[i]
            t_next = ts[i + 1]
            dt = t_next - t_curr  # negative (going t1→t0)

            t_batch = torch.full((B,), t_curr, device=device)
            z_input = torch.cat([z_cond, z], dim=1)
            v = model(z_input, t_batch, **model_kwargs)
            z = z + dt * v

        return z
