"""Video representation autoencoder with a frozen V-JEPA 2.1 encoder."""

from typing import Optional

import torch
import torch.nn as nn

from .encoders.vision_encoder import create_encoder


class VideoRAE(nn.Module):
    """RAE with V-JEPA 2.1 encoder + 3D Video Decoder.

    Encoder is frozen (eval mode, no grad). Decoder is trainable.

    Parameters
    ----------
    encoder_string:
        V-JEPA 2.1 encoder spec, e.g. ``'vjepa2-vit-l'``.
    num_frames:
        Number of input/output frames. Default 4.
    resolution:
        Input resolution. ``int`` for square, ``[H, W]`` / ``(H, W)`` for non-square.
        Default (272, 480).
    tubelet_size:
        Encoder temporal tubelet size. Default 2.
    decoder_params:
        Keyword arguments forwarded to the decoder.
        Must include: ``decoder_hidden_size``, ``decoder_num_hidden_layers``,
        ``decoder_num_attention_heads``, ``decoder_intermediate_size``,
        ``patch_size``, ``num_channels``.
    decoder_type:
        ``"untubelet"``, which expands each temporal token before frame decoding.
    checkpoint_path:
        Path to V-JEPA 2.1 pretrained checkpoint.
    noise_tau:
        Latent noise strength (0.0 for inference).
    normalization_stat_path:
        Path to ``stats.pt`` with ``mean`` and ``var`` keys.
    eps:
        Epsilon for normalization.
    """

    def __init__(
        self,
        encoder_string: str = "vjepa2-vit-l",
        num_frames: int = 4,
        resolution: int | tuple | list = (272, 480),
        tubelet_size: int = 2,
        decoder_params: dict | None = None,
        decoder_type: str = "untubelet",
        checkpoint_path: Optional[str] = None,
        checkpoint_key: Optional[str] = None,
        preserve_encoder_norm: bool = False,
        modality_embedding: bool = True,
        noise_tau: float = 0.0,
        normalization_stat_path: Optional[str] = None,
        eps: float = 1e-5,
        auxiliary_encoder_params: dict | None = None,
    ):
        super().__init__()

        if isinstance(resolution, int):
            self.resolution_h = self.resolution_w = resolution
        else:
            self.resolution_h, self.resolution_w = resolution

        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.noise_tau = noise_tau
        self.eps = eps

        # Build encoder via factory
        self.encoder = create_encoder(
            encoder_string,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            resolution=(self.resolution_h, self.resolution_w),
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            checkpoint_path=checkpoint_path,
            checkpoint_key=checkpoint_key,
            preserve_encoder_norm=preserve_encoder_norm,
            modality_embedding=modality_embedding
        )
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self.patch_size = self.encoder.patch_size
        self.latent_dim = self.encoder.embed_dim
        self.grid_t, self.grid_h, self.grid_w = self.encoder.grid_shape

        # Build decoder
        decoder_params = dict(decoder_params or {})
        decoder_params.setdefault("hidden_size", self.latent_dim)
        decoder_params.setdefault("num_channels", 3)
        decoder_params.setdefault("patch_size", self.patch_size)

        self.decoder_type = decoder_type
        if decoder_type != 'untubelet':
            raise ValueError("Expected the untubelet decoder")
        from .decoders.temporal_untubelet_decoder import TemporalUntubeletDecoder
        num_patches = decoder_params.pop("num_patches", self.grid_h * self.grid_w)
        self.decoder = TemporalUntubeletDecoder(
            tubelet_size=tubelet_size,
            num_frames=num_frames,
            num_patches=num_patches,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            **decoder_params,
        )

        # Load normalization stats
        self.do_normalization = False
        self.latent_mean = None
        self.latent_var = None
        if normalization_stat_path is not None:
            stats = torch.load(normalization_stat_path, map_location='cpu', weights_only=False)
            mean = stats.get('mean', None)
            var = stats.get('var', None)
            if mean is not None and mean.dim() == 5:
                # 5D stats: [1, C, grid_t, grid_h, grid_w]
                if mean.shape[-3:] != (self.grid_t, self.grid_h, self.grid_w):
                    mean = nn.functional.interpolate(
                        mean, size=(self.grid_t, self.grid_h, self.grid_w),
                        mode='trilinear', align_corners=False,
                    )
                    var = nn.functional.interpolate(
                        var, size=(self.grid_t, self.grid_h, self.grid_w),
                        mode='trilinear', align_corners=False,
                    )
            self.latent_mean = mean
            self.latent_var = var
            self.do_normalization = True

        # Auxiliary encoder (optional): fuses raw pixel patches with semantic tokens
        # to improve low-level reconstruction detail.
        self.aux_encoder = None
        self.aux_norm = None
        if auxiliary_encoder_params is not None:
            raise ValueError("The published RAE uses only the semantic encoder")

    def _apply_normalization(self, z: torch.Tensor, denorm: bool = False) -> torch.Tensor:
        """Apply or undo per-channel, per-position normalization.

        The stored stats have a fixed temporal grid ``stats_grid_t``
        (from training with ``num_frames``).  When ``z`` has a larger
        temporal grid (e.g. WAM with > num_frames), we chunk along the T
        axis and normalise each segment independently.
        """
        latent_mean = self.latent_mean.to(z.device) if self.latent_mean is not None else 0
        latent_var = self.latent_var.to(z.device) if self.latent_var is not None else 1
        std = torch.sqrt(latent_var + self.eps)

        # Determine stats temporal grid size from stored mean
        if latent_mean.dim() >= 4:
            stats_grid_t = latent_mean.shape[-3]
        else:
            # DINOv3-style 3D stats: no temporal dimension
            stats_grid_t = 1

        actual_grid_t = z.shape[2]
        if stats_grid_t <= 1:
            if denorm:
                return z * std + latent_mean
            return (z - latent_mean) / std
        if actual_grid_t <= stats_grid_t:
            latent_mean = latent_mean[..., :actual_grid_t, :, :]
            std = std[..., :actual_grid_t, :, :]
            if denorm:
                return z * std + latent_mean
            return (z - latent_mean) / std

        # Chunk along T dimension and apply per-segment
        chunks = torch.split(z, stats_grid_t, dim=2)
        outputs = []
        for chunk in chunks:
            chunk_grid_t = chunk.shape[2]
            chunk_mean = latent_mean[..., :chunk_grid_t, :, :]
            chunk_std = std[..., :chunk_grid_t, :, :]
            if denorm:
                outputs.append(chunk * chunk_std + chunk_mean)
            else:
                outputs.append((chunk - chunk_mean) / chunk_std)
        return torch.cat(outputs, dim=2)

    def noising(self, x: torch.Tensor) -> torch.Tensor:
        noise_sigma = self.noise_tau * torch.rand(
            (x.size(0),) + (1,) * (len(x.shape) - 1), device=x.device
        )
        return x + noise_sigma * torch.randn_like(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode video frames to latent.

        Args:
            x: [B, T, C, H, W] in [0, 1] or [0, 255] range (auto-detected).

        Returns:
            z: [B, C_latent, grid_t, grid_h, grid_w]
        """
        # Reshape to [B, C, T, H, W] for encoder
        if x.dim() == 5 and x.shape[1] != 3:
            # [B, T, C, H, W] -> [B, C, T, H, W]
            x = x.permute(0, 2, 1, 3, 4)

        # Save raw for auxiliary encoder (before *255, after permute)
        x_raw = x.detach().clone() if self.aux_encoder is not None else None

        x = (x * 255.0).clamp(0, 255)

        # Frozen rep encoder (no gradient tracking for pretrained encoder)
        with torch.no_grad():
            z = self.encoder(x)  # [B, N, C]

        # Fuse raw pixel detail from auxiliary encoder (tracks gradients)
        if self.aux_encoder is not None:
            if x_raw.max() > 1.0:
                x_raw = x_raw / 255.0
            z_aux = self.aux_encoder(x_raw, z.detach())
            z = z + z_aux
            z = self.aux_norm(z)

        if self.training and self.noise_tau > 0:
            z = self.noising(z)

        # Reshape to [B, C, grid_t, grid_h, grid_w]
        b, n, c = z.shape
        grid_t = n // (self.grid_h * self.grid_w)
        z = z.transpose(1, 2).reshape(b, c, grid_t, self.grid_h, self.grid_w)

        if self.do_normalization:
            z = self._apply_normalization(z, denorm=False)
        return z

    def decode(self, z: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        """Decode latent to video frames.

        Args:
            z: [B, C, grid_t, grid_h, grid_w]
            interpolate_pos_encoding: interpolate decoder PE for variable grid.

        Returns:
            video: [B, 3, T, H, W] in [0, 1]
        """
        if self.do_normalization:
            z = self._apply_normalization(z, denorm=True)

        # Reshape [B, C, grid_t, grid_h, grid_w] -> [B, N, C]
        b, c, gt, gh, gw = z.shape
        z = z.reshape(b, c, gt * gh * gw).transpose(1, 2)

        if interpolate_pos_encoding and self.decoder_type != "untubelet":
            output = self.decoder(None, z, drop_cls_token=False,
                                interpolate_pos_encoding=True,
                                target_grid_t=gt,
                                target_grid_h=gh,
                                target_grid_w=gw).logits
        else:
            output = self.decoder(None, z, drop_cls_token=False,
                                interpolate_pos_encoding=interpolate_pos_encoding).logits
        if self.decoder_type in ("video3d", "video3d_exp"):
            num_frames_actual = gt * self.tubelet_size
            x_rec = self.decoder.unpatchify_3d(output, num_frames=num_frames_actual)
        else:
            x_rec = self.decoder.unpatchify(output,
                                            original_image_size=(self.resolution_h, self.resolution_w))
        return x_rec.clamp(0, 1)

    @property
    def decoder_img(self):
        """Alias for ``self.decoder``."""
        return self.decoder

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        z = self.encode(x)
        x_rec = self.decode(z)
        if return_latent:
            return x_rec, z
        return x_rec

    @property
    def resolution(self):
        return (self.resolution_h, self.resolution_w)
