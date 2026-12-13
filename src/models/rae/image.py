"""Image representation autoencoder with a frozen DINOv3 encoder."""

from math import sqrt
from typing import Optional

import torch
import torch.nn as nn

from .encoders import create_encoder
from .decoders.image_decoder import ViTMAEConfig


class ImageRAE(nn.Module):
    """Multi-layer DINOv3 features with a ViT-MAE-style image decoder.

    Parameters
    ----------
    encoder_string:
        RAEv2 encoder spec, e.g. ``'dinov3mls-vit-l16[layers=11.13.15.17.19.21.23]'``.
    resolution:
        Decoder output resolution. ``int`` for square, ``[H, W]`` / ``(H, W)``
        for non-square. Also used as encoder resolution unless
        ``encoder_resolution`` is provided.
    encoder_resolution:
        Optional encoder-only input resolution. This allows a patch-14 encoder
        to produce the same token grid as a patch-16 decoder.
    decoder_params:
        Keyword arguments forwarded to ``ViTMAEConfig``. Must include at least:
        ``decoder_hidden_size``, ``decoder_num_hidden_layers``,
        ``decoder_num_attention_heads``, ``decoder_intermediate_size``,
        ``patch_size``, ``num_channels``.
        Optional: ``num_patches`` (auto-computed if omitted).
    pretrained_decoder_path:
        Path to a ``decoder.pt`` state_dict (RAEv2 format).
    noise_tau:
        Latent noise strength (0.0 for inference).
    normalization_stat_path:
        Path to ``stats.pt`` with ``mean`` and ``var`` keys.
    eps:
        Epsilon for normalization.
    """

    def __init__(
        self,
        encoder_string: str,
        resolution: int | tuple | list = 256,
        encoder_resolution: int | tuple | list | None = None,
        decoder_params: dict | None = None,
        pretrained_decoder_path: Optional[str] = None,
        noise_tau: float = 0.0,
        normalization_stat_path: Optional[str] = None,
        eps: float = 1e-5,
        encoder_kwargs: dict | None = None,
        auxiliary_encoder_params: dict | None = None,
    ):
        super().__init__()

        if isinstance(resolution, int):
            self.resolution_h = self.resolution_w = resolution
        else:
            self.resolution_h, self.resolution_w = resolution

        if encoder_resolution is None:
            self.encoder_resolution_h = self.resolution_h
            self.encoder_resolution_w = self.resolution_w
        elif isinstance(encoder_resolution, int):
            self.encoder_resolution_h = self.encoder_resolution_w = encoder_resolution
        else:
            self.encoder_resolution_h, self.encoder_resolution_w = encoder_resolution

        # V-JEPA image encoders need the full (H, W) resolution to build the
        # patch embedding / RoPE grid, plus extra kwargs (e.g. checkpoint_path),
        # and handle their own preprocessing (ImageNet norm + temporal reshape).
        is_vjepa = encoder_string.startswith('vjepa2')
        uses_native_preprocess = (
            is_vjepa
            or encoder_string.startswith('siglip2')
            or encoder_string.startswith('moge2')
        )
        if uses_native_preprocess:
            self.encoder = create_encoder(
                encoder_string,
                device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                resolution=(self.encoder_resolution_h, self.encoder_resolution_w),
                **(encoder_kwargs or {}),
            )
        else:
            self.encoder = create_encoder(
                encoder_string,
                device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                resolution=min(self.encoder_resolution_h, self.encoder_resolution_w),
                **(encoder_kwargs or {}),
            )
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        # Patch encoder preprocess to support non-square resize via
        # F.interpolate (T.Resize may not handle tuple sizes on all
        # torchvision versions).  ImageRAE.encode already resizes before
        # calling the encoder so this resize is normally a no-op.
        # V-JEPA encoders keep their own preprocess (handles [B,C,H,W]->[B,C,1,H,W]).
        _rh, _rw = self.encoder_resolution_h, self.encoder_resolution_w

        def _patched_preprocess(x):
            x = x / 255.0
            _, _, h, w = x.shape
            if h != _rh or w != _rw:
                x = nn.functional.interpolate(
                    x, size=(_rh, _rw), mode='bicubic', align_corners=False,
                )
            # DINOv3 ImageNet normalization
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            return (x - mean) / std

        if not uses_native_preprocess:
            self.encoder.preprocess = _patched_preprocess

        self.encoder_patch_size = self.encoder.patch_size
        self.latent_dim = self.encoder.hidden_size
        if (
            self.encoder_resolution_h % self.encoder_patch_size
            or self.encoder_resolution_w % self.encoder_patch_size
        ):
            raise ValueError(
                f"Encoder resolution {(self.encoder_resolution_h, self.encoder_resolution_w)} "
                f"must be divisible by patch size {self.encoder_patch_size}"
            )
        self.grid_h = self.encoder_resolution_h // self.encoder_patch_size
        self.grid_w = self.encoder_resolution_w // self.encoder_patch_size
        self.base_patches = self.grid_h * self.grid_w
        self.noise_tau = noise_tau
        self.eps = eps

        # Auxiliary encoder (optional): fuses raw pixel patches with semantic tokens
        # to improve low-level reconstruction detail.
        self.aux_encoder = None
        self.aux_norm = None
        if auxiliary_encoder_params is not None:
            raise ValueError("The published RAE uses only the semantic encoder")

        # Build decoder
        decoder_params = dict(decoder_params or {})
        decoder_params.setdefault("hidden_size", self.latent_dim)
        decoder_params.setdefault("num_channels", 3)
        num_patches = decoder_params.pop("num_patches", self.base_patches)
        decoder_patch_size = int(decoder_params.get("patch_size", self.encoder_patch_size))
        if (
            self.resolution_h % decoder_patch_size
            or self.resolution_w % decoder_patch_size
        ):
            raise ValueError(
                f"Decoder resolution {(self.resolution_h, self.resolution_w)} "
                f"must be divisible by patch size {decoder_patch_size}"
            )
        decoder_patches = (
            self.resolution_h // decoder_patch_size
        ) * (
            self.resolution_w // decoder_patch_size
        )
        if num_patches != self.base_patches or num_patches != decoder_patches:
            raise ValueError(
                f"Encoder, decoder, and configured token counts must match: "
                f"encoder={self.base_patches}, decoder={decoder_patches}, "
                f"num_patches={num_patches}"
            )
        decoder_config = ViTMAEConfig(**decoder_params)
        decoder_config.image_size = min(self.resolution_h, self.resolution_w)

        from .decoders.image_decoder import ImageDecoder
        self.decoder = ImageDecoder(
            config=decoder_config, num_patches=num_patches,
            grid_h=self.grid_h, grid_w=self.grid_w,
        )

        if pretrained_decoder_path is not None:
            print(f"Loading pretrained decoder from {pretrained_decoder_path}")
            state_dict = torch.load(pretrained_decoder_path, map_location='cpu', weights_only=False)
            # Filter out keys with shape mismatch (e.g. decoder_pos_embed when
            # switching from square to non-square grid)
            model_dict = self.decoder.state_dict()
            filtered = {}
            skipped = []
            for k, v in state_dict.items():
                if k in model_dict and v.shape != model_dict[k].shape:
                    skipped.append(k)
                else:
                    filtered[k] = v
            if skipped:
                print(f"Skipped (shape mismatch): {skipped}")
            keys = self.decoder.load_state_dict(filtered, strict=False)
            if keys.missing_keys:
                print(f"Missing keys: {keys.missing_keys}")
            if keys.unexpected_keys:
                print(f"Unexpected keys: {keys.unexpected_keys}")

        # Load normalization stats (interpolate if grid shape differs)
        self.do_normalization = False
        self.latent_mean = None
        self.latent_var = None
        if normalization_stat_path is not None:
            stats = torch.load(normalization_stat_path, map_location='cpu', weights_only=False)
            mean = stats.get('mean', None)
            var = stats.get('var', None)
            if mean is not None and mean.shape[-2:] != (self.grid_h, self.grid_w):
                mean = nn.functional.interpolate(
                    mean.unsqueeze(0), size=(self.grid_h, self.grid_w),
                    mode='bilinear', align_corners=False,
                ).squeeze(0)
                var = nn.functional.interpolate(
                    var.unsqueeze(0), size=(self.grid_h, self.grid_w),
                    mode='bilinear', align_corners=False,
                ).squeeze(0)
                print(f"Interpolated normalization stats to {self.grid_h}x{self.grid_w}")
            self.latent_mean = mean
            self.latent_var = var
            self.do_normalization = True
            print(f"Loaded normalization stats from {normalization_stat_path}")

    def noising(self, x: torch.Tensor) -> torch.Tensor:
        noise_sigma = self.noise_tau * torch.rand(
            (x.size(0),) + (1,) * (len(x.shape) - 1), device=x.device
        )
        return x + noise_sigma * torch.randn_like(x)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # Handle 5D multi-frame input [B, S, C, H, W]
        if len(x.shape) == 5:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
        else:
            S = 1

        # Save raw image [B*S, C, H, W] for auxiliary encoder (before *255/resize)
        x_raw = x.detach().clone() if self.aux_encoder is not None else None

        x = (x * 255.0).clamp(0, 255)
        _, _, h, w = x.shape
        if h != self.encoder_resolution_h or w != self.encoder_resolution_w:
            x = nn.functional.interpolate(
                x, size=(self.encoder_resolution_h, self.encoder_resolution_w),
                mode='bicubic', align_corners=False,
            )
            if x_raw is not None:
                x_raw = nn.functional.interpolate(
                    x_raw,
                    size=(self.encoder_resolution_h, self.encoder_resolution_w),
                    mode='bicubic', align_corners=False,
                )

        # Frozen rep encoder (no gradient tracking for pretrained encoder)
        z = self.encoder(x)  # [B*S, N, C]

        # Fuse raw pixel detail from auxiliary encoder (tracks gradients)
        if self.aux_encoder is not None:
            if x_raw.max() > 1.0:
                x_raw = x_raw / 255.0
            z_aux = self.aux_encoder(x_raw, z.detach())
            z = z + z_aux
            z = self.aux_norm(z)

        if self.training and self.noise_tau > 0:
            z = self.noising(z)

        # Reshape [B*S, N, C] → [B*S, C, grid_h, grid_w]
        b, n, c = z.shape
        z = z.transpose(1, 2).reshape(b, c, self.grid_h, self.grid_w)

        if self.do_normalization:
            latent_mean = self.latent_mean.to(z.device) if self.latent_mean is not None else 0
            latent_var = self.latent_var.to(z.device) if self.latent_var is not None else 1
            z = (z - latent_mean) / torch.sqrt(latent_var + self.eps)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.do_normalization:
            latent_mean = self.latent_mean.to(z.device) if self.latent_mean is not None else 0
            latent_var = self.latent_var.to(z.device) if self.latent_var is not None else 1
            z = z * torch.sqrt(latent_var + self.eps) + latent_mean

        # Reshape [B, C, H, W] → [B, N, C]
        b, c, h, w = z.shape
        z = z.view(b, c, h * w).transpose(1, 2)

        output = self.decoder(None, z, drop_cls_token=False).logits
        x_rec = self.decoder.unpatchify(
            output, original_image_size=(self.resolution_h, self.resolution_w),
        )
        return x_rec.clamp(0, 1)

    @property
    def decoder_img(self):
        """Alias for ``self.decoder`` — compatibility with train_rae.py."""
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
