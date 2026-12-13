"""Temporal Un-tubelet Decoder for V-JEPA 2.1 RAE.

Expands each tubelet token into ``tubelet_size`` per-frame tokens via a linear
projection, adds learnable frame embeddings, then decodes each frame
independently through a standard ``ImageDecoder`` (2D).
"""

from typing import Optional

import torch
from torch import nn

from . import register_decoder
from .image_decoder import ImageDecoder, ViTMAEConfig


@register_decoder(name='TemporalUntubeletDecoder')
class TemporalUntubeletDecoder(nn.Module):
    """Tubelet → per-frame expansion + 2D decoder.

    Flow::

        [B, N_tube, C]  ─Linear→  [B, N_tube, T*C]  ─reshape→
        [B, T, N_frame, C]  ─+frame_embed→  [B*T, N_frame, C]  ─2D decoder→
        [B*T, N_frame, P²·3]  ─unpatchify→  [B, 3, T, H, W]

    Parameters
    ----------
    tubelet_size:
        Number of frames per tubelet token. Default 2.
    num_frames:
        Total output frames. Default 4.
    num_patches:
        Number of spatial patches per frame (grid_h * grid_w).
    grid_h, grid_w:
        Spatial grid dimensions (overrides ``num_patches`` derivation).
    **decoder_params:
        Forwarded to ``ImageDecoder``. Must include ``hidden_size``
        (encoder latent dim), ``decoder_hidden_size``, ``decoder_num_hidden_layers``,
        ``decoder_num_attention_heads``, ``decoder_intermediate_size``,
        ``patch_size``, ``num_channels``.
    """

    def __init__(
        self,
        tubelet_size: int = 2,
        num_frames: int = 4,
        num_patches: Optional[int] = None,
        grid_h: Optional[int] = None,
        grid_w: Optional[int] = None,
        **decoder_params,
    ):
        super().__init__()
        self.tubelet_size = tubelet_size
        self.num_frames = num_frames
        hidden_size = decoder_params.get("hidden_size", 1024)
        self.hidden_size = hidden_size

        # Tubelet expansion: C → tubelet_size * C
        self.tubelet_expand = nn.Linear(hidden_size, tubelet_size * hidden_size, bias=True)

        # Learnable frame embedding: [1, num_frames, 1, C]
        self.frame_embed = nn.Parameter(torch.zeros(1, num_frames, 1, hidden_size))
        nn.init.normal_(self.frame_embed, std=1e-6)

        # Build 2D decoder (ImageDecoder)
        if grid_h is None or grid_w is None:
            g = int((num_patches or 1) ** 0.5)
            grid_h = grid_h or g
            grid_w = grid_w or g
        self.grid_h = grid_h
        self.grid_w = grid_w
        frame_num_patches = grid_h * grid_w

        self.decoder_2d = ImageDecoder(
            num_patches=frame_num_patches,
            grid_h=grid_h,
            grid_w=grid_w,
            **decoder_params,
        )

    @property
    def decoder_config(self):
        return self.decoder_2d.decoder_config

    @property
    def decoder_pred(self):
        return self.decoder_2d.decoder_pred

    @property
    def decoder_norm(self):
        return self.decoder_2d.decoder_norm

    @property
    def decoder_layers(self):
        return self.decoder_2d.decoder_layers

    def forward(self, images, hidden_states, output_attentions=False,
                output_hidden_states=False, return_dict=True,
                interpolate_pos_encoding: bool = False,
                drop_cls_token: bool = False, **kwargs):
        """Expand tubelets → 2D decode each frame.

        Args:
            hidden_states: [B, N_tubelet, C] tubelet tokens from encoder.

        Returns:
            ViTMAEDecoderOutput with ``.logits`` of shape
            ``[B * num_frames, grid_h * grid_w, patch² * 3]``.
        """
        B = hidden_states.shape[0]

        # 1. Expand tubelets, keeping (grid_t_enc, N_spatial, tubelet) structure
        x = self.tubelet_expand(hidden_states)  # [B, N_tube, T*C]
        grid_t_enc = self.num_frames // self.tubelet_size
        N_spatial = self.grid_h * self.grid_w
        x = x.view(B, grid_t_enc, N_spatial, self.tubelet_size, self.hidden_size)
        # [B, grid_t_enc, N_spatial, tubelet, C]
        x = x.permute(0, 1, 3, 2, 4)  # [B, grid_t_enc, tubelet, N_spatial, C]
        x = x.reshape(B, self.num_frames, N_spatial, self.hidden_size)
        # [B, T, N_frame, C]  with f0=t0_A, f1=t0_B, f2=t1_A, f3=t1_B

        # 2. Add frame embedding
        x = x + self.frame_embed

        # 3. Per-frame 2D decode: [B*T, N_frame, C]
        x = x.view(B * self.num_frames, -1, self.hidden_size)

        return self.decoder_2d(
            None, x,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            interpolate_pos_encoding=interpolate_pos_encoding,
            drop_cls_token=drop_cls_token,
        )

    def unpatchify(self, patchified_pixel_values, original_image_size=None):
        """Unpatchify per-frame outputs into video.

        Args:
            patchified_pixel_values: [B*T, N_frame, p*p*3]
            original_image_size: (H, W) tuple.

        Returns:
            [B, 3, T, H, W]
        """
        BT = patchified_pixel_values.shape[0]
        B = BT // self.num_frames
        per_frame = self.decoder_2d.unpatchify(patchified_pixel_values, original_image_size)
        # per_frame: [B*T, 3, H, W]
        _, C, H, W = per_frame.shape
        return per_frame.view(B, self.num_frames, C, H, W).permute(0, 2, 1, 3, 4)
