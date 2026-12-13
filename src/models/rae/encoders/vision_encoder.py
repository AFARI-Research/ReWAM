from typing import Dict, List, Optional

import torch
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize

CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)
SIGLIP_DEFAULT_MEAN = (0.5, 0.5, 0.5)
SIGLIP_DEFAULT_STD = (0.5, 0.5, 0.5)


class VisionEncoder(nn.Module):
    """Base class for all vision encoders"""

    def __init__(self, encoder_type: str, architecture: str, model_config: str,
                 device: torch.device, resolution: int = 256, accelerator=None):
        super().__init__()  # Initialize nn.Module
        self.encoder_type = encoder_type
        self.architecture = architecture
        self.model_config = model_config
        self.device = device
        self.resolution = resolution
        self.accelerator = accelerator
        self._embed_dim = None
        self.model = None
        self.patch_size = None  # Subclasses should set this

    def load_model(self):
        """Load and initialize the encoder model - subclasses should override"""
        raise NotImplementedError("Subclasses must implement load_model()")

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        Preprocess raw images - subclasses should override
        Args:
            x: Raw images tensor (B, C, H, W) in range [0, 255]
        Returns:
            Preprocessed tensor ready for encoder
        """
        raise NotImplementedError("Subclasses must implement preprocess()")

    def forward_features(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """
        Forward pass through encoder
        Args:
            x: Preprocessed images
        Returns:
            Dictionary with:
                - 'x_norm_clstoken': (B, D) CLS token or None if not available
                - 'x_norm_patchtokens': (B, T, D) patch tokens
        """
        # Default implementation - subclasses should override if needed
        out = self.model.forward_features(x)
        if isinstance(out, dict):
            return out
        else:
            # Assume it's just patch tokens
            return {
                'x_norm_clstoken': None,
                'x_norm_patchtokens': out
            }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        RAE-compatible forward pass returning only patch tokens.

        Args:
            x: Input images (B, C, H, W)

        Returns:
            Patch tokens (B, T, D)
        """
        x = self.preprocess(x)
        features = self.forward_features(x)
        return features['x_norm_patchtokens']

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def hidden_size(self) -> int:
        return self._embed_dim

    def eval(self):
        """Set model to eval mode"""
        if self.model is not None:
            self.model.eval()
        return self

    def to(self, device):
        """Move model to device"""
        if self.model is not None:
            self.model = self.model.to(device)
        self.device = device
        return self




class DINOv3Encoder(VisionEncoder):
    """DINOv3 encoder implementation.

    Supports optional flags in model_config: e.g., 'b16[norm]'
      - Default (no flags): norm_affine=False (matches DINOv2 default)
      - [norm]: keep layernorm affine params
    """

    _KNOWN_FLAGS = {'norm'}
    _KNOWN_BASES = {'s16', 's16plus', 'b16', 'l16', 'h16plus', '7b16'}

    def _parse_config(self):
        """Parse model_config for base config and flags.

        DINOv3 base configs are multi-character (s16, b16, l16, etc.).
        Supports:
            'b16'           -> base='b16', flags=set()
            'b16[norm]'     -> base='b16', flags={'norm'}
            'b16norm'       -> base='b16', flags={'norm'}
        """
        import re
        # Bracket syntax: e.g. 'b16[norm]'
        match = re.match(r'^(.+?)\[([^\]]+)\]$', self.model_config)
        if match:
            base = match.group(1)
            flags = set(f.strip() for f in match.group(2).split(','))
            return base, flags

        # Concatenated suffix: match longest known base, parse flags from remainder
        cfg = self.model_config
        best_base = None
        for known_base in sorted(self._KNOWN_BASES, key=len, reverse=True):
            if cfg.startswith(known_base):
                best_base = known_base
                break

        if best_base:
            suffix = cfg[len(best_base):]
            if not suffix:
                return best_base, set()
            flags = set()
            remaining = suffix
            while remaining:
                matched = False
                for flag in self._KNOWN_FLAGS:
                    if remaining.startswith(flag):
                        flags.add(flag)
                        remaining = remaining[len(flag):]
                        matched = True
                        break
                if not matched:
                    return self.model_config, set()
            return best_base, flags

        return self.model_config, set()

    def load_model(self):
        from .models.dinov3_loader import load_dinov3

        base_config, flags = self._parse_config()
        use_norm_affine = 'norm' in flags

        self.model = load_dinov3(f"dinov3_vit{base_config}")
        self.model = self.model.to(self.device)
        self.model.eval()

        # Set embed dim and patch size
        self._embed_dim = self.model.embed_dim
        self.patch_size = 16

        # Strip norm affine by default (matches DINOv2 default)
        if not use_norm_affine:
            self.model.norm = nn.LayerNorm(self._embed_dim, elementwise_affine=False)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        from .models.dinov3_loader import make_dinov3_transform
        transform_func = make_dinov3_transform(resize_size=self.resolution)
        return transform_func(x)

    def forward_features(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        out = self.model.forward_features(x)
        return {
            'x_norm_clstoken': out.get('x_norm_clstoken'),
            'x_norm_patchtokens': out.get('x_norm_patchtokens')
        }


class DINOv3MultiLayerSimpleAddEncoder(DINOv3Encoder):
    """DINOv3 encoder that averages patch tokens from multiple layers.

    Same approach as DINOv2MultiLayerSimpleAddEncoder but for DINOv3 models.
    Config format: 'l16[layers=21.23]', 'b16[layers=7.9.11]'
    Default layers per model: l16=[5,11,17,23], b16=[2,5,8,11]
    """

    DEFAULT_LAYERS = {
        's16': [2, 5, 8, 11],
        'b16': [2, 5, 8, 11],
        'l16': [5, 11, 17, 23],
        'h16plus': [8, 16, 24, 31],
    }

    def load_model(self):
        super().load_model()
        base_config, flags = self._parse_config()
        layers_flag = [f for f in flags if f.startswith('layers=')]
        if layers_flag:
            self.layer_indices = [int(i) for i in layers_flag[0].split('=')[1].split('.')]
        else:
            self.layer_indices = self.DEFAULT_LAYERS.get(base_config, [2, 5, 8, 11])

    def _parse_config(self):
        import re
        match = re.match(r'^(.+?)\[([^\]]+)\]$', self.model_config)
        if match:
            base = match.group(1)
            flags = [f.strip() for f in match.group(2).split(',')]
            return base, flags
        return self.model_config, []

    def forward_features(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        outputs = self.model.get_intermediate_layers(
            x, n=self.layer_indices, reshape=False,
            return_class_token=False, norm=True
        )
        patch_tokens = torch.stack(outputs, dim=0).mean(dim=0)
        final_mean = outputs[-1].mean(dim=1, keepdim=True)
        patch_tokens = patch_tokens + final_mean
        return {
            'x_norm_clstoken': final_mean.squeeze(1),
            'x_norm_patchtokens': patch_tokens,
        }



























class VJEPA2Encoder(VisionEncoder):
    """V-JEPA 2.1 encoder: final-layer patch tokens.

    encoder_string format: ``"vjepa2-vit-l"`` (encoder_type="vjepa2",
    architecture="vit", model_config="l").

    Extra kwargs (passed through ``create_encoder``):
        num_frames: int = 4
        tubelet_size: int = 2
        checkpoint_path: str | None = None
    """

    _VALID_CONFIGS = {'l'}

    def __init__(self, encoder_type, architecture, model_config, device,
                 resolution=256, accelerator=None, **kwargs):
        super().__init__(encoder_type, architecture, model_config, device,
                         resolution, accelerator)
        if isinstance(resolution, (tuple, list)):
            self.resolution_h, self.resolution_w = int(resolution[0]), int(resolution[1])
        else:
            self.resolution_h = self.resolution_w = int(resolution)
        self.num_frames = kwargs.get('num_frames', 4)
        self.tubelet_size = kwargs.get('tubelet_size', 2)
        self.checkpoint_path = kwargs.get('checkpoint_path', None)
        self.checkpoint_key = kwargs.get('checkpoint_key', None)
        self.preserve_encoder_norm = bool(kwargs.get('preserve_encoder_norm', False))
        self.modality_embedding = bool(kwargs.get('modality_embedding', True))

    def load_model(self):
        from .models.vjepa2_vit import vit_large

        if self.model_config not in self._VALID_CONFIGS:
            raise ValueError(
                f"Unknown V-JEPA 2.1 config: {self.model_config}. "
                f"Valid: {list(self._VALID_CONFIGS)}"
            )

        self.model = vit_large(
            img_size=(self.resolution_h, self.resolution_w),
            num_frames=self.num_frames,
            tubelet_size=self.tubelet_size,
            use_rope=True,
            interpolate_rope=True,
            n_output_distillation=1,
            modality_embedding=self.modality_embedding,
        )

        if self.checkpoint_path is not None:
            ckpt = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
            if self.checkpoint_key is not None:
                if self.checkpoint_key not in ckpt:
                    raise KeyError(
                        f"Checkpoint key '{self.checkpoint_key}' not found in "
                        f"{self.checkpoint_path}; available keys: {list(ckpt)[:20]}"
                    )
                encoder_state = ckpt[self.checkpoint_key]
            else:
                encoder_state = ckpt.get('ema_encoder', ckpt.get('encoder', ckpt))
            # Checkpoint keys are prefixed with 'module.backbone.'; strip it so
            # the state_dict matches the VisionTransformer parameter names.
            encoder_state = {
                k.replace('module.backbone.', '').replace('module.', '').replace('backbone.', ''): v
                for k, v in encoder_state.items()
            }
            if 'norm.weight' in encoder_state:
                encoder_state['norms_block.3.weight'] = encoder_state['norm.weight']
                encoder_state['norms_block.3.bias'] = encoder_state['norm.bias']
                del encoder_state['norm.weight']
                del encoder_state['norm.bias']
            missing, unexpected = self.model.load_state_dict(encoder_state, strict=False)
            print(f"Loaded V-JEPA 2.1 encoder from {self.checkpoint_path} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

        self.model = self.model.to(self.device)
        self.model.eval()

        if not self.preserve_encoder_norm:
            self.model.norms_block[-1] = nn.LayerNorm(
                self.model.embed_dim, eps=1e-6, elementwise_affine=False,
            )

        self._embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_size
        self._grid_t = self.num_frames // self.tubelet_size
        self._grid_h = self.resolution_h // self.patch_size
        self._grid_w = self.resolution_w // self.patch_size

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # x in [0, 255], shape [B, C, T, H, W] or [B*T, C, H, W]
        if x.dim() == 4:
            x = x / 255.0
            x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
            x = nn.functional.interpolate(
                x, size=(self.resolution_h, self.resolution_w),
                mode='bicubic', align_corners=False,
            )
        else:
            B, C, T, H, W = x.shape
            x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            x = x / 255.0
            x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
            x = nn.functional.interpolate(
                x, size=(self.resolution_h, self.resolution_w),
                mode='bicubic', align_corners=False,
            )
            x = x.view(B, T, C, self.resolution_h, self.resolution_w)
            x = x.permute(0, 2, 1, 3, 4)
        return x

    def forward_features(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        out = self.model(x, training=False)
        return {
            'x_norm_clstoken': None,
            'x_norm_patchtokens': out,
        }

    @property
    def grid_shape(self):
        return (self._grid_t, self._grid_h, self._grid_w)


# Registry mapping encoder types to classes
ENCODER_REGISTRY = {
    'dinov3mls': DINOv3MultiLayerSimpleAddEncoder,
    'vjepa2': VJEPA2Encoder,
}



def create_encoder(encoder_string: str, device: torch.device,
                   resolution: int = 256, accelerator=None, **kwargs) -> VisionEncoder:
    """
    Factory function to create encoder from string specification

    Args:
        encoder_string: Format "encoder_type-architecture-model_config"
        device: torch device
        resolution: Input image resolution (int or tuple)
        accelerator: Optional accelerator for distributed training
        **kwargs: Extra parameters passed to encoder class

    Returns:
        VisionEncoder instance
    """
    parts = encoder_string.split('-')
    if len(parts) != 3:
        raise ValueError(f"Invalid encoder string format: {encoder_string}. "
                        f"Expected format: encoder_type-architecture-model_config")

    encoder_type, architecture, model_config = parts

    if encoder_type not in ENCODER_REGISTRY:
        raise ValueError(f"Unknown encoder type: {encoder_type}. "
                        f"Available types: {list(ENCODER_REGISTRY.keys())}")

    encoder_class = ENCODER_REGISTRY[encoder_type]
    encoder = encoder_class(encoder_type, architecture, model_config,
                            device, resolution, accelerator, **kwargs)
    encoder.load_model()

    return encoder
