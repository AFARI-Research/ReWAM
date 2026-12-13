# Pretrained ReWAM Model weights

Each `.pt` file contains model tensors or latent statistics. Use the [Hugging Face download command](../README.md#download-rewam-weights) to place these files in `weights/`, or point `REWAM_WEIGHTS` at their directory.

| File | Model and training step |
|---|---|
| `rae_dinov3.pt` | DINOv3 image RAE, 120K |
| `rae_vjepa21.pt` | V-JEPA 2.1 video RAE, 160K |
| `wm_dinov3.pt` | DINOv3 action-conditioned WM after NAVSIM fine-tuning, 8K |
| `wm_vjepa21.pt` | V-JEPA 2.1 action-conditioned WM after 4 Hz NAVSIM fine-tuning, 8K |
| `wam_dinov3.pt` | DINOv3 WAM, 30K |
| `wam_dinov3_eti_cache.pt` | DINOv3 ETI-cache WAM, 30K |
| `wam_vjepa21.pt` | V-JEPA 2.1 WAM, 30K |
| `stats_dinov3.pt` | DINOv3 latent mean and variance |
| `stats_vjepa21.pt` | V-JEPA 2.1 latent mean and variance |

Use the RAE and statistics from the same representation. The WM training recipes start on NuPlan and fine-tune on NAVSIM from a local training checkpoint. The released WM weights for both representations are ready for long rollouts.

## Backbone and training assets

Set `REWAM_BACKBONES` to the root of the following files:

```text
backbones/
  dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
  vjepa/vjepa21_encoder.pt
  disc/dino_vits8.pth
```

- Follow the [backbone download instructions](../README.md#download-and-place-dinov3-and-v-jepa-21-backbone-weights) for DINOv3 and V-JEPA 2.1.
- Both RAE training recipes need the DINO ViT-S/8 discriminator backbone, saved as `disc/dino_vits8.pth` under `$REWAM_BACKBONES`. LPIPS and VGG weights are retrieved during setup by the training code. [DINO download command](../README.md#download-the-dino-discriminator-backbone-for-rae-training)
