<h1 align="center">[ICLR 2027] 🤖 ReWAM: A Unified Framework for Representation-Centric Analysis of World-Action Modeling</h1>


<p align="center">
  <a href="https://wswdx.github.io/">Dongxu Wei</a>
  &nbsp;·&nbsp;
  <a href="mailto:mqhuang1211@gmail.com">Minqing Huang</a>
  &nbsp;·&nbsp;
  <a href="mailto:zhoutingguang@qianli-drive.com">Tingguang Zhou</a>
  &nbsp;·&nbsp;
  <a href="mailto:zhouhangning@qianli-drive.com">Hangning Zhou†</a>
  &nbsp;·&nbsp;
  <a href="mailto:tanfeiyang@qianli-drive.com">Feiyang Tan</a>
  &nbsp;·&nbsp;<br>
  <a href="mailto:ym@qianli-drive.com">Mu Yang</a>
  &nbsp;·&nbsp;
  <a href="https://ethliup.github.io/">Peidong Liu✉️</a>
</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.22746">Paper</a> |
  <a href="https://wswdx.github.io/ReWAM">Project Page</a> |
  <a href="https://huggingface.co/tracywei/ReWAM">Models</a>
</h3>

<p align="center">If you find this repository useful, please consider giving it a star 🌟.</p>


## News

- **2026-12-17** — Our paper is accepted to ICLR 2027 with ratings of 4/3/3. Congrats to all co-authors 🎉.
- **2026-12-15** — Code and pretrained weights released.
- **2026-12-15** — Paper was released on [arXiv](https://arxiv.org/abs/2612.22746).


## Overview
**ReWAM is light-weight (698M params) but achieves strong planning performance, reaching 91.6 PDMS on NAVSIM-v1 and 91.7 EPDMS on NAVSIM-v2. Its efficient variant can even retain the performance with only 59 ms inference time cost.**

In this repository, we use DINOv3 and V-JEPA 2.1 as examples to show how the ReWAM framework works with ViT-style image and video encoders, respectively.

*Users can follow the corresponding RAE recipe as a starting point to integrate other encoders, such as SigLIP2 or Depth Anything 3 (DA3), and build a custom world representation for world modeling and world-action modeling. We also encourage users to extend ReWAM to build representation-centric models for robotic manipulation. Pull requests are welcome!*

![ReWAM framework overview](assets/teaser.png)

## Installation

Use Python>=3.11 with a PyTorch 2.6 CUDA-compatible driver.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps 'nuplan-devkit @ git+https://github.com/motional/nuplan-devkit.git@nuplan-devkit-v1.2'
source setup_uv_env.sh
```

## Prepare weights

ReWAM weights are hosted on both registries. [Hugging Face · tracywei/ReWAM](https://huggingface.co/tracywei/ReWAM) · [ModelScope · despertracy/ReWAM](https://modelscope.cn/models/despertracy/ReWAM)

From the repository root, source `setup_uv_env.sh` and choose either download command. Both save the weights under `$REWAM_WEIGHTS` (default `weights/`).

**Hugging Face**

```bash
hf download tracywei/ReWAM \
  rae_dinov3.pt rae_vjepa21.pt stats_dinov3.pt stats_vjepa21.pt \
  wam_dinov3.pt wam_vjepa21.pt wam_dinov3_eti_cache.pt wm_dinov3.pt wm_vjepa21.pt \
  --local-dir "$REWAM_WEIGHTS"
```

**ModelScope**

```bash
modelscope download --model despertracy/ReWAM --local_dir "$REWAM_WEIGHTS" \
  rae_dinov3.pt rae_vjepa21.pt stats_dinov3.pt stats_vjepa21.pt \
  wam_dinov3.pt wam_vjepa21.pt wam_dinov3_eti_cache.pt wm_dinov3.pt wm_vjepa21.pt
```

### Download and place DINOv3 and V-JEPA 2.1 backbone weights

Place the original DINOv3 ViT-L/16 PyTorch weights at `backbones/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`. Torch Hub retrieves the pinned model code on first use. [DINOv3 weights](https://github.com/facebookresearch/dinov3#pretrained-models)

Download the original V-JEPA 2.1 ViT-L checkpoint `vjepa2_1_vitl_dist_vitG_384.pt` and save it as `backbones/vjepa/vjepa21_encoder.pt`. [V-JEPA 2.1 weights](https://github.com/facebookresearch/vjepa2#pretrained-models)

### Download the DINO discriminator backbone for RAE training

Both the DINOv3 and V-JEPA 2.1 RAE training recipes load the DINO ViT-S/8 discriminator backbone for adversarial loss computation. After sourcing `setup_uv_env.sh`, save the pretrained weights to `$REWAM_BACKBONES/disc/dino_vits8.pth` (by default `backbones/disc/dino_vits8.pth`). [Official DINO pretrained models](https://github.com/facebookresearch/dino#pretrained-models)

```bash
mkdir -p "$REWAM_BACKBONES/disc"
curl --fail --location \
  'https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth' \
  --output "$REWAM_BACKBONES/disc/dino_vits8.pth"
```

See the weight table for checkpoint versions. To use other directories, set `REWAM_WEIGHTS` and `REWAM_BACKBONES` before sourcing `setup_uv_env.sh`. [Weight table](weights/README.md)

## Prepare data

The 2 Hz WAM trains and evaluates directly on the unpacked NAVSIM logs and sensor blobs. Quantitative evaluation also uses the official metric caches. The [data preparation guide](docs/data.md) shows the directory layouts and how to prepare 4 Hz NuPlan sequences and NAVSIM token mappings for world model inference at higher frame rate.

## Quick inference

### Standard WAM rollout

[![Watch the standard WAM demo showing recorded and generated turns alongside the BEV trajectories](assets/consistent_world_action.jpg)](https://wswdx.github.io/ReWAM/assets/videos/consistent_world_action.mp4)

The example looks up `navtest` token `ac019d81388056be` in the native NAVSIM 2 Hz logs. Standalone WAM visualization uses the corresponding logs, the camera blobs, the maps, and the WAM weights. The model takes four history images and the observed driving command. The resulting `comparison.mp4` shows 4-second future GT, generated future video, generated future trajectory, and a fixed-view BEV with GT map and object annotations. Both front-camera panels show the remaining trajectory on each frame.

```bash
source setup_navsim.sh
python scripts/infer_wam.py \
  --config configs/wam_dinov3_eval.yaml --weights "$REWAM_WEIGHTS/wam_dinov3.pt" \
  --token ac019d81388056be \
  --steps 10 --seed 3407 --commands observed --output outputs/inference
```

For V-JEPA 2.1, use `configs/wam_vjepa21_eval.yaml` and `wam_vjepa21.pt` with the matching `stats_vjepa21.pt`. Step counts `--steps` specify the diffusion sampling steps.

### Counterfactual reasoning

[![Watch the same driving history lead to different futures under left, straight, and right commands](assets/counterfactual_imagination.jpg)](https://wswdx.github.io/ReWAM/assets/videos/counterfactual_imagination.mp4)

The example uses the native NAVSIM 2 Hz camera window for token `87f7b4b94e2b5264`. You can specify any NAVSIM token to visualize the generated outcomes of different commands for specific cases. Each command shares the same four history frames, ego state and sampling seed. The 2×2 `counterfactual_comparison.mp4` shows GT, Left, Straight and Right with trajectories projected onto each frame. The script also saves the individual panels as 2 FPS videos.

```bash
source setup_navsim.sh
python scripts/infer_wam.py \
  --config configs/wam_dinov3_eval.yaml --weights "$REWAM_WEIGHTS/wam_dinov3.pt" \
  --token 87f7b4b94e2b5264 --steps 10 --seed 3407 \
  --commands left straight right --output outputs/counterfactual
```

### WM + WAM long-horizon rollouts

[![Watch the world model and planner roll out up to 60 seconds from a shared driving history](assets/long_horizon.jpg)](https://wswdx.github.io/ReWAM/assets/videos/long_horizon.mp4)

Pass `--token` to select an anchor as context in the processed 4 Hz NuPlan test sequences. The launcher finds the corresponding consecutive history frames through the anchor and any available GT frames after it. The default horizon is 60 seconds. Use `generation.future_frames=16` for a four-second check.

```bash
bash scripts/rollout.sh dinov3 --token 93080b4cb0435e4a generation.future_frames=16
```

The files are written under `outputs/rollout_dinov3/<token>/`. The 4 FPS comparison video places GT above the generated frames with a green trajectory overlay. When GT runs out, the upper panel displays a message on black while the lower panel continues through the requested horizon.

V-JEPA 2.1 uses the released `wm_vjepa21.pt` and `wam_vjepa21.pt` under `$REWAM_WEIGHTS`.

```bash
bash scripts/rollout.sh vjepa21 --token 93080b4cb0435e4a generation.future_frames=16
```

DINOv3 subsamples the WM's frame latents for the 2 Hz WAM. V-JEPA 2.1 encodes two frames per latent, so its planner re-encodes the 2 Hz subsample of the decoded RGB history. Its WM continues to autoregress on 4 Hz tubelet latents. In both chains, WAM proposes four seconds of motion and replans every two seconds. Set `driving_command.source=gt` to follow the real-world GT commands and hold the last command after the sequence ends. However, since GT future and generated future are gradually unmatched as autoregressive rollout proceeding, it does not ensure meaningful long-horizon rollout results. Therefore, we use `straight` by default for stablization.

## Train

All recipes are complete YAML files under `configs/`. Increase `NPROC_PER_NODE` to control the local GPU count and change `training.batch_size` to control the batch size per GPU. Use unique `EXPERIMENT_NAME` values for separate runs. Save generated weight files separately from resumable training state.

### Stage 1 — RAE training and latent statistics computing

```bash
NPROC_PER_NODE=8 bash scripts/train.sh rae rae_dinov3_train
NPROC_PER_NODE=8 bash scripts/train.sh rae rae_vjepa21_train
```

After training your own RAE, export its EMA weights and compute the latent mean and variance over the processed NuPlan training split. Use a dedicated `REWAM_WEIGHTS` directory for your new exports.

#### DINOv3

```bash
python tools/export_weights.py \
  "$REWAM_OUTPUT_ROOT/rae_dinov3_train/checkpoints/iter-00120000.pt" \
  "$REWAM_WEIGHTS/rae_dinov3.pt" --state-key ema

python scripts/calculate_latent_stats.py --config configs/rae_dinov3_train.yaml \
  --rae_ckpt "$REWAM_WEIGHTS/rae_dinov3.pt" --output "$REWAM_WEIGHTS/stats_dinov3.pt" \
  --subsequence_length 1 --num_samples 10000
```

DINOv3 uses one image per sample. The resulting `stats_dinov3.pt` contains `mean` and `var` tensors of shape `[1024, 17, 30]`. Use it with the matching `rae_dinov3.pt` for WM and WAM.

#### V-JEPA 2.1

```bash
python tools/export_weights.py \
  "$REWAM_OUTPUT_ROOT/rae_vjepa21_train/checkpoints/iter-00160000.pt" \
  "$REWAM_WEIGHTS/rae_vjepa21.pt" --state-key ema
python scripts/calculate_latent_stats.py --config configs/rae_vjepa21_train.yaml \
  --rae_ckpt "$REWAM_WEIGHTS/rae_vjepa21.pt" --output "$REWAM_WEIGHTS/stats_vjepa21.pt" \
  --subsequence_length 4 --num_samples 20000
```

### Stage 2 — WM training

Pretrain the action-conditioned WM on 4 Hz NuPlan.

```bash
NPROC_PER_NODE=8 bash scripts/train.sh wm wm_dinov3_train
NPROC_PER_NODE=8 bash scripts/train.sh wm wm_vjepa21_train
```

Fine-tune on 4 Hz NAVSIM using the exact-token `navtrain.pkl` mapping. Each recipe initializes from its local step-60,000 NuPlan checkpoint under `REWAM_OUTPUT_ROOT`. If you customized the pretraining output directory or step, pass `training.load_from=/path/to/checkpoint.pt`.

```bash
NPROC_PER_NODE=8 bash scripts/train.sh wm wm_dinov3_train_navsim
NPROC_PER_NODE=8 bash scripts/train.sh wm wm_vjepa21_train_navsim
```

WM training sample videos show the recorded future frames on top and the generated future frames below. The generated row includes a frame-by-frame projection of the ego trajectory from the dataset.

### Stage 3 — WAM training

```bash
NPROC_PER_NODE=8 bash scripts/train.sh wam wam_dinov3_train
NPROC_PER_NODE=8 bash scripts/train.sh wam wam_vjepa21_train
```

WAM starts from scratch (for fast verification) or initialized from the above pretrained WM (our released version), and trains on the 2 Hz NAVSIM `navtrain` split with four history and eight future frames. These recipes use a frozen RAE and its matching latent statistics. The exported inference weights include the frozen RAE parameters.

#### DINOv3 ETI-cache

Execute-then-imagine-cache (ETI-Cache) samples a clean action trajectory during training and uses it to condition future video prediction. The video loss backpropagates through the action sampling steps. The recipe uses the same DINOv3 RAE and latent statistics as the joint WAM.

```bash
NPROC_PER_NODE=8 bash scripts/train.sh wam wam_dinov3_eti_cache_train
```

## Quantitative WAM evaluation

Reproduction reference scores for the released DINOv3 joint-denoising WAM (IWE). [Project results](https://wswdx.github.io/ReWAM/#planning)

| Benchmark | Split | Metric | Reference score |
| --- | --- | --- | ---: |
| NAVSIM v1 | `navtest` | PDMS | 91.6 |
| NAVSIM v2 | `navtest` | EPDMS | 91.7 |
| NAVSIM v2 | `navhard_two_stage` | EPDMS | 39.3 |

Run all three commands from the same shell. The launcher selects the NAVSIM backend for each run.

Set `NPROC_PER_NODE` to the number of GPUs you want to use. The eight-process examples require eight GPUs visible to PyTorch. If you set `CUDA_VISIBLE_DEVICES` for a single-GPU run, update it before increasing `NPROC_PER_NODE`.

Generate each metric cache using the matching NAVSIM version and split. Use `pdms` for NAVSIM v1 `navtest`, `epdms` for NAVSIM v2 `navtest` and `navhard` for NAVSIM v2 `navhard_two_stage`. The release contains the relevant scoring code and the v2 human-penalty filter implementation used by this project. [NAVSIM metric caching guide](https://github.com/autonomousvision/navsim/blob/main/docs/cache.md)

```bash
NPROC_PER_NODE=8 bash scripts/evaluate.sh pdms dinov3 --metric-cache "$NAVSIM_V1_CACHE" --output outputs/pdms
NPROC_PER_NODE=8 bash scripts/evaluate.sh epdms dinov3 --metric-cache "$NAVSIM_V2_CACHE" --output outputs/epdms
NPROC_PER_NODE=8 bash scripts/evaluate.sh navhard dinov3 --metric-cache "$NAVHARD_CACHE" --output outputs/navhard
```

Use `vjepa21` as the model argument for the K1 joint WAM. `--limit 1` selects one token for fast verification of PDMS and EPDMS, or one complete two-stage mapping for NAVHard. Evaluation runs omit RGB decoding by default.

#### DINOv3 ETI-cache

ETI-cache scores actions sampled with a history attention cache. Future video generation runs only for video visualization. The commands below use the sampling grid sizes from the original benchmark runs.

```bash
NPROC_PER_NODE=8 bash scripts/evaluate.sh pdms dinov3_eti_cache --metric-cache "$NAVSIM_V1_CACHE" --output outputs/pdms_eti_cache
NPROC_PER_NODE=8 bash scripts/evaluate.sh epdms dinov3_eti_cache --metric-cache "$NAVSIM_V2_CACHE" --output outputs/epdms_eti_cache
NPROC_PER_NODE=8 bash scripts/evaluate.sh navhard dinov3_eti_cache --metric-cache "$NAVHARD_CACHE" --output outputs/navhard_eti_cache
```

## Acknowledgement

We thank these projects for their contributions to the open-source community: [NAVSIM](https://github.com/autonomousvision/navsim),
[nuPlan](https://github.com/motional/nuplan-devkit),
[RAE](https://github.com/bytetriper/RAE),
[RAEv2](https://github.com/nanovisionx/RAEv2),
[ReCogDrive](https://github.com/xiaomi-research/recogdrive),
[Epona](https://github.com/Kevin-thu/Epona),
[DriveVLA-W0](https://github.com/BraveGroup/DriveVLA-W0),
[DriveVA](https://github.com/xiaomi-mlab/DriveVA), etc.

## Citation

If you use ReWAM in your research, please cite:

```bibtex
@misc{wei2026rewam,
      title={ReWAM: A Unified Framework for Representation-Centric Analysis of World-Action Modeling}, 
      author={Dongxu Wei and Minqing Huang and Tingguang Zhou and Hangning Zhou and Feiyang Tan and Mu Yang and Peidong Liu},
      year={2026},
      eprint={2612.22746},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.22746}, 
}
```
