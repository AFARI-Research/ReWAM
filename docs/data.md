# Data preparation

## NuPlan

### Downloaded layout

Download the NuPlan log databases, maps and front-camera sensor blobs. Arrange the unpacked archives as below for the example commands. If the download uses `splits/trainval/`, use the official split lists to place or symlink databases into the separate `train/` and `val/` directories. Preserve each image path relative to its sensor root as stored in the database. [NuPlan dataset setup](https://github.com/motional/nuplan-devkit/blob/master/docs/dataset_setup.md)

```text
data/nuplan/                              # NUPLAN_DATA_ROOT
├── maps/                                 # NUPLAN_MAPS_ROOT
│   ├── nuplan-maps-v1.0.json
│   └── <map-location>/<version>/map.gpkg
├── splits/
│   ├── train/<log>.db
│   ├── val/<log>.db
│   └── test/<log>.db
└── sensor_blobs/
    ├── train_set/<log>/CAM_F0/<frame>.jpg
    ├── val_set/<log>/CAM_F0/<frame>.jpg
    └── test_set/<log>/CAM_F0/<frame>.jpg
```

Set `NUPLAN_DATA_ROOT`, `NUPLAN_MAPS_ROOT` and `NUPLAN_PROCESSED_ROOT` before sourcing setup to use other locations. If your image blobs share one root, pass that root to `--sensor-root` for each split.

### Process camera sequences to 4 Hz

The tool samples every fifth 20 Hz database row. It extracts front-camera frames, frame tokens, ego poses, driving commands, velocity, acceleration and per-frame calibration. By default it undistorts and center-crops the images and updates the intrinsics. LiDAR timestamps come from the database. The required sensor blobs are the `CAM_F0` images.

```bash
source setup_uv_env.sh
source setup_navsim.sh v1
for split in train val test; do
  python tools/data/prepare_nuplan.py \
    --logs "$NUPLAN_DATA_ROOT/splits/$split" \
    --sensor-root "$NUPLAN_DATA_ROOT/sensor_blobs/${split}_set" \
    --maps-root "$NUPLAN_MAPS_ROOT" --output "$NUPLAN_PROCESSED_ROOT" \
    --split "$split" --resize-scale 0.5 --workers 8
done
python tools/data/build_sequence_index.py \
  --root "$NUPLAN_PROCESSED_ROOT" --splits train val test --num-workers 8
```

The default timestamp alignment uses all camera rows in the database. For a database with only front-camera rows, supply `--front-only-alignment` and check alignment against the official NAVSIM split before fine-tuning. The downstream model inputs are 272×480.

### Processed layout

The default output is `$NUPLAN_DATA_ROOT/processed_4hz/`. The mapping commands below add the files under `mappings/`.

```text
processed_4hz/                            # NUPLAN_PROCESSED_ROOT
├── train/
│   ├── sequence_index.pkl
│   └── <sequence>/
│       ├── images/CAM_F0/000000.png
│       └── metadata.pkl
├── val/
│   ├── sequence_index.pkl
│   └── <sequence>/...
├── test/
│   ├── sequence_index.pkl
│   └── <sequence>/...
└── mappings/
    ├── navtrain.pkl
    ├── navtest.pkl
    └── *.pkl.summary.json
```

## NAVSIM

### Downloaded layout

Download the official 2 Hz scene logs and sensor blobs. For WAM training, the official `navtrain` download provides the required subset of `trainval`. Download `test` for PDMS and EPDMS, and `navhard_two_stage` for NAVHard. Point `OPENSCENE_DATA_ROOT` at the unpacked dataset root. [NAVSIM download guide](https://github.com/autonomousvision/navsim/blob/main/docs/install.md)

```text
data/navsim/                              # OPENSCENE_DATA_ROOT
├── maps/                                 # Can share the NuPlan maps above
├── navsim_logs/
│   ├── trainval/<log>.pkl
│   └── test/<log>.pkl
├── sensor_blobs/
│   ├── trainval/<log>/CAM_F0/<frame>.jpg
│   └── test/<log>/CAM_F0/<frame>.jpg
└── navhard_two_stage/
    ├── openscene_meta_datas/
    ├── sensor_blobs/
    ├── synthetic_scene_pickles/<scene-token>.pkl
    └── synthetic_scenes_attributes.csv
```

Obtain the official [NAVSIM v1.1](https://github.com/autonomousvision/navsim/tree/v1.1) and [NAVSIM v2](https://github.com/autonomousvision/navsim/releases) checkouts for the benchmark split configurations. Set `NAVSIM_V1_SOURCE` and `NAVSIM_V2_SOURCE` to their paths. Set `NUPLAN_MAPS_ROOT` to the map directory used for cache generation and scoring.

### Training and evaluation outputs

2 Hz WAM training and evaluation read the unpacked layout directly. Frame decoding, undistortion and resizing happen during loading. WAM training builds its scene index on first use. Quantitative evaluation uses separate metric caches built with each benchmark's official devkit. The generated artifacts can be kept outside `OPENSCENE_DATA_ROOT`.

```text
outputs/                                  # Example REWAM_OUTPUT_ROOT
├── dataset_cache/
│   └── navtrain_trainval_CAM_F0.pkl       # Created by WAM training
└── metric_cache/
    ├── pdms/                             # NAVSIM v1 navtest
    │   ├── metadata/*.csv
    │   └── <log>/<scenario-type>/<token>/metric_cache.pkl
    ├── epdms/                            # NAVSIM v2 navtest
    └── navhard/                          # NAVSIM v2 navhard_two_stage
```

In each official devkit checkout, follow its version-specific environment and caching instructions. Use `train_test_split=navtest` for PDMS and EPDMS, and `train_test_split=navhard_two_stage` for NAVHard. HD maps are required for metric caching. Pass the matching cache root to `scripts/evaluate.sh --metric-cache`. [Official caching instructions](https://github.com/autonomousvision/navsim/blob/main/docs/cache.md)

### Map NAVSIM tokens to 4 Hz NuPlan frames for WM training at higher frame rate

The 4 Hz world model (WM) fine-tuning recipe uses `navtrain.pkl`. The mapping script reports and skips unmatched or insufficient-length windows to ensure data availability.

```bash
python tools/data/build_navsim_processed_4hz_mapping.py \
  --navsim-root "$NAVSIM_V1_SOURCE" --navsim-data-root "$OPENSCENE_DATA_ROOT" \
  --navsim-split navtrain --processed-root "$NUPLAN_PROCESSED_ROOT" \
  --processed-split train val --output "$NUPLAN_PROCESSED_ROOT/mappings/navtrain.pkl"
python tools/data/build_navsim_processed_4hz_mapping.py \
  --navsim-root "$NAVSIM_V1_SOURCE" --navsim-data-root "$OPENSCENE_DATA_ROOT" \
  --navsim-split navtest --processed-root "$NUPLAN_PROCESSED_ROOT" \
  --processed-split test --output "$NUPLAN_PROCESSED_ROOT/mappings/navtest.pkl"
```
