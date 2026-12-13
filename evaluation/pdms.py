"""PDM Score evaluation script for WAM agent.

Supports both single-GPU and multi-GPU (DDP) evaluation.

Usage:
    cd "$OMNI4DWAM_ROOT"
    source setup_uv_env.sh
    source setup_navsim.sh

    # Single-GPU debug
    python evaluation/navsim-v1/navsim/planning/script/run_pdm_score_wam.py \\
        agent=wam_agent output_dir=results_tmp/wam_pdms \\
        limit_tokens=5 save_visualizations=true

    # Multi-GPU (launched via torchrun)
    torchrun --nproc_per_node=8 \\
        evaluation/navsim-v1/navsim/planning/script/run_pdm_score_wam.py \\
        agent=wam_agent output_dir=results_tmp/wam_pdms
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import traceback
import warnings
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

import hydra
import lzma
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from nuplan.planning.script.builders.logging_builder import build_logger

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import SceneLoader, SceneFilter, MetricCacheLoader
from navsim.common.dataclasses import SensorConfig, PDMResults
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.metric_caching.metric_cache import MetricCache

logger = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

class InferenceSampler:
    """Distributes token indices across DDP ranks."""
    def __init__(self, total_size: int, rank: int, world_size: int):
        shard_size = total_size // world_size
        left = total_size % world_size
        begin = sum(shard_size + int(r < left) for r in range(rank))
        end = begin + shard_size + int(rank < left)
        self._indices = list(range(begin, end))

    def __iter__(self):
        yield from self._indices

    def __len__(self):
        return len(self._indices)


def _broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast a picklable Python object from src to all ranks."""
    if not dist.is_initialized():
        return obj
    if dist.get_rank() == src:
        buf = pickle.dumps(obj)
        tensor = torch.ByteTensor(list(buf)).cuda()
        size = torch.tensor(len(tensor)).cuda()
    else:
        size = torch.tensor(0).cuda()
    dist.broadcast(size, src=src)
    if dist.get_rank() != src:
        tensor = torch.ByteTensor(size.item()).cuda()
    dist.broadcast(tensor, src=src)
    if dist.get_rank() != src:
        obj = pickle.loads(tensor.cpu().numpy().tobytes())
    return obj


def _gather_results(local_results: List[Dict], world_size: int) -> List[Dict]:
    """Gather per-rank results into a single list on rank 0."""
    serialized = pickle.dumps(local_results)
    local_tensor = torch.ByteTensor(list(serialized)).cuda()
    local_size = torch.tensor(len(local_tensor)).cuda()

    sizes = [torch.tensor(0).cuda() for _ in range(world_size)]
    dist.all_gather(sizes, local_size)

    max_size = max(s.item() for s in sizes)
    if local_tensor.shape[0] < max_size:
        local_tensor = torch.cat([local_tensor, torch.zeros(max_size - local_tensor.shape[0], dtype=torch.uint8).cuda()])

    gathered = [torch.empty(max_size, dtype=torch.uint8).cuda() for _ in range(world_size)]
    dist.all_gather(gathered, local_tensor)

    all_results = []
    if dist.get_rank() == 0:
        for i, g in enumerate(gathered):
            data = g[:sizes[i].item()].cpu().numpy().tobytes()
            all_results.extend(pickle.loads(data))
    return all_results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _save_bev_plot(scene, trajectory, vis_dir: Path, token: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from navsim.visualization.config import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG
    from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
    from navsim.visualization.plots import configure_bev_ax, configure_ax

    frame_idx = scene.scene_metadata.num_history_frames - 1
    fig, ax = plt.subplots(1, 1, figsize=BEV_PLOT_CONFIG["figure_size"])
    add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
    add_trajectory_to_bev_ax(ax, scene.get_future_trajectory(), TRAJECTORY_CONFIG["human"])
    add_trajectory_to_bev_ax(ax, trajectory, TRAJECTORY_CONFIG["agent"])
    configure_bev_ax(ax)
    configure_ax(ax)

    fig.savefig(vis_dir / f"{token}_bev.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def _get_gt_images_from_scene(scene, target_h: int, target_w: int) -> "torch.Tensor":
    import torch as _torch
    from torchvision.transforms import functional as TVF
    from PIL import Image

    frames = []
    n_hist = scene.scene_metadata.num_history_frames
    n_future = scene.scene_metadata.num_future_frames
    for i in range(n_hist + n_future):
        cam_f0 = scene.frames[i].cameras.cam_f0
        img = cam_f0.image
        if isinstance(img, (str, Path)):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype(np.uint8))
        # Undistort to match model input
        if cam_f0.intrinsics is not None and cam_f0.distortion is not None:
            import cv2
            img_np = np.array(img, dtype=np.uint8)
            K = np.array(cam_f0.intrinsics, dtype=np.float64)
            dist = np.array(cam_f0.distortion, dtype=np.float64).flatten()
            h, w = img_np.shape[:2]
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0.0, (w, h))
            img_np = cv2.undistort(img_np, K, dist, None, new_K)
            img = Image.fromarray(img_np)
        img = img.resize((target_w, target_h), Image.BILINEAR)
        frames.append(TVF.to_tensor(img))
    return _torch.stack(frames)


def _save_comparison_video(gt_images, pred_images, vis_dir: Path, token: str, fps: int = 8):
    import torch as _torch
    from torchvision.io import write_video

    n_frames = min(gt_images.shape[0], pred_images.shape[0])
    gt_v = (gt_images[:n_frames].float().clamp(0, 1) * 255).to(_torch.uint8).permute(0, 2, 3, 1).cpu()
    pred_v = (pred_images[:n_frames].float().clamp(0, 1) * 255).to(_torch.uint8).permute(0, 2, 3, 1).cpu()

    combined = []
    for i in range(n_frames):
        combined.append(_torch.cat([gt_v[i], pred_v[i]], dim=1))
    write_video(str(vis_dir / f"{token}_comparison.mp4"), _torch.stack(combined, dim=0), fps=fps)


def _save_comparison_png(gt_images, pred_images, vis_dir: Path, token: str):
    import torch as _torch
    from torchvision.utils import make_grid, save_image

    n_frames = min(gt_images.shape[0], pred_images.shape[0])
    gt_grid = make_grid(gt_images[:n_frames].float().clamp(0, 1), nrow=n_frames)
    pred_grid = make_grid(pred_images[:n_frames].float().clamp(0, 1), nrow=n_frames)
    save_image(_torch.cat([gt_grid, pred_grid], dim=1), vis_dir / f"{token}_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(cfg: DictConfig) -> None:
    build_logger(cfg)

    local_rank = int(os.getenv("LOCAL_RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    use_ddp = world_size > 1

    if use_ddp:
        dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # ---- Config ----
    save_vis: bool = cfg.get("save_visualizations", False)
    vis_every_n: int = cfg.get("vis_every_n", 1)
    vis_dir = Path(cfg.get("vis_dir", "results_tmp/wam_pdms_vis"))
    if save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    # ---- Build simulator & scorer ----
    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling

    # ---- Build and initialize agent (every rank loads its own copy) ----
    logger.info(f"[Rank {rank}] Initializing WAM agent...")
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    logger.info(f"[Rank {rank}] Agent initialized.")

    # ---- Discover tokens ----
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    if rank == 0:
        scene_loader_all = SceneLoader(
            sensor_blobs_path=None, data_path=Path(cfg.navsim_log_path),
            scene_filter=scene_filter, sensor_config=SensorConfig.build_no_sensors(),
        )
        all_tokens = sorted(set(scene_loader_all.tokens) & set(metric_cache_loader.tokens))
    else:
        all_tokens = []

    all_tokens = _broadcast_object(all_tokens, src=0)

    limit_tokens = cfg.get("limit_tokens", 0)
    if limit_tokens and limit_tokens > 0:
        all_tokens = all_tokens[:limit_tokens]

    if rank == 0:
        logger.info(f"PDMS scoring of {len(all_tokens)} scenarios on {world_size} GPU(s).")

    # ---- Per-rank token subset ----
    sampler = InferenceSampler(len(all_tokens), rank, world_size)
    my_tokens = [all_tokens[i] for i in sampler]
    if rank == 0:
        logger.info(f"[Rank {rank}] Processing {len(my_tokens)} tokens.")

    # ---- Build scene loader for agent ----
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    # ---- Evaluate ----
    local_results: List[Dict[str, Any]] = []
    failed_tokens: List[str] = []
    desc = f"Rank {rank}" if use_ddp else "PDMS eval"

    for token in tqdm(my_tokens, desc=desc, disable=(rank != 0)):
        score_row: Dict[str, Any] = {"token": token, "valid": True, "rank": rank}
        try:
            metric_cache_path = metric_cache_loader.metric_cache_paths[token]
            with lzma.open(metric_cache_path, "rb") as f:
                metric_cache: MetricCache = pickle.load(f)

            agent_input = scene_loader.get_agent_input_from_token(token)
            # Deterministic seed per token, matches train_wam.py periodic eval
            torch.manual_seed(3407)
            torch.cuda.manual_seed(3407)

            do_vis = save_vis and (len(local_results) % vis_every_n == 0)
            if hasattr(agent, "compute_trajectory_for_token"):
                trajectory = agent.compute_trajectory_for_token(token, agent_input)
            elif do_vis and hasattr(agent, "compute_trajectory_with_video"):
                trajectory, gen_images = agent.compute_trajectory_with_video(agent_input)
            else:
                trajectory = agent.compute_trajectory(agent_input)

            inference_time_ms = getattr(agent, "last_inference_time_ms", None)
            if inference_time_ms is not None:
                score_row["inference_time_ms"] = float(inference_time_ms)

            pdm_result = pdm_score(
                metric_cache=metric_cache, model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator, scorer=scorer,
            )
            score_row.update(asdict(pdm_result))

            if do_vis:
                try:
                    scene = scene_loader.get_scene_from_token(token)
                    sample_fps = cfg.get("sample_fps", 8)
                    _save_bev_plot(scene, trajectory, vis_dir, token)
                    if hasattr(agent, "compute_trajectory_with_video"):
                        gh, gw = gen_images.shape[2], gen_images.shape[3]
                        gt_imgs = _get_gt_images_from_scene(scene, gh, gw)
                        _save_comparison_video(gt_imgs, gen_images, vis_dir, token, fps=sample_fps)
                        _save_comparison_png(gt_imgs, gen_images, vis_dir, token)
                except Exception:
                    logger.warning(f"Visualization failed for {token}:")
                    traceback.print_exc()

        except Exception:
            logger.warning(f"[Rank {rank}] Agent failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False
            failed_tokens.append(token)

        local_results.append(score_row)

    # ---- Gather results across ranks ----
    if use_ddp:
        all_results = _gather_results(local_results, world_size)
        if rank == 0:
            pdm_results = all_results
        else:
            pdm_results = []
    else:
        pdm_results = local_results

    if rank != 0:
        dist.destroy_process_group() if use_ddp else None
        return

    # ---- Aggregate ----
    pdm_score_df = pd.DataFrame(pdm_results)
    num_successful = int(pdm_score_df["valid"].sum())
    num_failed = len(pdm_score_df) - num_successful

    valid_df = pdm_score_df[pdm_score_df["valid"] == True]  # noqa: E712
    inference_times = pd.to_numeric(
        pdm_score_df.get("inference_time_ms", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    if len(valid_df) > 0:
        score_cols = [c for c in valid_df.columns if c not in ("token", "valid", "rank")]
        avg_row = {c: valid_df[c].mean(skipna=True) for c in score_cols}
        if len(inference_times) > 0:
            avg_row["inference_time_ms"] = inference_times.mean()
        avg_row["token"] = "average"
        avg_row["valid"] = True
        avg_row["rank"] = -1
        pdm_score_df.loc[len(pdm_score_df)] = avg_row

    # ---- Save ----
    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    csv_path = save_path / f"{timestamp}.csv"
    pdm_score_df.to_csv(csv_path, index=False)

    efficiency_path = None
    if hasattr(agent, "get_efficiency_metadata"):
        efficiency = agent.get_efficiency_metadata()
        if len(inference_times) > 0:
            efficiency.update({
                "timed_samples": int(len(inference_times)),
                "average_inference_time_ms": float(inference_times.mean()),
                "timing_includes_codec_encoding": True,
                "timing_includes_codec_decoding": False,
                "warmup_samples_excluded": 0,
            })
            efficiency_path = save_path / f"{timestamp}_efficiency.json"
            with efficiency_path.open("w", encoding="utf-8") as file:
                json.dump(efficiency, file, indent=2)

    logger.info(
        f"Evaluation complete.\n"
        f"  Successful: {num_successful}\n"
        f"  Failed: {num_failed}\n"
        f"  Results: {csv_path}"
    )
    if len(valid_df) > 0:
        avg_score = valid_df["score"].mean()
        logger.info(f"  Average PDM Score: {avg_score:.4f}")
    if efficiency_path is not None:
        logger.info(
            "  Trainable parameters: %s\n"
            "  Average inference time: %.3f ms/sample (%d samples)\n"
            "  Efficiency results: %s",
            f"{efficiency.get('trainable_parameters', 0):,}",
            efficiency["average_inference_time_ms"],
            efficiency["timed_samples"],
            efficiency_path,
        )

    if use_ddp:
        dist.destroy_process_group()
