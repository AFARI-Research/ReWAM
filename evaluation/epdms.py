"""Shared single-stage NAVSIM v2 EPDMS evaluation for WAM agents."""

from __future__ import annotations

import logging
import os
import traceback
import warnings
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from omegaconf import DictConfig
from tqdm import tqdm

from nuplan.planning.script.builders.logging_builder import build_logger

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.dataclasses import PDMResults, SensorConfig
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.run_pdm_score_one_stage import (
    compute_final_scores,
    create_scene_aggregators,
    infer_start_adjacent_mapping,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy

logger = logging.getLogger(__name__)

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
    objects = [obj if dist.get_rank() == src else None]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]


def _gather_results(local_results: List[pd.DataFrame], world_size: int) -> List[pd.DataFrame]:
    """Gather per-rank results into a single list on rank 0."""
    gathered: List[Optional[List[pd.DataFrame]]] = [None] * world_size
    dist.all_gather_object(gathered, local_results)
    all_results: List[pd.DataFrame] = []
    if dist.get_rank() == 0:
        for rank_results in gathered:
            all_results.extend(rank_results or [])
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


def _build_traffic_agents_policy(cfg: DictConfig, simulator: PDMSimulator) -> AbstractTrafficAgentsPolicy:
    if cfg.traffic_agents == "non_reactive":
        policy_cfg = cfg.traffic_agents_policy.non_reactive
    elif cfg.traffic_agents == "reactive":
        policy_cfg = cfg.traffic_agents_policy.reactive
    else:
        raise ValueError(f"Unknown traffic_agents mode: {cfg.traffic_agents}")
    return instantiate(policy_cfg, simulator.proposal_sampling)


def _finalize_results(pdm_results: List[pd.DataFrame], proposal_sampling) -> pd.DataFrame:
    if not pdm_results:
        raise RuntimeError("No NAVSIM tokens were evaluated")
    raw_df = pd.concat(pdm_results, ignore_index=True)
    valid_df = raw_df[raw_df["valid"]].copy()
    failed_df = raw_df[~raw_df["valid"]].copy()

    if not valid_df.empty:
        adjacent_mapping = infer_start_adjacent_mapping(valid_df)
        if adjacent_mapping:
            valid_df = create_scene_aggregators(adjacent_mapping, valid_df, proposal_sampling)
        else:
            valid_df["two_frame_extended_comfort"] = np.nan
            valid_df.drop(columns=["ego_simulated_states"], inplace=True)
        valid_df = compute_final_scores(valid_df)

    internal_columns = {
        "multiplicative_metrics_prod",
        "weighted_metrics",
        "weighted_metrics_array",
        "pdm_score",
    }
    score_cols = [field.name for field in fields(PDMResults) if field.name not in internal_columns]
    score_cols.extend(["two_frame_extended_comfort", "score"])

    for column in score_cols:
        if column not in valid_df:
            valid_df[column] = np.nan
        if column not in failed_df:
            failed_df[column] = np.nan

    token_df = pd.concat(
        [valid_df[["token", "valid"] + score_cols], failed_df[["token", "valid"] + score_cols]],
        ignore_index=True,
    ).sort_values("token")

    if not valid_df.empty:
        average_row = valid_df[score_cols].mean(skipna=True)
        average_row["token"] = "average_all_frames"
        average_row["valid"] = failed_df.empty
        token_df.loc[len(token_df)] = average_row

    return token_df


def run(cfg: DictConfig) -> None:
    build_logger(cfg)

    local_rank = int(os.getenv("LOCAL_RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    rank = int(os.getenv("RANK", 0))
    use_ddp = world_size > 1

    if use_ddp:
        dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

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
    traffic_agents_policy = _build_traffic_agents_policy(cfg, simulator)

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
            original_sensor_path=None,
            data_path=Path(cfg.navsim_log_path),
            scene_filter=scene_filter, sensor_config=SensorConfig.build_no_sensors(),
        )
        all_tokens = sorted(set(scene_loader_all.tokens) & set(metric_cache_loader.tokens))
    else:
        all_tokens = []

    if use_ddp:
        all_tokens = _broadcast_object(all_tokens, src=0)

    if not all_tokens:
        raise RuntimeError(
            "No overlapping tokens found between the selected split and metric cache. "
            "Build a NAVSIM v2 metric cache and check metric_cache_path."
        )
    sample_cache = metric_cache_loader.get_from_token(all_tokens[0])
    required_cache_fields = (
        "human_trajectory",
        "past_human_trajectory",
        "map_parameters",
        "scene_type",
        "timepoint",
        "log_name",
    )
    missing_cache_fields = [field for field in required_cache_fields if not hasattr(sample_cache, field)]
    if missing_cache_fields:
        raise RuntimeError(
            "metric_cache_path does not contain a compatible NAVSIM v2 cache; "
            f"missing fields: {missing_cache_fields}"
        )

    limit_tokens = cfg.get("limit_tokens", 0)
    if limit_tokens and limit_tokens > 0:
        all_tokens = all_tokens[:limit_tokens]

    if rank == 0:
        logger.info(f"EPDMS scoring of {len(all_tokens)} scenarios on {world_size} GPU(s).")

    # ---- Per-rank token subset ----
    sampler = InferenceSampler(len(all_tokens), rank, world_size)
    my_tokens = [all_tokens[i] for i in sampler]
    if rank == 0:
        logger.info(f"[Rank {rank}] Processing {len(my_tokens)} tokens.")

    # ---- Build scene loader for agent ----
    scene_loader = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    local_results: List[pd.DataFrame] = []
    desc = f"Rank {rank}" if use_ddp else "EPDMS eval"

    for token in tqdm(my_tokens, desc=desc, disable=(rank != 0)):
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            agent_input = scene_loader.get_agent_input_from_token(token)
            torch.manual_seed(3407)
            torch.cuda.manual_seed(3407)

            do_vis = save_vis and (len(local_results) % vis_every_n == 0)
            if hasattr(agent, "compute_trajectory_for_token"):
                trajectory = agent.compute_trajectory_for_token(token, agent_input)
            elif do_vis and hasattr(agent, "compute_trajectory_with_video"):
                trajectory, gen_images = agent.compute_trajectory_with_video(agent_input)
            else:
                trajectory = agent.compute_trajectory(agent_input)

            score_row, ego_simulated_states = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=traffic_agents_policy,
            )
            score_row["valid"] = True
            score_row["log_name"] = metric_cache.log_name
            score_row["frame_type"] = metric_cache.scene_type
            score_row["start_time"] = metric_cache.timepoint.time_s
            end_pose = StateSE2(*trajectory.poses[-1])
            absolute_endpoint = relative_to_absolute_poses(metric_cache.ego_state.rear_axle, [end_pose])[0]
            score_row["endpoint_x"] = absolute_endpoint.x
            score_row["endpoint_y"] = absolute_endpoint.y
            score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
            score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
            score_row["ego_simulated_states"] = [ego_simulated_states]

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
            score_row = pd.DataFrame([PDMResults.get_empty_results()])
            score_row["valid"] = False

        score_row["token"] = token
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
        dist.destroy_process_group()
        return

    pdm_score_df = _finalize_results(pdm_results, simulator.proposal_sampling)
    has_average = bool((pdm_score_df["token"] == "average_all_frames").any())
    token_rows = pdm_score_df[pdm_score_df["token"] != "average_all_frames"]
    num_successful = int(token_rows["valid"].sum())
    num_token_rows = len(token_rows)
    num_failed = num_token_rows - num_successful

    # ---- Save ----
    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    csv_path = save_path / f"{timestamp}.csv"
    pdm_score_df.to_csv(csv_path, index=False)

    logger.info(
        f"Evaluation complete.\n"
        f"  Successful: {num_successful}\n"
        f"  Failed: {num_failed}\n"
        f"  Results: {csv_path}"
    )
    if has_average:
        avg_score = pdm_score_df.loc[pdm_score_df["token"] == "average_all_frames", "score"].iloc[0]
        logger.info(f"  Average Extended PDM Score: {avg_score:.4f}")

    if use_ddp:
        dist.destroy_process_group()
