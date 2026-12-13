"""Shared two-stage NAVSIM v2 EPDMS evaluation for WAM agents."""

from __future__ import annotations

import logging
import os
import traceback
import warnings
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig
from tqdm import tqdm

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SceneFilter, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.run_pdm_score import (
    calculate_individual_mapping_scores,
    compute_final_scores,
    create_scene_aggregators,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

from evaluation.epdms import (
    InferenceSampler,
    _broadcast_object,
    _gather_results,
    _get_gt_images_from_scene,
    _save_bev_plot,
    _save_comparison_png,
    _save_comparison_video,
)

logger = logging.getLogger(__name__)


def _build_mappings(
    raw_mapping, scene_tokens: List[str], limit_mappings: int = 0
) -> Dict[Tuple[str, str], List[Tuple[str, str]]]:
    scene_token_set = set(scene_tokens)
    mappings: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for original_token, previous_token, two_stage_pairs in raw_mapping:
        if original_token in scene_token_set or previous_token in scene_token_set:
            mappings[(original_token, previous_token)] = [tuple(pair) for pair in two_stage_pairs]

    if limit_mappings > 0:
        mappings = dict(list(mappings.items())[:limit_mappings])
    return mappings


def _mapping_tokens(mappings: Dict[Tuple[str, str], List[Tuple[str, str]]]) -> set[str]:
    tokens = set()
    for stage_one_tokens, stage_two_pairs in mappings.items():
        tokens.update(stage_one_tokens)
        for pair in stage_two_pairs:
            tokens.update(pair)
    return tokens


def _history_only_sensor_config(sensor_config: SensorConfig, num_history_frames: int) -> SensorConfig:
    config = {}
    for field in fields(SensorConfig):
        value = getattr(sensor_config, field.name)
        config[field.name] = list(range(num_history_frames)) if value is True else value
    return SensorConfig(**config)


def _finalize_results(
    pdm_results: List[pd.DataFrame],
    mappings: Dict[Tuple[str, str], List[Tuple[str, str]]],
    proposal_sampling,
) -> pd.DataFrame:
    if not pdm_results:
        raise RuntimeError("No NAVHard tokens were evaluated")
    if not mappings:
        raise RuntimeError("No NAVHard two-stage mappings were selected")

    score_df = pd.concat(pdm_results, ignore_index=True)
    all_tokens_valid = bool(score_df["valid"].all())
    aggregation_valid = False
    try:
        score_df = create_scene_aggregators(mappings, score_df, proposal_sampling)
        score_df = compute_final_scores(score_df)
        aggregation_valid = True
    except Exception:
        logger.warning("Failed to calculate NAVHard pseudo-closed-loop weights or comfort:")
        traceback.print_exc()
        score_df["weight"] = 1.0
        if "two_frame_extended_comfort" not in score_df:
            score_df["two_frame_extended_comfort"] = np.nan
        if "score" not in score_df:
            score_df["score"] = np.nan

    internal_columns = {
        "multiplicative_metrics_prod",
        "weighted_metrics",
        "weighted_metrics_array",
        "pdm_score",
    }
    score_columns = [field.name for field in fields(PDMResults) if field.name not in internal_columns]
    score_columns.extend(["two_frame_extended_comfort", "score"])
    for column in score_columns:
        if column not in score_df:
            score_df[column] = np.nan
    if "frame_type" not in score_df:
        score_df["frame_type"] = None

    group_score, stage_one_score, stage_two_score = calculate_individual_mapping_scores(
        score_df[score_columns + ["token", "weight"]], mappings
    )

    stage_one_mask = score_df["frame_type"] == SceneFrameType.ORIGINAL
    stage_two_mask = score_df["frame_type"] == SceneFrameType.SYNTHETIC
    for column in score_columns:
        score_df.loc[stage_one_mask, f"{column}_stage_one"] = score_df.loc[stage_one_mask, column]
        score_df.loc[stage_two_mask, f"{column}_stage_two"] = score_df.loc[stage_two_mask, column]

    score_df.drop(columns=score_columns, inplace=True)
    score_df["score"] = score_df["score_stage_one"].combine_first(score_df["score_stage_two"])
    score_df.drop(columns=["score_stage_one", "score_stage_two"], inplace=True)

    stage_one_columns = [f"{column}_stage_one" for column in score_columns if column != "score"]
    stage_two_columns = [f"{column}_stage_two" for column in score_columns if column != "score"]
    output_columns = stage_one_columns + stage_two_columns + ["score"]
    score_df = score_df[["token", "valid"] + output_columns]

    summary_valid = aggregation_valid and all_tokens_valid
    summary_rows = []
    for token, summary, suffix in (
        ("extended_pdm_score_stage_one", stage_one_score, "stage_one"),
        ("extended_pdm_score_stage_two", stage_two_score, "stage_two"),
    ):
        row = pd.Series(index=score_df.columns, dtype=object)
        row["token"] = token
        row["valid"] = summary_valid
        row["score"] = summary.get("score", np.nan)
        for column in summary.index:
            if column not in {"token", "valid", "score"}:
                row[f"{column}_{suffix}"] = summary[column]
        summary_rows.append(row)

    combined_row = pd.Series(index=score_df.columns, dtype=object)
    combined_row["token"] = "extended_pdm_score_combined"
    combined_row["valid"] = summary_valid
    combined_row["score"] = group_score.get("score", np.nan)
    for column in stage_one_score.index:
        if column not in {"token", "valid", "score"}:
            combined_row[f"{column}_stage_one"] = stage_one_score[column]
    for column in stage_two_score.index:
        if column not in {"token", "valid", "score"}:
            combined_row[f"{column}_stage_two"] = stage_two_score[column]
    summary_rows.append(combined_row)

    return pd.concat([score_df, pd.DataFrame(summary_rows)], ignore_index=True)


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

    save_visualizations = bool(cfg.get("save_visualizations", False))
    vis_every_n = int(cfg.get("vis_every_n", 1))
    vis_dir = Path(cfg.get("vis_dir", "results_tmp/wam_navhard_vis"))
    if save_visualizations:
        vis_dir.mkdir(parents=True, exist_ok=True)

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling
    traffic_agents_policy = instantiate(cfg.traffic_agents_policy.reactive, simulator.proposal_sampling)

    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if not scene_filter.include_synthetic_scenes:
        raise ValueError("NAVHard two-stage evaluation requires include_synthetic_scenes=true")

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    if rank == 0:
        discovery_loader = SceneLoader(
            synthetic_sensor_path=None,
            original_sensor_path=None,
            data_path=Path(cfg.navsim_log_path),
            synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
            scene_filter=scene_filter,
            sensor_config=SensorConfig.build_no_sensors(),
        )
        mappings = _build_mappings(
            cfg.train_test_split.reactive_all_mapping,
            discovery_loader.tokens,
            int(cfg.get("limit_mappings", 0)),
        )
        eligible_tokens = set(discovery_loader.tokens_stage_one)
        eligible_tokens.update(discovery_loader.reactive_tokens_stage_two or [])
        selected_mapping_tokens = _mapping_tokens(mappings)
        invalid_mapping_tokens = sorted(selected_mapping_tokens - eligible_tokens)
        eligible_tokens &= selected_mapping_tokens

        cache_tokens = set(metric_cache_loader.tokens)
        missing_cache_tokens = sorted(eligible_tokens - cache_tokens)
        all_tokens = sorted(eligible_tokens & cache_tokens)
    else:
        mappings = {}
        invalid_mapping_tokens = []
        missing_cache_tokens = []
        all_tokens = []

    if use_ddp:
        mappings = _broadcast_object(mappings, src=0)
        invalid_mapping_tokens = _broadcast_object(invalid_mapping_tokens, src=0)
        missing_cache_tokens = _broadcast_object(missing_cache_tokens, src=0)
        all_tokens = _broadcast_object(all_tokens, src=0)

    if invalid_mapping_tokens:
        preview = ", ".join(invalid_mapping_tokens[:10])
        raise RuntimeError(
            f"NAVHard mapping references {len(invalid_mapping_tokens)} unavailable scene tokens: {preview}."
        )
    if missing_cache_tokens:
        preview = ", ".join(missing_cache_tokens[:10])
        raise RuntimeError(
            f"NAVHard metric cache is missing {len(missing_cache_tokens)} required tokens: {preview}. "
            "Regenerate the cache with train_test_split=navhard_two_stage."
        )
    if not all_tokens:
        raise RuntimeError(
            "No overlapping NAVHard tokens found. Check train_test_split, synthetic scene paths, and metric_cache_path."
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

    logger.info(f"[Rank {rank}] Initializing WAM agent...")
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    logger.info(f"[Rank {rank}] Agent initialized.")

    if rank == 0:
        logger.info(
            f"NAVHard two-stage EPDMS scoring of {len(all_tokens)} scenarios "
            f"from {len(mappings)} mappings on {world_size} GPU(s)."
        )

    sampler = InferenceSampler(len(all_tokens), rank, world_size)
    rank_tokens = [all_tokens[index] for index in sampler]
    logger.info(f"[Rank {rank}] Processing {len(rank_tokens)} tokens.")

    sensor_config = _history_only_sensor_config(agent.get_sensor_config(), scene_filter.num_history_frames)
    scene_loader = SceneLoader(
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=scene_filter,
        sensor_config=sensor_config,
    )

    local_results: List[pd.DataFrame] = []
    description = f"Rank {rank}" if use_ddp else "NAVHard EPDMS eval"
    for token in tqdm(rank_tokens, desc=description, disable=(rank != 0)):
        metric_cache = None
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            agent_input = scene_loader.get_agent_input_from_token(token)
            torch.manual_seed(3407)
            torch.cuda.manual_seed(3407)

            save_token_visualization = save_visualizations and len(local_results) % vis_every_n == 0
            if hasattr(agent, "compute_trajectory_for_token"):
                trajectory = agent.compute_trajectory_for_token(
                    token, agent_input
                )
            elif save_token_visualization and hasattr(agent, "compute_trajectory_with_video"):
                trajectory, generated_images = agent.compute_trajectory_with_video(agent_input)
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

            if save_token_visualization:
                try:
                    scene = scene_loader.get_scene_from_token(token)
                    _save_bev_plot(scene, trajectory, vis_dir, token)
                    if hasattr(agent, "compute_trajectory_with_video"):
                        height, width = generated_images.shape[2:4]
                        ground_truth_images = _get_gt_images_from_scene(scene, height, width)
                        _save_comparison_video(
                            ground_truth_images,
                            generated_images,
                            vis_dir,
                            token,
                            fps=int(cfg.get("sample_fps", 8)),
                        )
                        _save_comparison_png(ground_truth_images, generated_images, vis_dir, token)
                except Exception:
                    logger.warning(f"Visualization failed for {token}:")
                    traceback.print_exc()

        except Exception:
            logger.warning(f"[Rank {rank}] Agent failed for token {token}:")
            traceback.print_exc()
            score_row = pd.DataFrame([PDMResults.get_empty_results()])
            score_row["valid"] = False
            if metric_cache is not None:
                score_row["frame_type"] = metric_cache.scene_type

        score_row["token"] = token
        local_results.append(score_row)

    if use_ddp:
        gathered_results = _gather_results(local_results, world_size)
        pdm_results = gathered_results if rank == 0 else []
    else:
        pdm_results = local_results

    if rank != 0:
        dist.destroy_process_group()
        return

    score_df = _finalize_results(pdm_results, mappings, simulator.proposal_sampling)
    summary_tokens = {
        "extended_pdm_score_stage_one",
        "extended_pdm_score_stage_two",
        "extended_pdm_score_combined",
    }
    token_rows = score_df[~score_df["token"].isin(summary_tokens)]
    num_successful = int(token_rows["valid"].sum())
    num_failed = len(token_rows) - num_successful

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    csv_path = output_dir / f"{timestamp}.csv"
    score_df.to_csv(csv_path, index=False)

    combined_score = score_df.loc[
        score_df["token"] == "extended_pdm_score_combined", "score"
    ].iloc[0]
    logger.info(
        f"NAVHard evaluation complete.\n"
        f"  Successful: {num_successful}\n"
        f"  Failed: {num_failed}\n"
        f"  Combined Extended PDM Score: {combined_score}\n"
        f"  Results: {csv_path}"
    )

    if use_ddp:
        dist.destroy_process_group()
