"""Score a WAM using NAVSIM PDMS, EPDMS, or the two-stage NAVHard protocol."""

import argparse
import importlib
import os
from pathlib import Path

from omegaconf import OmegaConf
import torch


def benchmark_split(source, name):
    directory = Path(source) / "navsim/planning/script/config/common/train_test_split"
    split = OmegaConf.load(directory / f"{name}.yaml")
    defaults = split.pop("defaults", [])
    filter_name = next((item["scene_filter"] for item in defaults
                        if OmegaConf.is_dict(item) and "scene_filter" in item), name)
    split.scene_filter = OmegaConf.load(directory / "scene_filter" / f"{filter_name}.yaml")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("pdms", "epdms", "navhard"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--metric-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if "model" in cfg:
        cfg.agent.model_config = args.config
    version = "V1" if args.benchmark == "pdms" else "V2"
    cfg.train_test_split = benchmark_split(os.environ[f"NAVSIM_{version}_SOURCE"],
                                           "navhard_two_stage" if args.benchmark == "navhard" else "navtest")
    cfg.scorer = cfg.scorer_pdms if args.benchmark == "pdms" else cfg.scorer_epdms
    cfg.metric_cache_path = args.metric_cache
    cfg.output_dir = args.output
    cfg.limit_tokens = args.limit
    cfg.limit_mappings = args.limit
    cfg.verbose = False
    cfg.gpu = torch.cuda.is_available()
    cfg.logger_level = "info"
    cfg.logger_format_string = None
    if args.steps is not None:
        cfg.agent.num_inference_steps = args.steps
    if args.precision is not None:
        cfg.agent.precision = args.precision
    Path(args.output).mkdir(parents=True, exist_ok=True)
    importlib.import_module(f"evaluation.{args.benchmark}").run(cfg)


if __name__ == "__main__":
    main()
