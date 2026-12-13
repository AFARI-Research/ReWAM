import os
import sys
from omegaconf import OmegaConf
import logging
from typing import Optional, Tuple


def create_logger(directory, name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
        if directory is not None:
            logger.addHandler(logging.FileHandler(os.path.join(directory, "log.txt")))
    logger.setLevel(logging.INFO if directory is not None else logging.ERROR)
    return logger

def configure_experiment_dirs(cfg, rank) -> Tuple[str, str, str, logging.Logger]:
    experiment_name = os.environ.get("EXPERIMENT_NAME", cfg.get("experiment_name", "train"))
    results_dir = cfg.get("results_dir", "results")
    experiment_dir = os.path.join(results_dir, experiment_name)

    # If an external checkpoint directory is specified, use it instead of
    # the default {experiment_dir}/checkpoints (e.g. NAS mount to save space).
    ckpt_dir_override = cfg.get("checkpoint_dir", None)
    if ckpt_dir_override is not None:
        checkpoint_dir = os.path.join(ckpt_dir_override, experiment_name) if not os.path.isabs(ckpt_dir_override) else ckpt_dir_override
    else:
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")

    sample_dir = os.path.join(experiment_dir, "samples")
    if rank == 0:
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(sample_dir, exist_ok=True)
        logger = create_logger(experiment_dir, 'rewam')
        logger.info(f"Experiment directory created at {experiment_dir}")
        if checkpoint_dir != os.path.join(experiment_dir, "checkpoints"):
            logger.info(f"Checkpoint directory: {checkpoint_dir}")
    else:
        logger = create_logger(None, 'rewam')
    return experiment_dir, checkpoint_dir, sample_dir, logger
def find_resume_checkpoint(resume_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint file in the resume directory.

    If ``resume_dir`` is a directory that directly contains ``.pt`` / ``.ckpt``
    files, they are scanned directly.  Otherwise ``resume_dir/checkpoints`` is
    searched (legacy behaviour for experiment directories).

    Args:
        resume_dir: Path to a checkpoint directory *or* an experiment directory
                    (which contains a ``checkpoints`` subdirectory).

    Returns:
        Path to the latest checkpoint file, or ``None`` if none found.
    """
    if not os.path.exists(resume_dir):
        raise ValueError(f"Resume directory {resume_dir} does not exist.")

    # If the directory itself contains .pt files, use it directly (external ckpt dir)
    direct_ckpts = [
        os.path.join(resume_dir, f)
        for f in os.listdir(resume_dir)
        if f.endswith(".pt") or f.endswith(".ckpt") or f.endswith(".safetensor")
    ]
    if direct_ckpts:
        checkpoints = sorted(
            direct_ckpts,
            key=lambda x: int(os.path.basename(x).split("-")[1].split(".")[0]),
        )
        return checkpoints[-1]

    # Fall back to {resume_dir}/checkpoints
    checkpoint_dir = os.path.join(resume_dir, "checkpoints")
    if not os.path.exists(checkpoint_dir):
        return None
    checkpoints = [
        os.path.join(checkpoint_dir, f)
        for f in os.listdir(checkpoint_dir)
        if f.endswith(".pt") or f.endswith(".ckpt") or f.endswith(".safetensor")
    ]
    if len(checkpoints) == 0:
        return None
    checkpoints = sorted(
        checkpoints,
        key=lambda x: int(os.path.basename(x).split("-")[1].split(".")[0]),
    )
    return checkpoints[-1]

def save_worktree(
    path: str,
    config: OmegaConf,  
) -> None:
    OmegaConf.save(config, os.path.join(path, "config.yaml"))

if __name__ == "__main__":
    experiment_dir = sys.argv[1]
    ckpt_path = find_resume_checkpoint(experiment_dir)
    print(f"Latest checkpoint found at: {ckpt_path}")
