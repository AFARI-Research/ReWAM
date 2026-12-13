from torch import Tensor
from colorama import Fore
from torch.distributed import get_rank, is_initialized
from logging import getLogger

logger = getLogger(__name__)


def is_main_process() -> bool:
    """Check if the current process is the main process."""
    return not is_initialized() or get_rank() == 0


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


def red(text: str) -> str:
    return f"{Fore.RED}{text}{Fore.RESET}"


def green(text: str) -> str:
    return f"{Fore.GREEN}{text}{Fore.RESET}"


def yellow(text: str) -> str:
    return f"{Fore.YELLOW}{text}{Fore.RESET}"


def lred(text: str) -> str:
    return f"{Fore.LIGHTRED_EX}{text}{Fore.RESET}"  # Colorama does not have orange, using yellow as a substitute


def print_config(config, indent: int = 0):
    """Prints the configuration in a readable format.
    Args:
        config: dataclass, the configuration object to logger.info.
    """
    # only logger.info at the main process when using distributed training
    if not is_main_process():
        return
    if indent == 0:
        logger.info(cyan("=====Configuration====="))
    for field, value in config.__dict__.items():
        # if value is dataclass, recursively logger.info its fields
        if hasattr(value, "__dict__"):
            logger.info(f"{' ' * indent}{cyan(field)}:")
            print_config(value, indent + 2)
        else:
            # otherwise, logger.info the field and its value
            if isinstance(value, str):
                value = f'"{value}"'
            elif isinstance(value, list):
                value = ", ".join(
                    f'"{v}"' if isinstance(v, str) else str(v) for v in value
                )
            elif isinstance(value, dict):
                value = ", ".join(
                    f'"{k}": "{v}"' if isinstance(v, str) else f"{k}: {v}"
                    for k, v in value.items()
                )
            elif isinstance(value, bool):
                value = "True" if value else "False"
            elif isinstance(value, int):
                value = str(value)
            elif isinstance(value, float):
                value = f"{value:.4g}"
            else:
                value = str(value)
            field = f"{' ' * indent}{field}"
            logger.info(f"{cyan(field)}: {value}")
    if indent == 0:
        logger.info(cyan("========================"))


def print_data_info(batch: dict[str, Tensor | list], step: int = -1):
    """
    print data info in a readable format.
    batch format:
    {
        "dataset_name": list[str],
        "seq_name": list[str],
        "seq_sampled_ids": list[Tensor],
        "seq_scale": list[Tensor],
        "seq_images": Tensor,
        "seq_depths": Tensor,
        "seq_intrinsics": Tensor,
        "seq_extrinsics": Tensor,
        "seq_world_points": Tensor,
        "seq_cam_points": Tensor,
        "seq_point_masks": Tensor,
        "seq_query_points": Tensor,
        "seq_tracks": Tensor,
        "seq_track_vis_masks": Tensor,
        "seq_track_pos_masks": Tensor,
    }
    """
    if not is_main_process():
        return
    logger.info(cyan(f"=====Step {step} Data Info====="))
    for key, value in batch.items():
        if isinstance(value, list):
            if all(isinstance(v, str) for v in value):
                value = ", ".join(f'"{v}"' for v in value)
            elif all(isinstance(v, Tensor) for v in value):
                value = ", ".join(str(v.tolist()) for v in value)
            else:
                value = ", ".join(str(v) for v in value)
            logger.info(f"{cyan(key)}: {value}")
        elif isinstance(value, Tensor):
            if "depth" in key:
                logger.info(
                    f"{cyan(key)}: {value.shape} range: {value[value != 0].min().item()} - {value[value != 0].max().item()}"
                )
            elif "world_points" in key and "point_masks" in batch:
                value = value[batch["seq_point_masks"]]
                dist = value.norm(dim=-1)
                logger.info(
                    f"{cyan(key)}: {value.shape} dist range: {dist.min().item()} - {dist.max().item()}"
                )
            elif "vis_masks" in key or "pos_masks" in key:
                logger.info(
                    f"{cyan(key)}: {value.shape} True: {value.sum().item()} / {value.numel()}"
                )
            else:
                logger.info(f"{cyan(key)}: {value.shape}")
        else:
            logger.info(f"{cyan(key)}: {value}")
    logger.info(cyan("=========================="))
