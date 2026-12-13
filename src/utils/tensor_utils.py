import torch
from .log_utils import red
from logging import getLogger

logger = getLogger(__name__)


def move_to_device(data: dict, device: torch.device) -> dict:
    """
    Move all tensors in the dictionary to the specified device.

    Args:
        data (dict): Dictionary containing tensors.
        device (torch.device): The device to move the tensors to.

    Returns:
        dict: Dictionary with tensors moved to the specified device.
    """
    if data is None:
        return None
    elif not isinstance(data, dict):
        raise TypeError("Input data must be a dictionary.")
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items()
    }


def check_and_fix_inf_nan(loss_tensor, loss_name, hard_max=100.0, fill_value=0.0):
    """
    Checks if 'loss_tensor' contains inf or nan. If it does, replace those
    values with zero and print the name of the loss tensor.

    Args:
        loss_tensor (torch.Tensor): The loss tensor to check.
        loss_name (str): Name of the loss (for diagnostic prints).

    Returns:
        torch.Tensor: The checked and fixed loss tensor, with inf/nan replaced by 0.
    """

    if torch.isnan(loss_tensor).any() or torch.isinf(loss_tensor).any():
        if torch.all(torch.isnan(loss_tensor)) or torch.all(torch.isinf(loss_tensor)):
            logger.warning(red(f"{loss_name} is all inf or nan. Setting to 0."))
            loss_tensor = torch.fill(loss_tensor, fill_value)
        else:
            logger.warning(
                red(f"{loss_name} has inf or nan. Setting those values to 0.")
            )
            loss_tensor = torch.where(
                torch.isnan(loss_tensor) | torch.isinf(loss_tensor),
                torch.tensor(fill_value, device=loss_tensor.device),
                loss_tensor,
            )

    loss_tensor = torch.clamp(loss_tensor, min=-hard_max, max=hard_max)

    return loss_tensor
