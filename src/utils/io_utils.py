import numpy as np
from PIL import Image
from pathlib import Path
from torch import Tensor


def save_numpy_array_as_image(array: np.ndarray, output_path: str | Path) -> None:
    """Save a NumPy array as an image file.
    Args:
        array (np.ndarray): Input array of shape (H, W) or (H, W, C) or (C, H, W). note C is 3.
        output_path (str): Path to save the image file.
    """
    if array.ndim == 2:
        # Grayscale image
        image = Image.fromarray(array.astype(np.uint8), mode="L")
    elif array.ndim == 3 and array.shape[-1] in [3, 4]:
        # RGB or RGBA image
        image = Image.fromarray(array.astype(np.uint8))
    elif array.ndim == 3 and array.shape[0] in [3, 4]:
        # C, H, W format
        image = Image.fromarray(array.transpose(1, 2, 0).astype(np.uint8))
    else:
        raise ValueError(f"Unsupported array shape: {array.shape}")

    image.save(output_path)


def images_to_numpys(images: Tensor, concat="width"):
    """
    Convert a batch of images to NumPy arrays.
    images: Tensor of shape (N, C, H, W) in [0, 1]
    output: NumPy array of shape (H, N*W, C) or (N*H, W, C) in [0, 255]
    """
    images = (images.detach().cpu().numpy() * 255).astype(np.uint8)
    images = images.transpose(0, 2, 3, 1)  # (N, H, W, C)
    images = [images[i] for i in range(images.shape[0])]
    if concat == "width":
        return np.concatenate(images, axis=1)
    else:
        return np.concatenate(images, axis=0)


def h_cat(images: list[np.ndarray]):
    return np.concatenate(images, axis=1)


def v_cat(images: list[np.ndarray]):
    return np.concatenate(images, axis=0)
