import torch.nn.functional as F
import numpy as np
import torch
import PIL
import random
from typing import List
from PIL import Image


def resize_image(image_tensor, pixel=512):
    # Ensure the input tensor is in the correct shape [C, H, W]
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
    
    # Resize the image using torch.nn.functional.interpolate
    resized_image_tensor = F.interpolate(image_tensor, size=(pixel, pixel), mode='bilinear', align_corners=False)
    
    # Remove the batch dimension if it was added
    if resized_image_tensor.size(0) == 1:
        resized_image_tensor = resized_image_tensor.squeeze(0)
    
    return resized_image_tensor

def pt_to_numpy(images: torch.Tensor) -> np.ndarray:
    """
    Convert a PyTorch tensor to a NumPy image.
    """
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    return images

def numpy_to_pil(images: np.ndarray) -> List[PIL.Image.Image]:
    """
    Convert a numpy image or a batch of images to a PIL image.
    """
    if images.ndim == 3:
        images = images[None, ...]
    images = (images * 255).round().astype("uint8")
    if images.shape[-1] == 1:
        # special case for grayscale (single channel) images
        pil_images = [Image.fromarray(image.squeeze(), mode="L") for image in images]
    else:
        pil_images = [Image.fromarray(image) for image in images]

    return pil_images

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calculate_model_params(model):
    sum = 0
    for p in model.parameters():
        sum += p.numel()
    return sum