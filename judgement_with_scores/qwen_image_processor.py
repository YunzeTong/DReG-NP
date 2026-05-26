import math
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.image_utils import (
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
)


def smart_resize_torch(height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280):
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    elif max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class Qwen2VLImageProcessorTorch(BaseImageProcessor):
    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        do_resize: bool = True,
        min_pixels: int = 56 * 56,
        max_pixels: int = 28 * 28 * 1280,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        do_normalize: bool = True,
        image_mean: Optional[Union[float, List[float]]] = None,
        image_std: Optional[Union[float, List[float]]] = None,
        do_rescale: bool = True,
        rescale_factor: float = 1/255,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.do_resize = do_resize
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.do_normalize = do_normalize
        self.image_mean = image_mean if image_mean is not None else OPENAI_CLIP_MEAN
        self.image_std = image_std if image_std is not None else OPENAI_CLIP_STD
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor

    def preprocess_image(self, image: torch.Tensor):
        if image.max() > 1:
            image = image / 255.0

        height, width = image.shape[-2:]
        resized_height, resized_width = smart_resize_torch(
            height, width,
            factor=self.patch_size * self.merge_size,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels
        )
        # print(image.dtype)
        image = F.interpolate(image.unsqueeze(0), size=(resized_height, resized_width), mode='bilinear', align_corners=False) #.squeeze(0)

        if self.do_rescale:
            image = image * self.rescale_factor

        if self.do_normalize:
            mean = torch.tensor(self.image_mean, device=image.device).view(image.shape[0], -1, 1, 1)
            std = torch.tensor(self.image_std, device=image.device).view(image.shape[0], -1, 1, 1)
            image = (image - mean) / std
        # print(image.shape)
        if image.shape[0] % self.temporal_patch_size != 0:
            num_to_pad = self.temporal_patch_size - (image.shape[0] % self.temporal_patch_size)
            padding = image[-1:].repeat(num_to_pad, 1, 1, 1)
            patches = torch.cat([image, padding], dim=0)

        T, C, H, W = patches.shape
        # print(C, H, W, self.patch_size, self.merge_size, self.temporal_patch_size)
        Gh = H // self.patch_size
        Gw = W // self.patch_size
        Gt = T // self.temporal_patch_size
        # print("Gh, Gw, Gt", Gh, Gw, Gt)

        if Gh <= 0 or Gw <= 0:
            raise ValueError(f"Image too small for patch size. Got H={H}, W={W}, Gh={Gh}, Gw={Gw}.")

        patches = patches.view(
            Gt,
            self.temporal_patch_size,
            C,
            Gh // self.merge_size,
            self.merge_size,
            self.patch_size,
            Gw // self.merge_size,
            self.merge_size,
            self.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        patches = patches.view(Gt * Gh * Gw, C * self.temporal_patch_size * self.patch_size * self.patch_size)
        grid_thw = torch.tensor([Gt, Gh, Gw], dtype=torch.long, device=image.device)
        return patches, grid_thw


    def __call__(self, image: torch.Tensor, return_tensors: Optional[str] = "pt") -> BatchFeature:
        patches, grid_thw = self.preprocess_image(image)
        data = {
            "pixel_values": patches,
            "grid_thw": grid_thw.reshape(1, 3)
        }
        return BatchFeature(data=data, tensor_type=return_tensors)