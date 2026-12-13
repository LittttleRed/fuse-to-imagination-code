"""Shared image loading and preprocessing for dense reconstruction providers."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms as TF


def load_reconstruction_image(
    source: Path | str | bytes | Image.Image,
) -> Image.Image:
    """Load one dense-reconstruction source image as RGB."""

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def detach_reconstruction_output(value: object) -> object:
    """Detach tensor-like model output to CPU while preserving non-tensors."""

    if torch.is_tensor(value):
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.cpu().detach()
    return value


def load_and_preprocess_reconstruction_images(
    images: Sequence[Image.Image],
    *,
    mode: str = "pad",
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    """Resize images to patch-aligned tensors and retain inverse point mappings."""

    if not images:
        raise ValueError("At least 1 image is required")
    if mode not in {"crop", "pad"}:
        raise ValueError('mode must be "crop" or "pad"')

    to_tensor = TF.ToTensor()
    target_size = 518
    image_tensors: list[torch.Tensor] = []
    shapes: set[tuple[int, int]] = set()
    transform_info_list: list[dict[str, object]] = []

    for image in images:
        if image.mode == "RGBA":
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image)
        image = image.convert("RGB")

        width, height = image.size
        transform_info: dict[str, object] = {
            "original_shape": (width, height),
            "preprocessed_shape": None,
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        }

        if mode == "crop":
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14
        elif width >= height:
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14
        else:
            new_height = target_size
            new_width = round(width * (new_height / height) / 14) * 14

        resized = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
        transform_info["preprocessed_shape"] = (new_width, new_height)
        image_tensor = to_tensor(resized)

        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            image_tensor = image_tensor[:, start_y : start_y + target_size, :]
            transform_info["crop_box"] = (
                0,
                start_y,
                new_width,
                start_y + target_size,
            )

        if mode == "pad":
            h_padding = target_size - image_tensor.shape[1]
            w_padding = target_size - image_tensor.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                pad_box = (pad_left, pad_right, pad_top, pad_bottom)
                image_tensor = torch.nn.functional.pad(
                    image_tensor,
                    pad_box,
                    mode="constant",
                    value=1.0,
                )
                transform_info["pad_box"] = pad_box

        shapes.add((image_tensor.shape[1], image_tensor.shape[2]))
        image_tensors.append(image_tensor)
        transform_info_list.append(transform_info)

    if len(shapes) > 1:
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)
        padded_images: list[torch.Tensor] = []
        for index, image_tensor in enumerate(image_tensors):
            h_padding = max_height - image_tensor.shape[1]
            w_padding = max_width - image_tensor.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                pad_info = (pad_left, pad_right, pad_top, pad_bottom)
                transform_info_list[index]["multi_image_padding"] = pad_info
                image_tensor = torch.nn.functional.pad(
                    image_tensor,
                    pad_info,
                    mode="constant",
                    value=1.0,
                )
            padded_images.append(image_tensor)
        image_tensors = padded_images

    return torch.stack(image_tensors), transform_info_list
