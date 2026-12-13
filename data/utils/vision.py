"""Lightweight image, box, and mask helpers."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


BBoxXYXY = tuple[float, float, float, float]


def load_image(source: Path | str | bytes | Image.Image) -> Image.Image:
    """Load one image source as RGB."""

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def normalize_bbox_xyxy(bbox_xyxy: Sequence[float]) -> BBoxXYXY:
    """Validate and normalize one xyxy box."""

    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain exactly 4 values")
    values = tuple(float(value) for value in bbox_xyxy)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("bbox_xyxy values must be finite")
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must satisfy x2 > x1 and y2 > y1")
    return values


def clamp_bbox_xyxy(
    bbox_xyxy: Sequence[float],
    *,
    width: int,
    height: int,
) -> BBoxXYXY:
    """Clamp one xyxy box to image bounds while preserving validity."""

    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    x1, y1, x2, y2 = normalize_bbox_xyxy(bbox_xyxy)
    clamped = (
        min(max(x1, 0.0), float(width - 1)),
        min(max(y1, 0.0), float(height - 1)),
        min(max(x2, 0.0), float(width - 1)),
        min(max(y2, 0.0), float(height - 1)),
    )
    return normalize_bbox_xyxy(clamped)


def mask_bbox_xyxy(mask: np.ndarray) -> BBoxXYXY | None:
    """Return the tight xyxy bounding box around a binary mask."""

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    rows, cols = np.where(mask)
    if rows.size == 0:
        return None
    return (
        float(cols.min()),
        float(rows.min()),
        float(cols.max()),
        float(rows.max()),
    )


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """Return inclusive-edge agnostic IoU for two xyxy boxes."""

    left_box = normalize_bbox_xyxy(left)
    right_box = normalize_bbox_xyxy(right)
    x1 = max(left_box[0], right_box[0])
    y1 = max(left_box[1], right_box[1])
    x2 = min(left_box[2], right_box[2])
    y2 = min(left_box[3], right_box[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = (left_box[2] - left_box[0]) * (left_box[3] - left_box[1])
    right_area = (right_box[2] - right_box[0]) * (right_box[3] - right_box[1])
    union = left_area + right_area - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def mask_to_image(mask: np.ndarray) -> Image.Image:
    """Encode a binary mask as an 8-bit grayscale PIL image."""

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


def overlay_mask(
    image: Image.Image,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> Image.Image:
    """Render a simple segmentation overlay for inspection artifacts."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    base = image.convert("RGB")
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != (base.height, base.width):
        raise ValueError("mask shape must match image height and width")
    overlay = np.asarray(base, dtype=np.float32)
    color_array = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    overlay[mask_array] = (
        overlay[mask_array] * (1.0 - alpha)
        + color_array.reshape(3) * alpha
    )
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
