"""Small NumPy utilities for Combine-BEV VGGT outputs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def as_numpy_array(value: object, dtype: object | None = None) -> np.ndarray:
    """Convert tensor/list/array-like values to a NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16":
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def vggt_view_colors(image_tensor: object, view_index: int) -> np.ndarray:
    """Return one VGGT input image as an uint8 RGB array."""

    images = as_numpy_array(image_tensor)
    if images.ndim != 4:
        raise ValueError("image_tensor must have shape [views, channels, height, width]")
    if view_index < 0 or view_index >= images.shape[0]:
        raise IndexError(f"image_tensor view index out of range: {view_index}")

    colors = images[view_index]
    if images.shape[1] == 3:
        colors = np.transpose(colors, (1, 2, 0))
    elif images.shape[-1] != 3:
        raise ValueError("image_tensor must contain RGB channels")

    if np.issubdtype(colors.dtype, np.floating):
        colors = np.clip(colors, 0.0, 1.0) * 255.0
    else:
        colors = np.clip(colors, 0, 255)
    return colors.astype(np.uint8, copy=False)


def background_keep_mask(
    colors: np.ndarray,
    *,
    mask_white_background: bool = True,
    mask_black_background: bool = True,
) -> np.ndarray:
    """Return a foreground-like mask using the migrated black/white background rule."""

    colors = np.asarray(colors, dtype=np.uint8)
    if colors.ndim < 1 or colors.shape[-1] != 3:
        raise ValueError("colors must end with RGB channels")
    keep_mask = np.ones(colors.shape[:-1], dtype=bool)
    if mask_black_background:
        keep_mask &= colors.sum(axis=-1) >= 16
    if mask_white_background:
        keep_mask &= ~((colors > 240).all(axis=-1))
    return keep_mask


def estimate_scene_scale(points: object) -> float:
    """Estimate robust scene scale from finite point-cloud P5-P95 bounds."""

    point_array = as_numpy_array(points, dtype=np.float32)
    if point_array.size == 0:
        return 1.0
    if point_array.size % 3 != 0:
        raise ValueError("scene-scale points must contain xyz coordinates")
    point_array = point_array.reshape(-1, 3)
    finite = point_array[np.isfinite(point_array).all(axis=1)]
    if finite.shape[0] == 0:
        return 1.0
    lower = np.percentile(finite, 5.0, axis=0)
    upper = np.percentile(finite, 95.0, axis=0)
    return max(float(np.linalg.norm(upper - lower)), 1e-6)


def summarize_values(values: Sequence[float] | np.ndarray) -> dict[str, object]:
    """Return finite numeric summaries used by VGGT confidence verifiers."""

    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p97": 0.0,
            "p99": 0.0,
        }
    return {
        "count": int(flat.size),
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "p10": _percentile(flat, 10.0),
        "p25": _percentile(flat, 25.0),
        "p75": _percentile(flat, 75.0),
        "p90": _percentile(flat, 90.0),
        "p95": _percentile(flat, 95.0),
        "p97": _percentile(flat, 97.0),
        "p99": _percentile(flat, 99.0),
    }


def _percentile(values: np.ndarray, percentile: float) -> float:
    """Return one percentile as a plain Python float."""

    value = float(np.percentile(values, percentile))
    if not math.isfinite(value):
        return 0.0
    return value
