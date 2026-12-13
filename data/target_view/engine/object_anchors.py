"""Backproject target-view key-object annotations into a frozen dense scene."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np
from PIL import Image

from data.target_view.contracts.evidence import (
    TargetViewCoordinateFrame,
    TargetViewObjectAnchor,
)
from data.target_view.contracts.key_objects import TargetViewKeyObjectSelection
from data.target_view.engine.coordinate_frame import world_to_planner_position
from data.utils.vision import load_image


ImageSource: TypeAlias = Path | str | bytes | Image.Image

OBJECT_MARKER_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 25, 75),
    (0, 130, 200),
    (60, 180, 75),
    (245, 130, 48),
    (145, 30, 180),
    (70, 200, 200),
    (240, 50, 230),
    (180, 150, 0),
)


class ObjectAnchorReconstruction(Protocol):
    """Minimal frozen reconstruction surface required by point anchors."""

    world_points: object
    world_points_conf: object
    transform_info: object


def resolve_target_view_object_anchors(
    *,
    reconstruction: ObjectAnchorReconstruction,
    selection: TargetViewKeyObjectSelection,
    images: Mapping[str, ImageSource],
    view_indices: Mapping[str, int],
    coordinate_frame: TargetViewCoordinateFrame,
    fallback_radius: int,
) -> tuple[TargetViewObjectAnchor, ...]:
    """Resolve all selected points independently against one reconstruction."""

    if type(fallback_radius) is not int or fallback_radius < 0:
        raise ValueError("fallback_radius must be a non-negative integer")
    anchors: list[TargetViewObjectAnchor] = []
    for object_index, key_object in enumerate(selection.objects):
        marker_color = OBJECT_MARKER_PALETTE[object_index % len(OBJECT_MARKER_PALETTE)]
        try:
            image_source = images[key_object.image_id]
            source_view_index = view_indices[key_object.image_id]
            sampled = sample_target_view_object_world_point(
                reconstruction=reconstruction,
                source_view_index=source_view_index,
                normalized_xy=key_object.point_xy,
                image_source=image_source,
                fallback_radius=fallback_radius,
            )
            world_point = sampled.pop("world_point")
            world_confidence = sampled.pop("world_confidence")
            anchors.append(
                TargetViewObjectAnchor(
                    key_object=key_object,
                    status="complete",
                    source_view_index=source_view_index,
                    reconstruction_id=coordinate_frame.reconstruction_id,
                    coordinate_frame_id=coordinate_frame.frame_id,
                    marker_color_rgb=marker_color,
                    world_point=world_point,
                    planner_position=world_to_planner_position(
                        world_point,
                        coordinate_frame,
                    ),
                    world_confidence=world_confidence,
                    projection={
                        "method": "vlm_point_to_vggt_world_point",
                        **sampled,
                    },
                )
            )
        except Exception as error:
            anchors.append(
                TargetViewObjectAnchor(
                    key_object=key_object,
                    status="failed",
                    source_view_index=view_indices.get(
                        key_object.image_id,
                        selection.image_ids.index(key_object.image_id),
                    ),
                    reconstruction_id=coordinate_frame.reconstruction_id,
                    coordinate_frame_id=coordinate_frame.frame_id,
                    marker_color_rgb=marker_color,
                    reason=str(error) or type(error).__name__,
                )
            )
    return tuple(anchors)


def sample_target_view_object_world_point(
    *,
    reconstruction: ObjectAnchorReconstruction,
    source_view_index: int,
    normalized_xy: tuple[int, int],
    image_source: ImageSource,
    fallback_radius: int,
) -> dict[str, object]:
    """Map one normalized source point and sample its nearest valid dense pixel."""

    if type(source_view_index) is not int or source_view_index < 0:
        raise ValueError("source_view_index must be a non-negative integer")
    if type(fallback_radius) is not int or fallback_radius < 0:
        raise ValueError("fallback_radius must be a non-negative integer")
    image = load_image(image_source)
    image_size = image.width, image.height
    original_xy = (
        normalized_xy[0] * max(image_size[0] - 1, 0) / 1000.0,
        normalized_xy[1] * max(image_size[1] - 1, 0) / 1000.0,
    )
    transform_info = _view_transform_info(
        reconstruction.transform_info,
        source_view_index,
    )
    processed_xy = original_to_processed_point(
        original_xy,
        image_size=image_size,
        transform_info=transform_info,
    )
    points = _as_numpy(reconstruction.world_points, dtype=np.float32)
    confidence = _as_numpy(reconstruction.world_points_conf, dtype=np.float32)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points pixel dimensions")
    if source_view_index >= points.shape[0]:
        raise IndexError("source_view_index exceeds reconstruction view count")

    points_map = points[source_view_index]
    confidence_map = confidence[source_view_index]
    height, width = points_map.shape[:2]
    center_x = int(round(processed_xy[0]))
    center_y = int(round(processed_xy[1]))
    candidates: list[tuple[float, float, int, int]] = []
    for y in range(
        max(0, center_y - fallback_radius),
        min(height, center_y + fallback_radius + 1),
    ):
        for x in range(
            max(0, center_x - fallback_radius),
            min(width, center_x + fallback_radius + 1),
        ):
            point = points_map[y, x]
            point_confidence = float(confidence_map[y, x])
            if (
                not np.isfinite(point).all()
                or not np.isfinite(point_confidence)
                or point_confidence <= 1e-5
            ):
                continue
            distance_squared = (x - processed_xy[0]) ** 2 + (y - processed_xy[1]) ** 2
            candidates.append((distance_squared, -point_confidence, x, y))
    if not candidates:
        raise ValueError(
            "no valid reconstruction world point within fallback radius "
            f"{fallback_radius} around normalized point {normalized_xy} in "
            f"source view {source_view_index}"
        )

    _, _, sampled_x, sampled_y = min(candidates)
    return {
        "world_point": _vector_tuple(points_map[sampled_y, sampled_x]),
        "world_confidence": float(confidence_map[sampled_y, sampled_x]),
        "original_image_size": [image_size[0], image_size[1]],
        "original_pixel_xy": [float(original_xy[0]), float(original_xy[1])],
        "processed_pixel_xy": [sampled_x, sampled_y],
        "processed_pixel_xy_unrounded": [
            float(processed_xy[0]),
            float(processed_xy[1]),
        ],
        "sampling_mode": (
            "direct"
            if (sampled_x, sampled_y) == (center_x, center_y)
            else "local_fallback"
        ),
    }


def original_to_processed_point(
    point_xy: tuple[float, float],
    *,
    image_size: tuple[int, int],
    transform_info: Mapping[str, object],
) -> tuple[float, float]:
    """Apply reconstruction resize, crop, pad, and multi-image pad transforms."""

    original_shape = _shape_pair(
        transform_info.get("original_shape"),
        "original_shape",
    )
    if original_shape != image_size:
        raise ValueError(
            "reconstruction original_shape does not match input image size"
        )
    resized_width, resized_height = _shape_pair(
        transform_info.get("preprocessed_shape"),
        "preprocessed_shape",
    )
    original_width, original_height = original_shape
    x = point_xy[0] * resized_width / original_width
    y = point_xy[1] * resized_height / original_height

    crop_box = _optional_box(transform_info.get("crop_box"), "crop_box")
    if crop_box is not None:
        x -= crop_box[0]
        y -= crop_box[1]
    pad_box = _optional_box(transform_info.get("pad_box"), "pad_box")
    if pad_box is not None:
        x += pad_box[0]
        y += pad_box[2]
    multi_padding = _optional_box(
        transform_info.get("multi_image_padding"),
        "multi_image_padding",
    )
    if multi_padding is not None:
        x += multi_padding[0]
        y += multi_padding[2]
    return float(x), float(y)


def _view_transform_info(value: object, view_index: int) -> Mapping[str, object]:
    """Return one validated reconstruction preprocessing record."""

    if not isinstance(value, Sequence):
        raise ValueError("transform_info must be a sequence")
    if view_index >= len(value):
        raise IndexError("source_view_index exceeds transform_info view count")
    item = value[view_index]
    if not isinstance(item, Mapping):
        raise ValueError("transform_info entries must be JSON objects")
    return item


def _shape_pair(value: object, name: str) -> tuple[int, int]:
    """Return one positive integer width-height pair."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise ValueError(f"transform_info.{name} must contain two values")
    if len(value) != 2:
        raise ValueError(f"transform_info.{name} must contain two values")
    width, height = value
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError(f"transform_info.{name} values must be positive integers")
    return width, height


def _optional_box(
    value: object,
    name: str,
) -> tuple[float, float, float, float] | None:
    """Return one optional four-value crop or padding tuple."""

    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise ValueError(f"transform_info.{name} must contain four values")
    if len(value) != 4:
        raise ValueError(f"transform_info.{name} must contain four values")
    values = tuple(float(item) for item in value)
    if not all(np.isfinite(item) for item in values):
        raise ValueError(f"transform_info.{name} values must be finite")
    return values[0], values[1], values[2], values[3]


def _as_numpy(value: object, *, dtype: object) -> np.ndarray:
    """Detach tensor-like reconstruction values as NumPy arrays."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16":
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _vector_tuple(value: object) -> tuple[float, float, float]:
    """Return one finite three-vector tuple."""

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("sampled world point must contain three finite values")
    return float(vector[0]), float(vector[1]), float(vector[2])
