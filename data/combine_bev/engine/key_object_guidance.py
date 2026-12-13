"""Stage6-style key-object projection and 2D annotation for geometry guides."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data.combine_bev.engine.guide import (
    AnnotatedSelectedImageResult,
    GeometryGuideRequest,
    ImageSource,
)
from data.combine_bev.engine.vggt_utils import as_numpy_array


_KEY_OBJECT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 25, 75),
    (0, 130, 200),
    (60, 180, 75),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 180, 0),
    (0, 128, 128),
    (170, 110, 40),
)


class KeyObjectReconstructionLike(Protocol):
    """VGGT fields needed for key-object point back-projection."""

    world_points: object
    world_points_conf: object
    transform_info: object


def resolve_key_object_markers(
    *,
    reconstruction: KeyObjectReconstructionLike,
    request: GeometryGuideRequest,
    fallback_radius: int,
) -> tuple[list[dict[str, object]], dict[str, tuple[int, int, int]]]:
    """Back-project planner annotations into the active-pool VGGT world frame."""

    ordered_index_by_id = {
        image_id: index
        for index, image_id in enumerate(
            request.reconstruction_plan.ordered_pool_image_ids
        )
    }
    color_by_name: dict[str, tuple[int, int, int]] = {}
    markers: list[dict[str, object]] = []
    for annotation_index, key_object in enumerate(request.key_objects, start=1):
        if key_object.object_name not in color_by_name:
            color_by_name[key_object.object_name] = _KEY_OBJECT_PALETTE[
                len(color_by_name) % len(_KEY_OBJECT_PALETTE)
            ]
        color = color_by_name[key_object.object_name]
        view_index = ordered_index_by_id[key_object.image_id]
        sampled = _sample_world_point(
            reconstruction=reconstruction,
            view_index=view_index,
            image_source=request.image_sources[view_index],
            point_xy=key_object.point_xy,
            fallback_radius=fallback_radius,
        )
        markers.append(
            {
                "annotation_index": annotation_index,
                "image_id": key_object.image_id,
                "view_index": view_index,
                "object_name": key_object.object_name,
                "color_rgb": list(color),
                **sampled,
            }
        )
    return markers, color_by_name


def render_annotated_selected_images(
    *,
    request: GeometryGuideRequest,
    markers: Sequence[Mapping[str, object]],
) -> tuple[AnnotatedSelectedImageResult, ...]:
    """Render colored point and label overlays on selected images."""

    markers_by_image_id: dict[str, list[Mapping[str, object]]] = {}
    for marker in markers:
        markers_by_image_id.setdefault(str(marker["image_id"]), []).append(marker)

    results: list[AnnotatedSelectedImageResult] = []
    for selected_index, image_id in enumerate(
        request.reconstruction_plan.selected_image_ids
    ):
        with _load_rgb_image(request.image_sources[selected_index]) as image:
            draw = ImageDraw.Draw(image)
            font = _load_annotation_font(image.size)
            image_markers = markers_by_image_id.get(image_id, [])
            occupied_text_boxes: list[tuple[int, int, int, int]] = []
            for marker in image_markers:
                _draw_key_object_annotation(
                    draw=draw,
                    image_size=image.size,
                    point_xy=tuple(
                        float(value) for value in marker["original_pixel_xy"]
                    ),
                    label=str(marker["object_name"]),
                    color=tuple(int(value) for value in marker["color_rgb"]),
                    font=font,
                    occupied_text_boxes=occupied_text_boxes,
                )
            output = BytesIO()
            image.save(output, format="PNG")
        results.append(
            AnnotatedSelectedImageResult(
                image_id=image_id,
                payload=output.getvalue(),
                metadata={
                    "selected_index": selected_index + 1,
                    "key_object_marker_count": len(image_markers),
                },
            )
        )
    return tuple(results)


def annotate_projected_geometry_guide(
    image: Image.Image,
    *,
    camera_to_world: np.ndarray,
    horizontal_fov_degrees: float,
    markers: Sequence[Mapping[str, object]],
) -> tuple[Image.Image, dict[str, object]]:
    """Project existing key-object markers onto a custom perspective guide."""

    result = image.convert("RGB").copy()
    camera = np.asarray(camera_to_world, dtype=np.float64)
    if camera.shape != (4, 4) or not np.isfinite(camera).all():
        raise ValueError("camera_to_world must be one finite 4x4 matrix")
    if not math.isfinite(horizontal_fov_degrees) or not (
        0.0 < horizontal_fov_degrees < 180.0
    ):
        raise ValueError("horizontal_fov_degrees must be in (0, 180)")
    width, height = result.size
    focal = width / (2.0 * math.tan(math.radians(horizontal_fov_degrees) / 2.0))
    rotation = camera[:3, :3]
    position = camera[:3, 3]
    projected: list[dict[str, object]] = []
    for marker in markers:
        world_point = np.asarray(marker.get("world_point"), dtype=np.float64).reshape(3)
        camera_point = (world_point - position) @ rotation
        if not np.isfinite(camera_point).all() or camera_point[2] <= 1e-6:
            projected.append({**dict(marker), "projection_status": "behind_camera"})
            continue
        x = focal * camera_point[0] / camera_point[2] + (width - 1.0) / 2.0
        y = focal * camera_point[1] / camera_point[2] + (height - 1.0) / 2.0
        if not 0.0 <= x < width or not 0.0 <= y < height:
            projected.append(
                {
                    **dict(marker),
                    "projection_status": "outside_image",
                    "guide_pixel_xy": [float(x), float(y)],
                }
            )
            continue
        projected.append(
            {
                **dict(marker),
                "projection_status": "visible",
                "guide_pixel_xy": [float(x), float(y)],
                "camera_depth": float(camera_point[2]),
            }
        )

    visible = [item for item in projected if item["projection_status"] == "visible"]
    selected_labels: dict[str, Mapping[str, object]] = {}
    for marker in visible:
        object_name = str(marker["object_name"])
        current = selected_labels.get(object_name)
        if current is None or float(marker["world_confidence"]) > float(
            current["world_confidence"]
        ):
            selected_labels[object_name] = marker

    draw = ImageDraw.Draw(result)
    marker_radius = _annotation_marker_radius(result.size)
    for marker in visible:
        if selected_labels[str(marker["object_name"])] is marker:
            continue
        x, y = (float(value) for value in marker["guide_pixel_xy"])
        _draw_marker_dot(
            draw,
            point_xy=(x, y),
            radius=marker_radius,
            color=tuple(int(value) for value in marker["color_rgb"]),
        )
    font = _load_annotation_font(result.size)
    occupied_text_boxes: list[tuple[int, int, int, int]] = []
    for object_name, marker in selected_labels.items():
        _draw_key_object_annotation(
            draw=draw,
            image_size=result.size,
            point_xy=tuple(float(value) for value in marker["guide_pixel_xy"]),
            label=object_name,
            color=tuple(int(value) for value in marker["color_rgb"]),
            font=font,
            occupied_text_boxes=occupied_text_boxes,
        )
    status_counts: dict[str, int] = {}
    for marker in projected:
        status = str(marker["projection_status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    return result, {
        "projection_model": "custom_geometry_guide_opencv_perspective",
        "horizontal_fov_degrees": horizontal_fov_degrees,
        "image_size": [width, height],
        "focal_pixels": focal,
        "status_counts": status_counts,
        "label_count": len(selected_labels),
        "markers": projected,
    }


def _sample_world_point(
    *,
    reconstruction: KeyObjectReconstructionLike,
    view_index: int,
    image_source: ImageSource,
    point_xy: tuple[int, int],
    fallback_radius: int,
) -> dict[str, object]:
    """Sample the nearest valid VGGT point around one normalized image point."""

    with _load_rgb_image(image_source) as image:
        image_size = (int(image.width), int(image.height))
    original_xy = _normalized_point_to_pixel(point_xy, image_size=image_size)
    transform_info = _view_transform_info(reconstruction.transform_info, view_index)
    processed_xy = _original_to_processed_point(
        original_xy,
        transform_info=transform_info,
    )

    points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points spatial shape")
    points_map = points[view_index]
    confidence_map = confidence[view_index]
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
            world_point = points_map[y, x]
            world_confidence = float(confidence_map[y, x])
            if (
                not np.isfinite(world_point).all()
                or not math.isfinite(world_confidence)
                or world_confidence <= 1e-5
            ):
                continue
            distance_sq = (float(x) - processed_xy[0]) ** 2 + (
                float(y) - processed_xy[1]
            ) ** 2
            candidates.append((distance_sq, -world_confidence, x, y))
    if not candidates:
        raise RuntimeError(
            "no valid VGGT world point near normalized key-object point "
            f"{list(point_xy)} for image view {view_index}"
        )

    _, _, sampled_x, sampled_y = min(candidates)
    return {
        "normalized_point_xy_1000": list(point_xy),
        "original_image_size": list(image_size),
        "original_pixel_xy": [original_xy[0], original_xy[1]],
        "processed_pixel_xy": [sampled_x, sampled_y],
        "processed_pixel_xy_unrounded": [processed_xy[0], processed_xy[1]],
        "sampling_mode": (
            "direct"
            if (sampled_x, sampled_y) == (center_x, center_y)
            else "local_fallback"
        ),
        "world_point": [float(value) for value in points_map[sampled_y, sampled_x]],
        "world_confidence": float(confidence_map[sampled_y, sampled_x]),
    }


def _normalized_point_to_pixel(
    point_xy: tuple[int, int],
    *,
    image_size: tuple[int, int],
) -> tuple[float, float]:
    """Map one discrete normalized point to original-image pixel coordinates."""

    width, height = image_size
    return (
        float(point_xy[0]) * float(max(width - 1, 0)) / 1000.0,
        float(point_xy[1]) * float(max(height - 1, 0)) / 1000.0,
    )


def _original_to_processed_point(
    point_xy: tuple[float, float],
    *,
    transform_info: Mapping[str, object],
) -> tuple[float, float]:
    """Apply VGGT resize, crop, and padding metadata to one image point."""

    original_width, original_height = _shape_pair(
        transform_info.get("original_shape"),
        "original_shape",
    )
    resized_width, resized_height = _shape_pair(
        transform_info.get("preprocessed_shape"),
        "preprocessed_shape",
    )
    x = point_xy[0] * resized_width / original_width
    y = point_xy[1] * resized_height / original_height

    crop_box = transform_info.get("crop_box")
    if crop_box:
        crop = _box_values(crop_box, "crop_box")
        x -= crop[0]
        y -= crop[1]
    pad_box = transform_info.get("pad_box")
    if pad_box:
        padding = _box_values(pad_box, "pad_box")
        x += padding[0]
        y += padding[2]
    multi_image_padding = transform_info.get("multi_image_padding")
    if multi_image_padding:
        padding = _box_values(multi_image_padding, "multi_image_padding")
        x += padding[0]
        y += padding[2]
    return float(x), float(y)


def _view_transform_info(
    transform_info: object,
    view_index: int,
) -> Mapping[str, object]:
    """Return one validated VGGT preprocessing record."""

    if not isinstance(transform_info, Sequence):
        raise ValueError("transform_info must be a sequence")
    if view_index < 0 or view_index >= len(transform_info):
        raise IndexError(f"transform_info view index out of range: {view_index}")
    item = transform_info[view_index]
    if not isinstance(item, Mapping):
        raise ValueError("transform_info entries must be JSON objects")
    return item


def _shape_pair(value: object, field_name: str) -> tuple[float, float]:
    """Return one positive width-height pair from transform metadata."""

    if not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"transform_info.{field_name} must contain two values")
    width, height = float(value[0]), float(value[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"transform_info.{field_name} values must be positive")
    return width, height


def _box_values(value: object, field_name: str) -> tuple[float, float, float, float]:
    """Return one four-value crop or padding tuple."""

    if not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError(f"transform_info.{field_name} must contain four values")
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def _load_rgb_image(image_source: ImageSource) -> Image.Image:
    """Load one path or byte payload as a detached RGB PIL image."""

    if isinstance(image_source, bytes):
        with Image.open(BytesIO(image_source)) as image:
            return image.convert("RGB")
    with Image.open(image_source) as image:
        return image.convert("RGB")


def _load_annotation_font(image_size: tuple[int, int]) -> ImageFont.ImageFont:
    """Load the Stage6 annotation font with a portable fallback."""

    font_size = max(14, min(image_size) // 45)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        return ImageFont.load_default()


def _annotation_marker_radius(image_size: tuple[int, int]) -> int:
    """Keep object markers visible without covering nearby geometry."""

    return max(5, int(round(min(image_size) * 0.008)))


def _draw_key_object_annotation(
    *,
    draw: ImageDraw.ImageDraw,
    image_size: tuple[int, int],
    point_xy: tuple[float, float],
    label: str,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
    occupied_text_boxes: list[tuple[int, int, int, int]] | None = None,
) -> None:
    """Draw one compact point and place its label away from earlier labels."""

    width, height = image_size
    x, y = point_xy
    radius = _annotation_marker_radius(image_size)
    _draw_marker_dot(
        draw,
        point_xy=point_xy,
        radius=radius,
        color=color,
    )

    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    gap = max(2, radius // 2)
    visual_left, visual_top = _non_overlapping_text_position(
        image_size=image_size,
        point_xy=point_xy,
        text_size=(text_width, text_height),
        marker_radius=radius,
        gap=gap,
        occupied_text_boxes=occupied_text_boxes or [],
    )
    if occupied_text_boxes is not None:
        occupied_text_boxes.append(
            (
                visual_left,
                visual_top,
                visual_left + text_width,
                visual_top + text_height,
            )
        )
    draw.text(
        (visual_left - text_bbox[0], visual_top - text_bbox[1]),
        label,
        fill=color,
        font=font,
    )


def _non_overlapping_text_position(
    *,
    image_size: tuple[int, int],
    point_xy: tuple[float, float],
    text_size: tuple[int, int],
    marker_radius: int,
    gap: int,
    occupied_text_boxes: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Choose a nearby in-frame label position with deterministic collision avoidance."""

    width, height = image_size
    text_width, text_height = text_size
    x, y = point_xy
    right = int(round(x + marker_radius + gap))
    left = int(round(x - marker_radius - gap - text_width))
    centered_x = int(round(x - text_width / 2))
    centered_y = int(round(y - text_height / 2))
    above = int(round(y - marker_radius - gap - text_height))
    below = int(round(y + marker_radius + gap))
    raw_candidates = [
        (right, centered_y),
        (left, centered_y),
        (centered_x, above),
        (centered_x, below),
        (right, above),
        (right, below),
        (left, above),
        (left, below),
    ]
    max_left = max(width - text_width, 0)
    max_top = max(height - text_height, 0)
    vertical_step = max(text_height + gap, 1)
    scan_tops = list(range(0, max_top + 1, vertical_step))
    if not scan_tops or scan_tops[-1] != max_top:
        scan_tops.append(max_top)
    scan_tops.sort(key=lambda top: (abs(top - centered_y), top))
    for top in scan_tops:
        raw_candidates.extend(((right, top), (left, top), (centered_x, top)))

    candidates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for candidate_left, candidate_top in raw_candidates:
        candidate = (
            max(0, min(max_left, candidate_left)),
            max(0, min(max_top, candidate_top)),
        )
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)

    padding = max(1, gap)
    for candidate_left, candidate_top in candidates:
        candidate_box = (
            candidate_left,
            candidate_top,
            candidate_left + text_width,
            candidate_top + text_height,
        )
        if all(
            not _text_boxes_overlap(candidate_box, occupied, padding=padding)
            for occupied in occupied_text_boxes
        ):
            return candidate_left, candidate_top

    def overlap_score(candidate: tuple[int, int]) -> tuple[int, float, int, int]:
        """Rank unavoidable collisions by overlap area and displacement."""

        candidate_left, candidate_top = candidate
        candidate_box = (
            candidate_left,
            candidate_top,
            candidate_left + text_width,
            candidate_top + text_height,
        )
        overlap_area = sum(
            _text_box_overlap_area(candidate_box, occupied)
            for occupied in occupied_text_boxes
        )
        displacement = math.hypot(candidate_left - right, candidate_top - centered_y)
        return overlap_area, displacement, candidate_top, candidate_left

    return min(candidates, key=overlap_score)


def _text_boxes_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    *,
    padding: int,
) -> bool:
    """Return whether two text boxes overlap after reserving visible spacing."""

    return not (
        first[2] + padding <= second[0]
        or second[2] + padding <= first[0]
        or first[3] + padding <= second[1]
        or second[3] + padding <= first[1]
    )


def _text_box_overlap_area(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> int:
    """Return the pixel area shared by two axis-aligned text boxes."""

    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _draw_marker_dot(
    draw: ImageDraw.ImageDraw,
    *,
    point_xy: tuple[float, float],
    radius: int,
    color: tuple[int, int, int],
) -> None:
    """Draw one compact solid-color marker without an occluding border."""

    x, y = point_xy
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=color,
    )
