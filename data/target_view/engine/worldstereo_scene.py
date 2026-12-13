"""Convert a persisted VGGT reconstruction into WorldStereo panorama inputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from data.target_view.contracts.config import WORLDSTEREO_IMAGE_SIZE


START_COVERAGE_WEIGHT = 0.60
START_ANGLE_WEIGHT = 0.25
START_TRANSLATION_WEIGHT = 0.15
START_COVERAGE_GRID_SIZE = (32, 24)
START_COVERAGE_MAX_POINTS = 50_000
START_VISIBILITY_DEPTH_TOLERANCE_SCENE_RATIO = 0.005
MAX_WORLDSTEREO_REFERENCES = 8
MINIMUM_POINT_CONFIDENCE = 1e-6


def prepare_vggt_scene(
    *,
    reconstruction_dir: Path,
    resolved_camera_path: Path,
    output_scene: Path,
    prompt: str,
    reference_indices: Sequence[int] | None = None,
    include_bev_helpers: bool = False,
    confidence_percentile: float = 5.0,
    max_points: int = 1_200_000,
    trajectory_frames: int = 21,
    render_size: tuple[int, int] = WORLDSTEREO_IMAGE_SIZE,
    point_radius: int = 1,
    near_cone_half_angle_degrees: float = 65.0,
    near_cone_scene_scale_ratio: float = 0.2,
    pointcloud_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Materialize one official WorldStereo multi-view scene from VGGT outputs.

    ``pointcloud_override`` replaces only the rendered geometric condition. RGB
    references, source cameras, and start-view selection still come from the
    persisted VGGT reconstruction.
    """

    if not 0.0 <= confidence_percentile <= 100.0:
        raise ValueError("confidence_percentile must be in [0, 100]")
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    if trajectory_frames != 21:
        raise ValueError("WorldStereo 2.0 requires exactly 21 trajectory keyframes")
    if point_radius < 0 or point_radius > 4:
        raise ValueError("point_radius must be in [0, 4]")
    render_width, render_height = render_size
    if render_width <= 0 or render_height <= 0:
        raise ValueError("render_size dimensions must be positive")
    if render_size != WORLDSTEREO_IMAGE_SIZE:
        raise ValueError(
            "WorldStereo scene render_size must remain fixed at "
            f"{WORLDSTEREO_IMAGE_SIZE[0]}x{WORLDSTEREO_IMAGE_SIZE[1]}"
        )

    manifest = _load_json(reconstruction_dir / "manifest.json")
    arrays = _load_reconstruction_arrays(reconstruction_dir, manifest)
    images = _image_tensor_to_uint8(arrays["image_tensor"])
    view_count, source_height, source_width = images.shape[:3]
    _validate_reconstruction_shapes(arrays, view_count, source_height, source_width)
    transform_info = _load_transform_info(
        reconstruction_dir,
        manifest,
        expected_views=view_count,
    )
    source_w2cs = np.asarray(arrays["extrinsic"], dtype=np.float64)
    reference_images, reference_intrinsics, reference_content_boxes = (
        _prepare_reference_views(
            images,
            np.asarray(arrays["intrinsic"], dtype=np.float64),
            transform_info,
            output_size=render_size,
        )
    )

    candidate_reference_indices = _resolve_reference_indices(
        manifest,
        view_count=view_count,
        explicit_indices=reference_indices,
        include_bev_helpers=include_bev_helpers,
    )
    resolved_camera = _load_json(resolved_camera_path)
    target_w2c, target_intrinsic = _resolved_target_camera(
        resolved_camera,
        output_size=render_size,
    )

    pointcloud_view_indices = _resolve_pointcloud_view_indices(
        manifest,
        view_count=view_count,
    )

    if pointcloud_override is None:
        all_view_points, _, _, _ = _filter_points(
            arrays["world_points"],
            arrays["world_points_conf"],
            images,
            confidence_percentile=confidence_percentile,
        )
        points, colors, confidence, confidence_threshold = _filter_points(
            arrays["world_points"],
            arrays["world_points_conf"],
            images,
            confidence_percentile=confidence_percentile,
            view_indices=pointcloud_view_indices,
        )
        pointcloud_source_policy = manifest.get("pointcloud_source_policy")
    else:
        points, colors = _validated_pointcloud_override(pointcloud_override)
        all_view_points = points
        confidence = np.ones(points.shape[0], dtype=np.float32)
        confidence_threshold = None
        pointcloud_source_policy = "explicit_final_geometry_guide_override"
    reference_scene_scale = _robust_scene_scale(all_view_points)
    scene_scale = _robust_scene_scale(points)
    points, colors, confidence, near_cone_removed = _remove_near_target_cone(
        points,
        colors,
        confidence,
        target_w2c=target_w2c,
        half_angle_degrees=near_cone_half_angle_degrees,
        max_distance=scene_scale * near_cone_scene_scale_ratio,
    )
    points_before_subsample = int(points.shape[0])
    points, colors = _deterministic_subsample(
        points,
        colors,
        max_points=max_points,
    )

    helper_reference_indices = _reference_indices_for_kind(
        manifest,
        candidate_reference_indices,
        kind="accepted_bev_helper",
    )
    source_reference_indices = _reference_indices_for_kind(
        manifest,
        candidate_reference_indices,
        kind="source",
    )
    if len(source_reference_indices) > MAX_WORLDSTEREO_REFERENCES:
        raise ValueError(
            "WorldStereo cannot preserve more than "
            f"{MAX_WORLDSTEREO_REFERENCES} source views"
        )
    start_index, source_scores = _select_start_reference(
        source_w2cs,
        target_w2c,
        candidate_reference_indices,
        points=all_view_points,
        source_intrinsics=reference_intrinsics,
        target_intrinsic=target_intrinsic,
        image_size=render_size,
        scene_scale=reference_scene_scale,
        preferred_indices=helper_reference_indices or None,
    )
    selected_reference_indices = _limit_reference_indices(
        candidate_reference_indices,
        source_scores,
        max_references=MAX_WORLDSTEREO_REFERENCES,
        required_indices=source_reference_indices,
    )
    trajectory_w2cs, trajectory_intrinsics = _interpolate_camera_trajectory(
        source_w2cs[start_index],
        target_w2c,
        reference_intrinsics[start_index],
        target_intrinsic,
        frame_count=trajectory_frames,
    )

    render_frames, mask_frames = _render_point_cloud_trajectory(
        points,
        colors,
        trajectory_w2cs,
        trajectory_intrinsics,
        render_size=render_size,
        point_radius=point_radius,
    )
    render_frames[0] = reference_images[start_index].copy()
    mask_frames[0].fill(0)

    _write_worldstereo_scene(
        output_scene=output_scene,
        images=reference_images,
        source_w2cs=source_w2cs,
        source_intrinsics=reference_intrinsics,
        reference_indices=selected_reference_indices,
        start_index=start_index,
        trajectory_w2cs=trajectory_w2cs,
        trajectory_intrinsics=trajectory_intrinsics,
        render_frames=render_frames,
        mask_frames=mask_frames,
        prompt=prompt,
        source_size=render_size,
        render_size=render_size,
    )

    result: dict[str, Any] = {
        "schema_version": "target_view/worldstereo_scene_adapter/v3",
        "reconstruction_manifest": "target-scene-reconstruction/manifest.json",
        "resolved_camera_file": resolved_camera_path.name,
        "reference_candidate_indices": candidate_reference_indices,
        "reference_indices": selected_reference_indices,
        "required_source_reference_indices": source_reference_indices,
        "reference_limit": MAX_WORLDSTEREO_REFERENCES,
        "start_reference_index": start_index,
        "start_reference_scores": {
            str(index): metrics["score"] for index, metrics in source_scores.items()
        },
        "start_reference_selection": {
            "method": "target_visible_grid_coverage_with_pose_tiebreak",
            "policy": "bev_helper_with_source_fallback",
            "preferred_kind": "accepted_bev_helper",
            "preferred_view_indices": helper_reference_indices,
            "used_source_fallback": not helper_reference_indices,
            "target_coverage_grid_size": list(START_COVERAGE_GRID_SIZE),
            "target_coverage_max_points": START_COVERAGE_MAX_POINTS,
            "coverage_weight": START_COVERAGE_WEIGHT,
            "angle_weight": START_ANGLE_WEIGHT,
            "angular_normalization_degrees": 180.0,
            "translation_normalization_scene_scale": reference_scene_scale,
            "translation_weight": START_TRANSLATION_WEIGHT,
            "selected_view_index": start_index,
            "candidates": [
                {
                    "view_index": index,
                    **_manifest_input_identity(manifest, index),
                    **metrics,
                    "start_eligible": (
                        index in helper_reference_indices
                        if helper_reference_indices
                        else True
                    ),
                    "included_in_reference_bank": (index in selected_reference_indices),
                    "selected": index == start_index,
                }
                for index, metrics in source_scores.items()
            ],
        },
        "trajectory_frames": trajectory_frames,
        "source_image_size": [source_width, source_height],
        "reference_image_size": [render_width, render_height],
        "reference_content_boxes": [list(box) for box in reference_content_boxes],
        "render_size": [render_width, render_height],
        "point_filter": {
            "source_policy": pointcloud_source_policy,
            "explicit_override": pointcloud_override is not None,
            "view_indices": pointcloud_view_indices,
            "image_order": [
                _manifest_input_identity(manifest, index).get("image_id")
                for index in pointcloud_view_indices
            ],
            "confidence_percentile": confidence_percentile,
            "confidence_validity_threshold": MINIMUM_POINT_CONFIDENCE,
            "confidence_threshold": confidence_threshold,
            "near_cone_half_angle_degrees": near_cone_half_angle_degrees,
            "near_cone_scene_scale_ratio": near_cone_scene_scale_ratio,
            "near_cone_removed_points": near_cone_removed,
            "points_before_subsample": points_before_subsample,
            "points_rendered": int(points.shape[0]),
            "render_scene_scale": scene_scale,
            "reference_selection_scene_scale": reference_scene_scale,
        },
        "trajectory": {
            "start_w2c": trajectory_w2cs[0].tolist(),
            "target_w2c": trajectory_w2cs[-1].tolist(),
            "target_intrinsic": trajectory_intrinsics[-1].tolist(),
        },
    }
    _write_json(
        output_scene / "target_view" / "traj0" / "adapter_manifest.json",
        result,
    )
    return result


def _validated_pointcloud_override(
    value: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an exact external point cloud without applying VGGT filtering."""

    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("pointcloud_override must be a (points, colors) tuple")
    points = np.asarray(value[0], dtype=np.float32)
    colors = np.asarray(value[1])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("pointcloud_override points must have shape [N, 3]")
    if colors.ndim != 2 or colors.shape != points.shape:
        raise ValueError("pointcloud_override colors must have shape [N, 3]")
    if points.shape[0] < 100:
        raise ValueError("pointcloud_override must contain at least 100 points")
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError("pointcloud_override must contain only finite values")
    colors_uint8 = np.clip(colors, 0, 255).astype(np.uint8, copy=False)
    return points.copy(), colors_uint8.copy()


def _load_reconstruction_arrays(
    reconstruction_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, np.ndarray]:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("reconstruction manifest must contain a files object")
    arrays: dict[str, np.ndarray] = {}
    for name in (
        "world_points",
        "world_points_conf",
        "extrinsic",
        "intrinsic",
        "image_tensor",
    ):
        entry = files.get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"reconstruction manifest is missing files.{name}.path")
        arrays[name] = np.load(reconstruction_dir / entry["path"], allow_pickle=False)
    return arrays


def _load_transform_info(
    reconstruction_dir: Path,
    manifest: dict[str, Any],
    *,
    expected_views: int,
) -> list[dict[str, Any]]:
    files = manifest.get("files")
    entry = files.get("transform_info") if isinstance(files, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
        raise ValueError("reconstruction manifest is missing files.transform_info.path")
    path = reconstruction_dir / entry["path"]
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, list) or len(payload) != expected_views:
        raise ValueError("transform_info must contain one entry per reconstructed view")
    if any(not isinstance(item, dict) for item in payload):
        raise ValueError("transform_info entries must be objects")
    return payload


def _prepare_reference_views(
    images: np.ndarray,
    intrinsics: np.ndarray,
    transform_info: Sequence[dict[str, Any]],
    *,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Remove VGGT padding and express every reference in one output canvas."""

    view_count, reconstruction_height, reconstruction_width = images.shape[:3]
    if intrinsics.shape != (view_count, 3, 3):
        raise ValueError("reference intrinsics must have shape [views, 3, 3]")
    if len(transform_info) != view_count:
        raise ValueError("transform_info must match the reference view count")
    output_width, output_height = output_size
    if output_width <= 0 or output_height <= 0:
        raise ValueError("reference output size must be positive")

    prepared_images: list[np.ndarray] = []
    prepared_intrinsics = np.asarray(intrinsics, dtype=np.float64).copy()
    content_boxes: list[tuple[int, int, int, int]] = []
    for index, info in enumerate(transform_info):
        content_box = _primary_content_box(
            info,
            reconstruction_size=(reconstruction_width, reconstruction_height),
        )
        content_box = _center_crop_to_aspect(
            content_box,
            aspect_ratio=output_width / output_height,
        )
        left, top, right, bottom = content_box
        content_width = right - left
        content_height = bottom - top
        scale_x = output_width / content_width
        scale_y = output_height / content_height
        prepared_intrinsics[index, 0, 2] -= left
        prepared_intrinsics[index, 1, 2] -= top
        prepared_intrinsics[index, 0, :] *= scale_x
        prepared_intrinsics[index, 1, :] *= scale_y

        image = Image.fromarray(images[index], mode="RGB")
        prepared_images.append(
            np.asarray(
                image.crop(content_box).resize(
                    output_size,
                    Image.Resampling.BICUBIC,
                ),
                dtype=np.uint8,
            )
        )
        content_boxes.append(content_box)
    return np.stack(prepared_images), prepared_intrinsics, content_boxes


def _primary_content_box(
    transform_info: dict[str, Any],
    *,
    reconstruction_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    preprocessed_width, preprocessed_height = _positive_pair(
        transform_info.get("preprocessed_shape"),
        "preprocessed_shape",
    )
    crop_box = transform_info.get("crop_box")
    if crop_box is not None:
        crop_left, crop_top, crop_right, crop_bottom = _integer_quad(
            crop_box,
            "crop_box",
        )
        if crop_right <= crop_left or crop_bottom <= crop_top:
            raise ValueError("crop_box must have positive area")
        base_width = crop_right - crop_left
        base_height = crop_bottom - crop_top
        left = 0
        top = 0
        right = base_width
        bottom = base_height
    else:
        pad_left, pad_right, pad_top, pad_bottom = _padding_quad(
            transform_info.get("pad_box"),
            "pad_box",
        )
        base_width = preprocessed_width + pad_left + pad_right
        base_height = preprocessed_height + pad_top + pad_bottom
        left = pad_left
        top = pad_top
        right = left + preprocessed_width
        bottom = top + preprocessed_height

    multi_left, multi_right, multi_top, multi_bottom = _padding_quad(
        transform_info.get("multi_image_padding"),
        "multi_image_padding",
    )
    reconstructed_width = base_width + multi_left + multi_right
    reconstructed_height = base_height + multi_top + multi_bottom
    if (reconstructed_width, reconstructed_height) != reconstruction_size:
        raise ValueError("transform_info does not reproduce the image tensor size")
    return (
        left + multi_left,
        top + multi_top,
        right + multi_left,
        bottom + multi_top,
    )


def _center_crop_to_aspect(
    content_box: tuple[int, int, int, int],
    *,
    aspect_ratio: float,
) -> tuple[int, int, int, int]:
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio must be finite and positive")
    left, top, right, bottom = content_box
    width = right - left
    height = bottom - top
    current_ratio = width / height
    if current_ratio > aspect_ratio:
        cropped_width = min(width, max(1, round(height * aspect_ratio)))
        left += (width - cropped_width) // 2
        right = left + cropped_width
    elif current_ratio < aspect_ratio:
        cropped_height = min(height, max(1, round(width / aspect_ratio)))
        top += (height - cropped_height) // 2
        bottom = top + cropped_height
    return left, top, right, bottom


def _positive_pair(value: Any, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(not isinstance(item, int) or item <= 0 for item in value)
    ):
        raise ValueError(f"{name} must contain two positive integers")
    return int(value[0]), int(value[1])


def _integer_quad(value: Any, name: str) -> tuple[int, int, int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or any(not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"{name} must contain four integers")
    return tuple(int(item) for item in value)


def _padding_quad(value: Any, name: str) -> tuple[int, int, int, int]:
    if value is None:
        return 0, 0, 0, 0
    result = _integer_quad(value, name)
    if any(item < 0 for item in result):
        raise ValueError(f"{name} must contain nonnegative integers")
    return result


def _validate_reconstruction_shapes(
    arrays: dict[str, np.ndarray],
    view_count: int,
    height: int,
    width: int,
) -> None:
    expected = {
        "world_points": (view_count, height, width, 3),
        "world_points_conf": (view_count, height, width),
        "extrinsic": (view_count, 4, 4),
        "intrinsic": (view_count, 3, 3),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {arrays[name].shape}"
            )
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} contains non-finite values")


def _resolve_reference_indices(
    manifest: dict[str, Any],
    *,
    view_count: int,
    explicit_indices: Sequence[int] | None,
    include_bev_helpers: bool,
) -> list[int]:
    if explicit_indices is not None:
        indices = list(dict.fromkeys(int(index) for index in explicit_indices))
    else:
        inputs = manifest.get("inputs")
        if isinstance(inputs, list) and len(inputs) == view_count:
            allowed_kinds = {"source", "accepted_bev_helper"}
            if not include_bev_helpers:
                allowed_kinds.remove("accepted_bev_helper")
            indices = [
                index
                for index, item in enumerate(inputs)
                if isinstance(item, dict) and item.get("kind") in allowed_kinds
            ]
        else:
            indices = list(range(view_count))
    if any(index < 0 or index >= view_count for index in indices):
        raise ValueError(f"reference indices must be in [0, {view_count - 1}]")
    if len(indices) < 2:
        raise ValueError(
            f"WorldStereo VGGT adapter requires at least 2 reference views, "
            f"got {len(indices)}"
        )
    return indices


def _resolve_pointcloud_view_indices(
    manifest: dict[str, Any],
    *,
    view_count: int,
) -> list[int]:
    """Load the manifest-owned helper-deduplicated point-cloud view subset."""

    raw_indices = manifest.get("pointcloud_view_indices")
    if not isinstance(raw_indices, list) or not raw_indices:
        raise ValueError(
            "reconstruction manifest requires non-empty pointcloud_view_indices"
        )
    if any(type(index) is not int for index in raw_indices):
        raise TypeError("pointcloud_view_indices must contain integers")
    indices = list(raw_indices)
    if len(set(indices)) != len(indices):
        raise ValueError("pointcloud_view_indices must be unique")
    if any(index < 0 or index >= view_count for index in indices):
        raise ValueError(f"pointcloud_view_indices must be in [0, {view_count - 1}]")
    return indices


def _image_tensor_to_uint8(image_tensor: np.ndarray) -> np.ndarray:
    images = np.asarray(image_tensor)
    if images.ndim != 4:
        raise ValueError("image_tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    elif images.shape[-1] != 3:
        raise ValueError("image_tensor must contain three RGB channels")
    return np.clip(images * 255.0, 0.0, 255.0).astype(np.uint8)


def _resolved_target_camera(
    payload: dict[str, Any],
    *,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    world_pose = payload.get("world_pose")
    if not isinstance(world_pose, dict):
        raise ValueError("resolved camera is missing world_pose")
    position = _vector3(world_pose.get("position_xyz"), "world_pose.position_xyz")
    forward = _normalize(
        _vector3(world_pose.get("forward_xyz"), "world_pose.forward_xyz")
    )
    up_hint = _normalize(
        _vector3(world_pose.get("up_hint_xyz"), "world_pose.up_hint_xyz")
    )
    right = _normalize(np.cross(forward, up_hint))
    down = _normalize(np.cross(forward, right))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.stack((right, down, forward), axis=1)
    c2w[:3, 3] = position

    intrinsic = np.asarray(payload.get("intrinsic"), dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("resolved camera intrinsic must be a finite 3x3 matrix")
    image_size = payload.get("render_image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(not isinstance(value, int) or value <= 0 for value in image_size)
    ):
        raise ValueError("resolved camera render_image_size must be [width, height]")
    scaled_intrinsic = _scale_intrinsics(
        intrinsic[None],
        source_size=(image_size[0], image_size[1]),
        target_size=output_size,
    )[0]
    return np.linalg.inv(c2w), scaled_intrinsic


def _filter_points(
    world_points: np.ndarray,
    world_points_conf: np.ndarray,
    images: np.ndarray,
    *,
    confidence_percentile: float,
    view_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    point_views = np.asarray(world_points, dtype=np.float32)
    confidence_views = np.asarray(world_points_conf, dtype=np.float32)
    color_views = np.asarray(images, dtype=np.uint8)
    if view_indices is not None:
        indices = np.asarray(tuple(view_indices), dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("point-cloud view_indices must be non-empty")
        point_views = point_views[indices]
        confidence_views = confidence_views[indices]
        color_views = color_views[indices]
    points = point_views.reshape(-1, 3)
    confidence = confidence_views.reshape(-1)
    colors_uint8 = color_views.reshape(-1, 3)
    finite = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(confidence)
        & (confidence > MINIMUM_POINT_CONFIDENCE)
    )
    threshold = (
        float(np.percentile(confidence[finite], confidence_percentile))
        if np.any(finite) and confidence_percentile > 0.0
        else 0.0
    )
    keep = finite & (confidence >= threshold)
    keep &= colors_uint8.sum(axis=1) >= 16
    keep &= ~np.all(colors_uint8 > 240, axis=1)
    if not np.any(keep):
        raise ValueError("VGGT filtering removed every point")
    return (
        points[keep],
        colors_uint8[keep],
        confidence[keep],
        threshold,
    )


def _remove_near_target_cone(
    points: np.ndarray,
    colors: np.ndarray,
    confidence: np.ndarray,
    *,
    target_w2c: np.ndarray,
    half_angle_degrees: float,
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if half_angle_degrees <= 0.0 or max_distance <= 0.0:
        return points, colors, confidence, 0
    if half_angle_degrees >= 90.0:
        raise ValueError("near cone half angle must be smaller than 90 degrees")
    target_c2w = np.linalg.inv(target_w2c)
    position = target_c2w[:3, 3]
    forward = _normalize(target_c2w[:3, 2])
    offsets = points - position[None]
    depth = offsets @ forward
    radial = np.linalg.norm(offsets - depth[:, None] * forward[None], axis=1)
    remove = (
        (depth > 0.0)
        & (depth <= max_distance)
        & (radial <= depth * math.tan(math.radians(half_angle_degrees)))
    )
    keep = ~remove
    return points[keep], colors[keep], confidence[keep], int(remove.sum())


def _robust_scene_scale(points: np.ndarray) -> float:
    lower = np.percentile(points, 5.0, axis=0)
    upper = np.percentile(points, 95.0, axis=0)
    return max(float(np.linalg.norm(upper - lower)), 1e-6)


def _deterministic_subsample(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] <= max_points:
        return points, colors
    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices], colors[indices]


def _select_start_reference(
    source_w2cs: np.ndarray,
    target_w2c: np.ndarray,
    reference_indices: Sequence[int],
    *,
    points: np.ndarray,
    source_intrinsics: np.ndarray,
    target_intrinsic: np.ndarray,
    image_size: tuple[int, int],
    scene_scale: float,
    preferred_indices: Sequence[int] | None = None,
) -> tuple[int, dict[int, dict[str, float | int]]]:
    """Choose the reference that best supports the target view and pose."""

    if not reference_indices:
        raise ValueError("start-camera selection requires at least one reference")
    if not math.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("scene_scale must be finite and positive")
    if source_intrinsics.shape != (source_w2cs.shape[0], 3, 3):
        raise ValueError("source intrinsics must align with source cameras")
    coverage = _target_view_coverage_by_reference(
        points,
        source_w2cs,
        source_intrinsics,
        target_w2c,
        target_intrinsic,
        reference_indices,
        image_size=image_size,
        scene_scale=scene_scale,
    )
    target_c2w = np.linalg.inv(target_w2c)
    target_position = target_c2w[:3, 3]
    target_forward = _normalize(target_c2w[:3, 2])
    scores: dict[int, dict[str, float | int]] = {}
    for index in reference_indices:
        source_c2w = np.linalg.inv(source_w2cs[index])
        source_position = source_c2w[:3, 3]
        source_forward = _normalize(source_c2w[:3, 2])
        cosine = float(np.clip(np.dot(source_forward, target_forward), -1.0, 1.0))
        angular_error_degrees = math.degrees(math.acos(cosine))
        translation_distance = float(np.linalg.norm(source_position - target_position))
        normalized_translation_distance = translation_distance / scene_scale
        bounded_translation_distance = min(normalized_translation_distance, 1.0)
        target_grid_coverage_ratio = float(
            coverage[index]["target_grid_coverage_ratio"]
        )
        score = (
            START_COVERAGE_WEIGHT * (1.0 - target_grid_coverage_ratio)
            + START_ANGLE_WEIGHT * angular_error_degrees / 180.0
            + START_TRANSLATION_WEIGHT * bounded_translation_distance
        )
        scores[int(index)] = {
            **coverage[index],
            "angular_error_degrees": angular_error_degrees,
            "translation_distance": translation_distance,
            "normalized_translation_distance": normalized_translation_distance,
            "bounded_normalized_translation_distance": bounded_translation_distance,
            "score": score,
        }
    selection_indices = (
        list(dict.fromkeys(int(index) for index in preferred_indices))
        if preferred_indices is not None
        else list(scores)
    )
    if not selection_indices:
        raise ValueError("preferred start-camera indices must not be empty")
    if any(index not in scores for index in selection_indices):
        raise ValueError("preferred start-camera indices must be reference views")
    start_index = min(
        selection_indices,
        key=lambda index: (
            scores[index]["score"],
            -scores[index]["target_grid_coverage_ratio"],
            scores[index]["angular_error_degrees"],
            scores[index]["translation_distance"],
            index,
        ),
    )
    return start_index, scores


def _target_view_coverage_by_reference(
    points: np.ndarray,
    source_w2cs: np.ndarray,
    source_intrinsics: np.ndarray,
    target_w2c: np.ndarray,
    target_intrinsic: np.ndarray,
    reference_indices: Sequence[int],
    *,
    image_size: tuple[int, int],
    scene_scale: float,
) -> dict[int, dict[str, float | int]]:
    """Measure how much target-view geometry is visible from each reference."""

    if points.shape[0] > START_COVERAGE_MAX_POINTS:
        sample_indices = np.linspace(
            0,
            points.shape[0] - 1,
            START_COVERAGE_MAX_POINTS,
            dtype=np.int64,
        )
        points = points[sample_indices]
    target_indices, target_pixels = _visible_point_projection(
        points,
        target_w2c,
        target_intrinsic,
        image_size=image_size,
        scene_scale=scene_scale,
    )
    target_cells = _projection_grid_cells(
        target_pixels,
        image_size=image_size,
        grid_size=START_COVERAGE_GRID_SIZE,
    )
    target_cell_count = int(np.unique(target_cells).size)
    target_point_count = int(target_indices.size)
    if target_cell_count == 0 or target_point_count == 0:
        return {
            int(index): {
                "target_grid_coverage_ratio": 0.0,
                "target_visible_point_ratio": 0.0,
                "target_visible_grid_cell_count": target_cell_count,
                "shared_target_grid_cell_count": 0,
                "target_visible_point_count": target_point_count,
                "shared_target_visible_point_count": 0,
            }
            for index in reference_indices
        }

    target_cell_by_point = np.full(points.shape[0], -1, dtype=np.int32)
    target_cell_by_point[target_indices] = target_cells
    metrics: dict[int, dict[str, float | int]] = {}
    for index in reference_indices:
        source_indices, _ = _visible_point_projection(
            points,
            source_w2cs[index],
            source_intrinsics[index],
            image_size=image_size,
            scene_scale=scene_scale,
        )
        source_visible = np.zeros(points.shape[0], dtype=bool)
        source_visible[source_indices] = True
        shared_indices = target_indices[source_visible[target_indices]]
        shared_cells = target_cell_by_point[shared_indices]
        shared_cell_count = int(np.unique(shared_cells).size)
        shared_point_count = int(shared_indices.size)
        metrics[int(index)] = {
            "target_grid_coverage_ratio": shared_cell_count / target_cell_count,
            "target_visible_point_ratio": shared_point_count / target_point_count,
            "target_visible_grid_cell_count": target_cell_count,
            "shared_target_grid_cell_count": shared_cell_count,
            "target_visible_point_count": target_point_count,
            "shared_target_visible_point_count": shared_point_count,
        }
    return metrics


def _visible_point_projection(
    points: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    *,
    image_size: tuple[int, int],
    scene_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the nearest visible point layer into one camera image."""

    width, height = image_size
    camera_points = points.astype(np.float64) @ world_to_camera[:3, :3].T
    camera_points += world_to_camera[:3, 3]
    depth = camera_points[:, 2]
    finite = np.isfinite(camera_points).all(axis=1) & (depth > 1e-4)
    finite_indices = np.flatnonzero(finite)
    pixels_x = np.zeros(points.shape[0], dtype=np.int64)
    pixels_y = np.zeros(points.shape[0], dtype=np.int64)
    pixels_x[finite_indices] = np.rint(
        intrinsic[0, 0] * camera_points[finite_indices, 0] / depth[finite_indices]
        + intrinsic[0, 2]
    ).astype(np.int64)
    pixels_y[finite_indices] = np.rint(
        intrinsic[1, 1] * camera_points[finite_indices, 1] / depth[finite_indices]
        + intrinsic[1, 2]
    ).astype(np.int64)
    in_frame = finite
    in_frame &= (pixels_x >= 0) & (pixels_x < width)
    in_frame &= (pixels_y >= 0) & (pixels_y < height)
    point_indices = np.flatnonzero(in_frame)
    if point_indices.size == 0:
        return point_indices, np.empty((0, 2), dtype=np.int64)

    projected_x = pixels_x[point_indices]
    projected_y = pixels_y[point_indices]
    projected_depth = depth[point_indices].astype(np.float32, copy=False)
    flat_pixels = projected_y * width + projected_x
    z_buffer = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(z_buffer, flat_pixels, projected_depth)
    depth_tolerance = max(
        scene_scale * START_VISIBILITY_DEPTH_TOLERANCE_SCENE_RATIO,
        1e-4,
    )
    visible = projected_depth <= z_buffer[flat_pixels] + depth_tolerance
    visible_indices = point_indices[visible]
    visible_pixels = np.stack(
        (projected_x[visible], projected_y[visible]),
        axis=1,
    )
    return visible_indices, visible_pixels


def _projection_grid_cells(
    pixels: np.ndarray,
    *,
    image_size: tuple[int, int],
    grid_size: tuple[int, int],
) -> np.ndarray:
    """Map projected image pixels into stable coarse target-view cells."""

    width, height = image_size
    grid_width, grid_height = grid_size
    cells_x = np.minimum(pixels[:, 0] * grid_width // width, grid_width - 1)
    cells_y = np.minimum(pixels[:, 1] * grid_height // height, grid_height - 1)
    return (cells_y * grid_width + cells_x).astype(np.int32, copy=False)


def _limit_reference_indices(
    reference_indices: Sequence[int],
    scores: dict[int, dict[str, float | int]],
    *,
    max_references: int,
    required_indices: Sequence[int] = (),
) -> list[int]:
    """Keep the target-nearest references while preserving manifest order."""

    if max_references <= 0:
        raise ValueError("max_references must be positive")
    required = set(int(index) for index in required_indices)
    if not required.issubset(reference_indices):
        raise ValueError("required reference indices must be candidate references")
    if len(required) > max_references:
        raise ValueError("required reference indices exceed max_references")
    if len(reference_indices) <= max_references:
        return list(reference_indices)
    ranked = sorted(
        reference_indices,
        key=lambda index: (
            scores[index]["score"],
            scores[index]["angular_error_degrees"],
            scores[index]["translation_distance"],
            index,
        ),
    )
    included = set(required)
    for index in ranked:
        if len(included) >= max_references:
            break
        included.add(index)
    return [index for index in reference_indices if index in included]


def _reference_indices_for_kind(
    manifest: dict[str, Any],
    reference_indices: Sequence[int],
    *,
    kind: str,
) -> list[int]:
    inputs = manifest.get("inputs")
    if not isinstance(inputs, list):
        return []
    return [
        index
        for index in reference_indices
        if index < len(inputs)
        and isinstance(inputs[index], dict)
        and inputs[index].get("kind") == kind
    ]


def _manifest_input_identity(
    manifest: dict[str, Any],
    index: int,
) -> dict[str, str]:
    inputs = manifest.get("inputs")
    if not isinstance(inputs, list) or index >= len(inputs):
        return {"kind": "unknown", "image_id": str(index)}
    item = inputs[index]
    if not isinstance(item, dict):
        return {"kind": "unknown", "image_id": str(index)}
    kind = item.get("kind")
    image_id = item.get("image_id")
    return {
        "kind": kind if isinstance(kind, str) else "unknown",
        "image_id": image_id if isinstance(image_id, str) else str(index),
    }


def _interpolate_camera_trajectory(
    start_w2c: np.ndarray,
    target_w2c: np.ndarray,
    start_intrinsic: np.ndarray,
    target_intrinsic: np.ndarray,
    *,
    frame_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    start_c2w = np.linalg.inv(start_w2c)
    target_c2w = np.linalg.inv(target_w2c)
    rotations = Rotation.from_matrix(
        np.stack((start_c2w[:3, :3], target_c2w[:3, :3]), axis=0)
    )
    slerp = Slerp([0.0, 1.0], rotations)
    linear_time = np.linspace(0.0, 1.0, frame_count, dtype=np.float64)
    eased_time = linear_time * linear_time * (3.0 - 2.0 * linear_time)
    c2ws = np.repeat(np.eye(4, dtype=np.float64)[None], frame_count, axis=0)
    c2ws[:, :3, :3] = slerp(eased_time).as_matrix()
    c2ws[:, :3, 3] = (
        start_c2w[:3, 3][None] * (1.0 - eased_time[:, None])
        + target_c2w[:3, 3][None] * eased_time[:, None]
    )
    intrinsics = (
        start_intrinsic[None] * (1.0 - eased_time[:, None, None])
        + target_intrinsic[None] * eased_time[:, None, None]
    )
    return np.linalg.inv(c2ws), intrinsics


def _scale_intrinsics(
    intrinsics: np.ndarray,
    *,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    target_width, target_height = target_size
    scaled = np.asarray(intrinsics, dtype=np.float64).copy()
    scaled[..., 0, :] *= target_width / source_width
    scaled[..., 1, :] *= target_height / source_height
    return scaled


def _render_point_cloud_trajectory(
    points: np.ndarray,
    colors: np.ndarray,
    w2cs: np.ndarray,
    intrinsics: np.ndarray,
    *,
    render_size: tuple[int, int],
    point_radius: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    width, height = render_size
    homogeneous_points = np.concatenate(
        (points.astype(np.float64), np.ones((points.shape[0], 1), dtype=np.float64)),
        axis=1,
    )
    render_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    offsets = [
        (offset_x, offset_y)
        for offset_y in range(-point_radius, point_radius + 1)
        for offset_x in range(-point_radius, point_radius + 1)
        if offset_x * offset_x + offset_y * offset_y <= point_radius * point_radius
    ]
    if not offsets:
        offsets = [(0, 0)]

    for w2c, intrinsic in zip(w2cs, intrinsics, strict=True):
        camera_points = (w2c @ homogeneous_points.T).T[:, :3]
        depth = camera_points[:, 2]
        in_front = np.isfinite(camera_points).all(axis=1) & (depth > 1e-4)
        camera_points = camera_points[in_front]
        frame_depth = depth[in_front]
        frame_colors = colors[in_front]
        pixels_x = np.rint(
            intrinsic[0, 0] * camera_points[:, 0] / frame_depth + intrinsic[0, 2]
        ).astype(np.int64)
        pixels_y = np.rint(
            intrinsic[1, 1] * camera_points[:, 1] / frame_depth + intrinsic[1, 2]
        ).astype(np.int64)

        z_buffer = np.full(width * height, np.inf, dtype=np.float32)
        projected: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for offset_x, offset_y in offsets:
            x = pixels_x + offset_x
            y = pixels_y + offset_y
            in_frame = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            flat_pixels = y[in_frame] * width + x[in_frame]
            visible_depth = frame_depth[in_frame].astype(np.float32, copy=False)
            visible_colors = frame_colors[in_frame]
            np.minimum.at(z_buffer, flat_pixels, visible_depth)
            projected.append((flat_pixels, visible_depth, visible_colors))

        frame = np.zeros((height * width, 3), dtype=np.uint8)
        for flat_pixels, visible_depth, visible_colors in projected:
            nearest = visible_depth <= z_buffer[flat_pixels] + 1e-5
            frame[flat_pixels[nearest]] = visible_colors[nearest]
        blank = np.isinf(z_buffer).reshape(height, width)
        render_frames.append(frame.reshape(height, width, 3))
        mask_frames.append(
            np.repeat((blank * 255).astype(np.uint8)[..., None], 3, axis=2)
        )
    return render_frames, mask_frames


def _write_worldstereo_scene(
    *,
    output_scene: Path,
    images: np.ndarray,
    source_w2cs: np.ndarray,
    source_intrinsics: np.ndarray,
    reference_indices: Sequence[int],
    start_index: int,
    trajectory_w2cs: np.ndarray,
    trajectory_intrinsics: np.ndarray,
    render_frames: Sequence[np.ndarray],
    mask_frames: Sequence[np.ndarray],
    prompt: str,
    source_size: tuple[int, int],
    render_size: tuple[int, int],
) -> None:
    bank_dir = output_scene / "pano_bank"
    bank_images_dir = bank_dir / "images"
    trajectory_dir = output_scene / "target_view" / "traj0"
    bank_images_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    bank_cameras: dict[str, dict[str, list[Any]]] = {}
    for bank_index, source_index in enumerate(reference_indices):
        key = f"{bank_index:04d}"
        Image.fromarray(images[source_index], mode="RGB").save(
            bank_images_dir / f"{key}.png"
        )
        bank_cameras[key] = {
            "extrinsic": source_w2cs[source_index].tolist(),
            "intrinsic": source_intrinsics[source_index].tolist(),
        }
    _write_json(bank_dir / "cameras.json", bank_cameras)

    Image.fromarray(images[start_index], mode="RGB").save(
        output_scene / "target_view" / "start_frame.png"
    )
    if not render_frames or not mask_frames:
        raise ValueError("WorldStereo scene requires non-empty render and mask frames")
    if len(render_frames) != len(mask_frames):
        raise ValueError("WorldStereo render and mask frame counts must match")
    Image.fromarray(render_frames[-1], mode="RGB").save(
        trajectory_dir / "render_last_frame.png"
    )
    Image.fromarray(mask_frames[-1], mode="RGB").save(
        trajectory_dir / "render_mask_last_frame.png"
    )
    _write_json(
        trajectory_dir / "camera.json",
        {
            "extrinsic": trajectory_w2cs.tolist(),
            "intrinsic": trajectory_intrinsics.tolist(),
            "width": source_size[0],
            "height": source_size[1],
            "type": "vggt-source-to-target",
        },
    )
    _write_json(trajectory_dir / "traj_caption.json", {"prompt": prompt})
    _write_json(output_scene / "meta_info.json", {"scene_type": "perspective"})
    _write_video(trajectory_dir / "render.mp4", render_frames, fps=16)
    _write_video(trajectory_dir / "render_mask.mp4", mask_frames, fps=16)
    _write_json(
        trajectory_dir / "render_metadata.json",
        {
            "source_size": list(source_size),
            "render_size": list(render_size),
            "mask_semantics": "white pixels require synthesis; black pixels are observed",
        },
    )


def _write_video(path: Path, frames: Sequence[np.ndarray], *, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("video requires at least one frame")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to initialize MP4 writer for {path}")
    try:
        for frame in frames:
            if frame.shape != (height, width, 3):
                raise ValueError("all video frames must share one RGB shape")
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _vector3(value: object, field_name: str) -> np.ndarray:
    if isinstance(value, dict):
        value = [value.get("x"), value.get("y"), value.get("z")]
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{field_name} must contain three finite numbers")
    return vector


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("camera axis must be a finite non-zero vector")
    return vector / norm
