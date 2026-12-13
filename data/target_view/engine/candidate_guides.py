"""Render Stage7-compatible RGB and depth guides for a target camera."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from PIL import Image

from data.target_view.contracts.candidate import (
    TargetViewCandidatePrecheck,
    TargetViewResolvedCamera,
)
from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.engine.projection import (
    TargetViewCandidatePointCloud,
    near_camera_cone_mask,
    project_world_points_pinhole,
)
from data.utils.json import freeze_json, normalize_json


@dataclass(frozen=True)
class RenderedTargetViewGuides:
    """In-memory candidate guides and z-buffer shared with visibility checks."""

    camera: TargetViewResolvedCamera
    rgb_image: Image.Image
    depth_image: Image.Image
    depth_buffer: np.ndarray
    effective_keep_mask: np.ndarray
    near_camera_excluded_mask: np.ndarray
    rendering: Mapping[str, object]
    depth_rendering: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate guide dimensions, masks, z-buffer, and immutable diagnostics."""

        if not isinstance(self.camera, TargetViewResolvedCamera):
            raise TypeError("camera must be TargetViewResolvedCamera")
        expected_size = self.camera.image_size
        for image, name in (
            (self.rgb_image, "rgb_image"),
            (self.depth_image, "depth_image"),
        ):
            if not isinstance(image, Image.Image) or image.size != expected_size:
                raise ValueError(f"{name} must match target camera dimensions")
        depth_buffer = np.array(self.depth_buffer, dtype=np.float32, copy=True)
        expected_shape = (self.camera.image_height, self.camera.image_width)
        if depth_buffer.shape != expected_shape:
            raise ValueError("depth_buffer must match target camera dimensions")
        keep = np.array(self.effective_keep_mask, dtype=bool, copy=True)
        excluded = np.array(self.near_camera_excluded_mask, dtype=bool, copy=True)
        if keep.ndim != 1 or excluded.shape != keep.shape:
            raise ValueError(
                "candidate render masks must be aligned one-dimensional arrays"
            )
        if np.any(keep & excluded):
            raise ValueError(
                "effective keep and near-cone exclusion masks must be disjoint"
            )
        rendering = freeze_json(self.rendering)
        depth_rendering = freeze_json(self.depth_rendering)
        if not isinstance(rendering, Mapping) or not isinstance(
            depth_rendering,
            Mapping,
        ):
            raise TypeError("guide rendering metadata must be JSON objects")
        for array in (depth_buffer, keep, excluded):
            array.setflags(write=False)
        object.__setattr__(self, "rgb_image", self.rgb_image.convert("RGB").copy())
        object.__setattr__(self, "depth_image", self.depth_image.convert("RGB").copy())
        object.__setattr__(self, "depth_buffer", depth_buffer)
        object.__setattr__(self, "effective_keep_mask", keep)
        object.__setattr__(self, "near_camera_excluded_mask", excluded)
        object.__setattr__(self, "rendering", rendering)
        object.__setattr__(self, "depth_rendering", depth_rendering)

    def to_diagnostics(self) -> dict[str, object]:
        """Return portable candidate guide diagnostics without image payloads."""

        return {
            "camera": self.camera.to_dict(),
            "rendering": normalize_json(self.rendering),
            "depth_rendering": normalize_json(self.depth_rendering),
        }


def render_target_view_guides(
    point_cloud: TargetViewCandidatePointCloud,
    camera: TargetViewResolvedCamera,
    *,
    scene_scale: float,
    config: TargetViewCandidateConfig,
) -> RenderedTargetViewGuides:
    """Render RGB and inverse-linear depth from one candidate point cloud."""

    if not isinstance(point_cloud, TargetViewCandidatePointCloud):
        raise TypeError("point_cloud must be TargetViewCandidatePointCloud")
    if not isinstance(config, TargetViewCandidateConfig):
        raise TypeError("config must be TargetViewCandidateConfig")
    if not np.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("scene_scale must be finite and positive")
    cone_max_distance = (
        scene_scale * config.near_camera_cone_depth_ratio
        if config.near_camera_cone_enabled
        else 0.0
    )
    near_excluded = near_camera_cone_mask(
        point_cloud.vertices_raw,
        camera,
        half_angle_degrees=config.near_camera_cone_half_angle_degrees,
        max_distance=cone_max_distance,
    )
    effective_keep = point_cloud.keep_mask & ~near_excluded
    points = point_cloud.vertices_raw[effective_keep]
    colors = point_cloud.colors_raw[effective_keep]
    projection = project_world_points_pinhole(points, camera)
    depth_buffer = _rasterize_depth_buffer(
        projection.pixels_xy,
        projection.depth,
        projection.in_frame,
        image_size=camera.image_size,
        point_radius=config.point_radius,
    )
    rgb_image = _render_rgb(
        projection.pixels_xy,
        projection.depth,
        projection.in_frame,
        colors,
        depth_buffer=depth_buffer,
        image_size=camera.image_size,
        point_radius=config.point_radius,
    )
    depth_image, depth_metadata = _render_depth(
        projection.pixels_xy,
        projection.depth,
        projection.in_frame,
        depth_buffer=depth_buffer,
        image_size=camera.image_size,
        point_radius=config.point_radius,
        near_percentile=config.depth_near_percentile,
        far_percentile=config.depth_far_percentile,
        fov_degrees=camera.fov_degrees,
    )
    renderable_before = point_cloud.renderable_point_count
    excluded_renderable = int(np.count_nonzero(point_cloud.keep_mask & near_excluded))
    rendering = {
        "method": "vggt_world_point_target_pinhole",
        "candidate_point_filter": {
            "confidence_validity_threshold": 1e-5,
            "confidence_percentile": config.confidence_percentile,
            "confidence_threshold": point_cloud.confidence_threshold,
            "black_background_sum_threshold": 16,
            "white_background_channel_threshold": 240,
            "knn_density_filtering": False,
            "renderable_point_count": renderable_before,
        },
        "near_camera_cone_filtering": {
            "enabled": config.near_camera_cone_enabled,
            "half_angle_degrees": config.near_camera_cone_half_angle_degrees,
            "depth_ratio_of_scene_scale": config.near_camera_cone_depth_ratio,
            "max_distance": cone_max_distance,
            "renderable_point_count_before_filter": renderable_before,
            "excluded_point_count": excluded_renderable,
            "excluded_renderable_point_ratio": (
                excluded_renderable / max(renderable_before, 1)
            ),
            "excluded_raw_point_count": int(np.count_nonzero(near_excluded)),
        },
        "visible_point_count": int(np.count_nonzero(projection.in_frame)),
        "point_radius": config.point_radius,
        "image_size": list(camera.image_size),
        "fov_degrees": camera.fov_degrees,
        "background_color_rgb": [255, 255, 255],
        "pointcloud_exclusion": {
            "excluded": False,
            "reason": "target_candidate_preview_keeps_all_objects",
        },
    }
    return RenderedTargetViewGuides(
        camera=camera,
        rgb_image=rgb_image,
        depth_image=depth_image,
        depth_buffer=depth_buffer,
        effective_keep_mask=effective_keep,
        near_camera_excluded_mask=near_excluded,
        rendering=rendering,
        depth_rendering=depth_metadata,
    )


def precheck_target_view_guide(
    image: Image.Image,
    camera: TargetViewResolvedCamera,
    *,
    config: TargetViewCandidateConfig,
) -> TargetViewCandidatePrecheck:
    """Apply the strict Stage7 blank ratio rule to a cleaned RGB guide."""

    if image.size != camera.image_size:
        raise ValueError("precheck image must match target camera dimensions")
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    white = np.all(pixels >= config.white_threshold, axis=2)
    blank_ratio = float(np.mean(white))
    failed = blank_ratio > config.blank_ratio_threshold
    return TargetViewCandidatePrecheck(
        candidate_id=camera.candidate_id,
        status="failed" if failed else "passed",
        reason="discarded_blank_pointcloud_preview" if failed else "ok",
        blank_region_ratio=blank_ratio,
        blank_region_threshold=config.blank_ratio_threshold,
        white_threshold=config.white_threshold,
    )


def _rasterize_depth_buffer(
    pixels_xy: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    *,
    image_size: tuple[int, int],
    point_radius: int,
) -> np.ndarray:
    """Rasterize nearest target-camera depth with square point splats."""

    width, height = image_size
    flat_depth = np.full(width * height, np.inf, dtype=np.float32)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return flat_depth.reshape(height, width)
    center_x = np.rint(pixels_xy[valid_indices, 0]).astype(np.int32)
    center_y = np.rint(pixels_xy[valid_indices, 1]).astype(np.int32)
    point_depth = depth[valid_indices]
    for offset_y in range(-point_radius, point_radius + 1):
        for offset_x in range(-point_radius, point_radius + 1):
            target_x = center_x + offset_x
            target_y = center_y + offset_y
            inside = (
                (target_x >= 0)
                & (target_x < width)
                & (target_y >= 0)
                & (target_y < height)
            )
            target = target_y[inside] * width + target_x[inside]
            np.minimum.at(flat_depth, target, point_depth[inside])
    return flat_depth.reshape(height, width)


def _render_rgb(
    pixels_xy: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    colors: np.ndarray,
    *,
    depth_buffer: np.ndarray,
    image_size: tuple[int, int],
    point_radius: int,
) -> Image.Image:
    """Render nearest point colors over a white background."""

    width, height = image_size
    canvas = np.full((height * width, 3), 255, dtype=np.uint8)
    _paint_nearest_values(
        canvas,
        values=colors,
        pixels_xy=pixels_xy,
        depth=depth,
        valid=valid,
        depth_buffer=depth_buffer,
        image_size=image_size,
        point_radius=point_radius,
    )
    return Image.fromarray(canvas.reshape(height, width, 3), mode="RGB")


def _render_depth(
    pixels_xy: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    *,
    depth_buffer: np.ndarray,
    image_size: tuple[int, int],
    point_radius: int,
    near_percentile: float,
    far_percentile: float,
    fov_degrees: float,
) -> tuple[Image.Image, dict[str, object]]:
    """Render inverse-linear grayscale depth while reserving zero for empty pixels."""

    width, height = image_size
    visible_depth = depth[valid]
    canvas = np.zeros(height * width, dtype=np.uint8)
    near_depth: float | None = None
    far_depth: float | None = None
    if visible_depth.size:
        near_depth = float(np.percentile(visible_depth, near_percentile))
        far_depth = float(np.percentile(visible_depth, far_percentile))
        depth_span = max(far_depth - near_depth, 1e-6)
        intensity = np.zeros(depth.shape, dtype=np.uint8)
        clipped = np.clip(depth[valid], near_depth, far_depth)
        intensity[valid] = np.rint(
            1.0 + 254.0 * (far_depth - clipped) / depth_span
        ).astype(np.uint8)
        _paint_nearest_values(
            canvas,
            values=intensity,
            pixels_xy=pixels_xy,
            depth=depth,
            valid=valid,
            depth_buffer=depth_buffer,
            image_size=image_size,
            point_radius=point_radius,
        )
    gray = canvas.reshape(height, width)
    image = Image.fromarray(np.repeat(gray[..., None], 3, axis=2), mode="RGB")
    return image, {
        "encoding": "inverse_linear_grayscale",
        "near_is_bright": True,
        "empty_value": 0,
        "visible_point_count": int(visible_depth.shape[0]),
        "near_percentile": near_percentile,
        "far_percentile": far_percentile,
        "near_depth": near_depth,
        "far_depth": far_depth,
        "point_radius": point_radius,
        "image_size": [width, height],
        "image_width": width,
        "image_height": height,
        "fov_degrees": fov_degrees,
    }


def _paint_nearest_values(
    canvas: np.ndarray,
    *,
    values: np.ndarray,
    pixels_xy: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    depth_buffer: np.ndarray,
    image_size: tuple[int, int],
    point_radius: int,
) -> None:
    """Paint values only where each point agrees with the precomputed z-buffer."""

    width, height = image_size
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return
    center_x = np.rint(pixels_xy[valid_indices, 0]).astype(np.int32)
    center_y = np.rint(pixels_xy[valid_indices, 1]).astype(np.int32)
    point_depth = depth[valid_indices]
    flat_depth = depth_buffer.reshape(-1)
    for offset_y in range(-point_radius, point_radius + 1):
        for offset_x in range(-point_radius, point_radius + 1):
            target_x = center_x + offset_x
            target_y = center_y + offset_y
            inside = (
                (target_x >= 0)
                & (target_x < width)
                & (target_y >= 0)
                & (target_y < height)
            )
            source_indices = valid_indices[inside]
            target = target_y[inside] * width + target_x[inside]
            nearest = np.isclose(
                point_depth[inside],
                flat_depth[target],
                rtol=0.0,
                atol=1e-6,
            )
            canvas[target[nearest]] = values[source_indices[nearest]]
