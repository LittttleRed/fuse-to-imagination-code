"""Pinhole projection and raw reconstruction filtering for target views."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from data.target_view.contracts.candidate import TargetViewResolvedCamera
from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.contracts.planner import (
    MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT,
)
from data.target_view.engine.reconstruction import (
    TargetViewSceneReconstruction,
    as_numpy_array,
)


@dataclass(frozen=True)
class TargetViewCandidatePointCloud:
    """Raw per-pixel reconstruction points with the candidate render mask."""

    vertices_raw: np.ndarray
    colors_raw: np.ndarray
    confidence_raw: np.ndarray
    keep_mask: np.ndarray
    num_views: int
    view_height: int
    view_width: int
    confidence_threshold: float

    def __post_init__(self) -> None:
        """Validate and freeze aligned raw point, color, confidence, and mask arrays."""

        vertices = np.array(self.vertices_raw, dtype=np.float32, copy=True)
        colors = np.array(self.colors_raw, dtype=np.uint8, copy=True)
        confidence = np.array(self.confidence_raw, dtype=np.float32, copy=True)
        keep = np.array(self.keep_mask, dtype=bool, copy=True)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,):
            raise ValueError("vertices_raw must have shape [points, 3]")
        if colors.shape != vertices.shape:
            raise ValueError("colors_raw must match vertices_raw")
        if confidence.shape != (vertices.shape[0],):
            raise ValueError("confidence_raw must match point count")
        if keep.shape != (vertices.shape[0],):
            raise ValueError("keep_mask must match point count")
        for value, name in (
            (self.num_views, "num_views"),
            (self.view_height, "view_height"),
            (self.view_width, "view_width"),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_views * self.view_height * self.view_width != vertices.shape[0]:
            raise ValueError("view dimensions must account for every raw point")
        threshold = float(self.confidence_threshold)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("confidence_threshold must be finite and non-negative")
        for array in (vertices, colors, confidence, keep):
            array.setflags(write=False)
        object.__setattr__(self, "vertices_raw", vertices)
        object.__setattr__(self, "colors_raw", colors)
        object.__setattr__(self, "confidence_raw", confidence)
        object.__setattr__(self, "keep_mask", keep)
        object.__setattr__(self, "confidence_threshold", threshold)

    @property
    def renderable_point_count(self) -> int:
        """Return the number of points surviving candidate-specific filtering."""

        return int(np.count_nonzero(self.keep_mask))

    def view_keep_mask(self, view_index: int) -> np.ndarray:
        """Return one read-only keep mask in processed reconstruction space."""

        if not 0 <= view_index < self.num_views:
            raise IndexError("view_index is outside candidate point-cloud views")
        start = view_index * self.view_height * self.view_width
        end = start + self.view_height * self.view_width
        return self.keep_mask[start:end].reshape(self.view_height, self.view_width)


@dataclass(frozen=True)
class TargetViewPinholeProjection:
    """Projected pixels and visibility masks for one target pinhole camera."""

    pixels_xy: np.ndarray
    depth: np.ndarray
    in_front: np.ndarray
    in_frame: np.ndarray

    def __post_init__(self) -> None:
        """Validate and freeze arrays sharing one source-point cardinality."""

        pixels = np.array(self.pixels_xy, dtype=np.float32, copy=True)
        depth = np.array(self.depth, dtype=np.float32, copy=True)
        in_front = np.array(self.in_front, dtype=bool, copy=True)
        in_frame = np.array(self.in_frame, dtype=bool, copy=True)
        if pixels.ndim != 2 or pixels.shape[1:] != (2,):
            raise ValueError("pixels_xy must have shape [points, 2]")
        expected = (pixels.shape[0],)
        if depth.shape != expected:
            raise ValueError("depth must match projected point count")
        if in_front.shape != expected or in_frame.shape != expected:
            raise ValueError("projection masks must match projected point count")
        if np.any(in_frame & ~in_front):
            raise ValueError("in-frame points must also be in front of the camera")
        for array in (pixels, depth, in_front, in_frame):
            array.setflags(write=False)
        object.__setattr__(self, "pixels_xy", pixels)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "in_front", in_front)
        object.__setattr__(self, "in_frame", in_frame)


def prepare_target_view_candidate_point_cloud(
    reconstruction: TargetViewSceneReconstruction,
    *,
    config: TargetViewCandidateConfig,
) -> TargetViewCandidatePointCloud:
    """Rebuild the Stage7 candidate mask from raw per-pixel model outputs."""

    world_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(
        reconstruction.world_points_conf,
        dtype=np.float32,
    )
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError(
            "reconstruction world_points must have shape [views, height, width, 3]"
        )
    if confidence.ndim == 4 and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]
    if confidence.shape != world_points.shape[:3]:
        raise ValueError("reconstruction confidence must match world-point pixels")
    colors = _image_colors(reconstruction.image_tensor)
    if colors.shape != world_points.shape:
        raise ValueError("reconstruction images must match world-point pixels")
    points_flat = world_points.reshape(-1, 3)
    confidence_flat = confidence.reshape(-1)
    colors_flat = colors.reshape(-1, 3)
    finite = (
        np.isfinite(points_flat).all(axis=1)
        & np.isfinite(confidence_flat)
        & (confidence_flat > 1e-5)
    )
    threshold = (
        float(np.percentile(confidence_flat[finite], config.confidence_percentile))
        if np.any(finite) and config.confidence_percentile > 0.0
        else 0.0
    )
    keep = finite & (confidence_flat >= threshold)
    keep &= colors_flat.sum(axis=1) >= 16
    keep &= ~((colors_flat > 240).all(axis=1))
    return TargetViewCandidatePointCloud(
        vertices_raw=points_flat,
        colors_raw=colors_flat,
        confidence_raw=confidence_flat,
        keep_mask=keep,
        num_views=int(world_points.shape[0]),
        view_height=int(world_points.shape[1]),
        view_width=int(world_points.shape[2]),
        confidence_threshold=threshold,
    )


def near_camera_cone_mask(
    points: np.ndarray,
    camera: TargetViewResolvedCamera,
    *,
    half_angle_degrees: float,
    max_distance: float,
) -> np.ndarray:
    """Return raw points inside the configured forward near-camera cone."""

    point_array = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if not 0.0 <= half_angle_degrees < 90.0:
        raise ValueError("half_angle_degrees must be in [0, 90)")
    if not math.isfinite(max_distance) or max_distance < 0.0:
        raise ValueError("max_distance must be finite and non-negative")
    excluded = np.zeros(point_array.shape[0], dtype=bool)
    if point_array.shape[0] == 0 or max_distance <= 0.0 or half_angle_degrees <= 0.0:
        return excluded
    camera_position = np.asarray(camera.position_world, dtype=np.float32)
    forward = np.asarray(camera.forward_world, dtype=np.float32)
    offsets = point_array - camera_position[None, :]
    depth = offsets @ forward
    radial_offsets = offsets - depth[:, None] * forward[None, :]
    radial_distance = np.linalg.norm(radial_offsets, axis=1)
    cone_radius = depth * math.tan(math.radians(half_angle_degrees))
    return (
        np.isfinite(point_array).all(axis=1)
        & (depth > 0.0)
        & (depth <= max_distance)
        & (radial_distance <= cone_radius)
    )


def project_world_points_pinhole(
    world_points: np.ndarray,
    camera: TargetViewResolvedCamera,
) -> TargetViewPinholeProjection:
    """Project world points with the Stage7 forward/up camera convention."""

    points = np.asarray(world_points, dtype=np.float32).reshape(-1, 3)
    pixels = np.full((points.shape[0], 2), np.nan, dtype=np.float32)
    depth = np.full(points.shape[0], np.nan, dtype=np.float32)
    if points.shape[0] == 0:
        empty = np.zeros(0, dtype=bool)
        return TargetViewPinholeProjection(pixels, depth, empty, empty)
    x_axis, y_axis, z_axis = _camera_axes(camera)
    rotation_columns = np.stack((x_axis, y_axis, z_axis), axis=1)
    camera_points = (
        points - np.asarray(camera.position_world, dtype=np.float32)[None, :]
    ) @ rotation_columns
    depth = camera_points[:, 2].astype(np.float32, copy=False)
    in_front = np.isfinite(camera_points).all(axis=1) & (depth > 1e-4)
    if np.any(in_front):
        intrinsic = np.asarray(camera.intrinsic, dtype=np.float32)
        pixels[in_front, 0] = (
            intrinsic[0, 0] * camera_points[in_front, 0] / depth[in_front]
            + intrinsic[0, 2]
        )
        pixels[in_front, 1] = (
            intrinsic[1, 1] * camera_points[in_front, 1] / depth[in_front]
            + intrinsic[1, 2]
        )
    in_frame = (
        in_front
        & (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < camera.image_width)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < camera.image_height)
    )
    return TargetViewPinholeProjection(pixels, depth, in_front, in_frame)


def _camera_axes(
    camera: TargetViewResolvedCamera,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct right/down/forward axes from forward and world-up hint."""

    z_axis = _normalize(np.asarray(camera.forward_world, dtype=np.float32))
    up_hint = _normalize(np.asarray(camera.up_hint_world, dtype=np.float32))
    if abs(float(np.dot(up_hint, z_axis))) > MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT:
        raise ValueError("camera forward and up vectors are nearly parallel")
    x_axis = _normalize(np.cross(z_axis, up_hint))
    y_axis = _normalize(np.cross(z_axis, x_axis))
    return x_axis, y_axis, z_axis


def _normalize(vector: np.ndarray) -> np.ndarray:
    """Return one finite unit vector."""

    value = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or norm <= 1e-8:
        raise ValueError("cannot normalize a non-finite or zero vector")
    return value / norm


def _image_colors(image_tensor: object) -> np.ndarray:
    """Return one uint8 RGB array aligned with reconstruction point maps."""

    images = as_numpy_array(image_tensor)
    if images.ndim != 4:
        raise ValueError("reconstruction image_tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    if images.shape[-1] != 3:
        raise ValueError("reconstruction image_tensor must contain RGB channels")
    float_images = images.astype(np.float32, copy=False)
    if float_images.size and float(np.nanmax(float_images)) <= 1.5:
        float_images = float_images * 255.0
    return np.clip(float_images, 0.0, 255.0).astype(np.uint8)
