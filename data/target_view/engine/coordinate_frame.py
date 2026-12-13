"""Canonical planner coordinate frame derived from Stage 7 geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from data.target_view.contracts.evidence import (
    TargetViewCoordinateFrame,
    TargetViewPlannerBounds,
    Vector3,
)
from data.utils.camera_geometry import estimate_world_y_down


@dataclass(frozen=True)
class SourceCameraGeometry:
    """World-space source camera geometry used to construct planner evidence."""

    source_image_id: str
    source_view_index: int
    center: Vector3
    forward: Vector3
    x_right: Vector3
    y_down: Vector3
    intrinsic: tuple[Vector3, Vector3, Vector3]
    world_confidence_mean: float
    world_confidence_p95: float


def build_target_view_coordinate_frame(
    *,
    scene_points: np.ndarray,
    source_cameras: Sequence[SourceCameraGeometry],
    scene_scale: float,
    reconstruction_id: str,
) -> TargetViewCoordinateFrame:
    """Build the robust Stage 7 y-down/PCA right-handed planner frame."""

    points = _scene_points(scene_points)
    if not source_cameras:
        raise ValueError("target-view coordinate frame requires source cameras")
    if not math.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("scene_scale must be finite and positive")

    y_axis, gravity_estimation = _camera_x_orthogonal_y_down(source_cameras)
    camera_centers = np.asarray(
        [camera.center for camera in source_cameras],
        dtype=np.float64,
    )
    camera_heights = camera_centers @ y_axis
    horizontal_centers = camera_centers - camera_heights[:, None] * y_axis[None, :]
    horizontal_origin = _geometric_median(horizontal_centers)
    origin = horizontal_origin + float(np.median(camera_heights)) * y_axis

    sample = points
    if sample.shape[0] > 200_000:
        indices = np.linspace(0, sample.shape[0] - 1, 200_000).astype(np.int64)
        sample = sample[indices]
    horizontal = sample - (sample @ y_axis)[:, None] * y_axis[None, :]
    robust_center = np.median(horizontal, axis=0)
    centered = horizontal - robust_center[None, :]
    radius = np.linalg.norm(centered, axis=1)
    if radius.size:
        centered = centered[radius <= np.percentile(radius, 98.0)]
    covariance = centered.T @ centered / max(centered.shape[0], 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    z_axis = _horizontal_direction(
        eigenvectors[:, order[0]],
        y_axis=y_axis,
        source_cameras=source_cameras,
    )
    forward_reference = _horizontal_forward_reference(source_cameras, y_axis)
    if float(np.dot(z_axis, forward_reference)) < 0.0:
        z_axis = -z_axis
    x_axis = _normalize(
        np.cross(y_axis, z_axis),
        _orthogonal_fallback(y_axis),
    )
    z_axis = _normalize(np.cross(x_axis, y_axis), z_axis)

    return TargetViewCoordinateFrame(
        frame_id=f"target-frame-{reconstruction_id[-16:]}",
        reconstruction_id=reconstruction_id,
        origin_world=_vector_tuple(origin),
        x_axis_world=_vector_tuple(x_axis),
        y_down_axis_world=_vector_tuple(y_axis),
        z_axis_world=_vector_tuple(z_axis),
        scene_scale=float(scene_scale),
        gravity_estimation=gravity_estimation,
        pca_eigenvalues_descending=_vector_tuple(eigenvalues),
    )


def world_to_planner_position(
    world_position: Sequence[float],
    frame: TargetViewCoordinateFrame,
) -> Vector3:
    """Transform a world position into scene-scale-normalized planner space."""

    world = _vector_array(world_position, "world_position")
    origin = np.asarray(frame.origin_world, dtype=np.float64)
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    return _vector_tuple((world - origin) @ basis / frame.scene_scale)


def planner_to_world_position(
    planner_position: Sequence[float],
    frame: TargetViewCoordinateFrame,
) -> Vector3:
    """Transform a normalized planner position into reconstruction world space."""

    planner = _vector_array(planner_position, "planner_position")
    origin = np.asarray(frame.origin_world, dtype=np.float64)
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    return _vector_tuple(origin + frame.scene_scale * (basis @ planner))


def world_to_planner_direction(
    world_direction: Sequence[float],
    frame: TargetViewCoordinateFrame,
) -> Vector3:
    """Rotate a world direction into planner space without applying scale."""

    world = _vector_array(world_direction, "world_direction")
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    return _vector_tuple(_normalize(world @ basis, np.array([0.0, 0.0, 1.0])))


def planner_to_world_direction(
    planner_direction: Sequence[float],
    frame: TargetViewCoordinateFrame,
) -> Vector3:
    """Rotate a planner direction back into world space without applying scale."""

    planner = _vector_array(planner_direction, "planner_direction")
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    return _vector_tuple(_normalize(basis @ planner, frame.z_axis_world))


def planner_bounds(
    scene_points: np.ndarray,
    frame: TargetViewCoordinateFrame,
) -> TargetViewPlannerBounds:
    """Compute Stage 7 P1/P99 bounds from filtered scene points."""

    points = _scene_points(scene_points)
    origin = np.asarray(frame.origin_world, dtype=np.float64)
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    local = (points - origin[None, :]) @ basis / frame.scene_scale
    return TargetViewPlannerBounds(
        coordinate_frame_id=frame.frame_id,
        minimum=_vector_tuple(np.percentile(local, 1.0, axis=0)),
        maximum=_vector_tuple(np.percentile(local, 99.0, axis=0)),
    )


def _camera_x_orthogonal_y_down(
    source_cameras: Sequence[SourceCameraGeometry],
) -> tuple[np.ndarray, Mapping[str, object]]:
    """Estimate world-down as a robust common orthogonal of camera x axes."""

    return estimate_world_y_down(
        [camera.x_right for camera in source_cameras],
        [camera.y_down for camera in source_cameras],
        confidence=[camera.world_confidence_mean for camera in source_cameras],
    )


def _horizontal_direction(
    candidate: np.ndarray,
    *,
    y_axis: np.ndarray,
    source_cameras: Sequence[SourceCameraGeometry],
) -> np.ndarray:
    """Project PCA direction horizontally with deterministic camera fallback."""

    horizontal = candidate - float(np.dot(candidate, y_axis)) * y_axis
    fallback = _horizontal_forward_reference(source_cameras, y_axis)
    return _normalize(horizontal, fallback)


def _horizontal_forward_reference(
    source_cameras: Sequence[SourceCameraGeometry],
    y_axis: np.ndarray,
) -> np.ndarray:
    """Return aggregate horizontal camera forward with stable fallbacks."""

    forwards = np.asarray(
        [camera.forward for camera in source_cameras], dtype=np.float64
    )
    reference = np.sum(forwards, axis=0)
    reference -= float(np.dot(reference, y_axis)) * y_axis
    if float(np.linalg.norm(reference)) <= 1e-8:
        reference = forwards[0] - float(np.dot(forwards[0], y_axis)) * y_axis
    return _normalize(reference, _orthogonal_fallback(y_axis))


def _orthogonal_fallback(axis: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector orthogonal to one axis."""

    candidates = np.eye(3, dtype=np.float64)
    reference = candidates[int(np.argmin(np.abs(candidates @ axis)))]
    return _normalize(reference - float(np.dot(reference, axis)) * axis, candidates[0])


def _geometric_median(points: np.ndarray, *, max_iterations: int = 128) -> np.ndarray:
    """Return the Weiszfeld geometric median for source-camera centers."""

    estimate = np.median(points, axis=0).astype(np.float64, copy=False)
    for _ in range(max_iterations):
        offsets = points - estimate[None, :]
        distances = np.linalg.norm(offsets, axis=1)
        coincident = distances <= 1e-10
        if np.any(coincident):
            return points[np.flatnonzero(coincident)[0]].astype(np.float64, copy=False)
        weights = 1.0 / np.maximum(distances, 1e-10)
        updated = np.sum(points * weights[:, None], axis=0) / np.sum(weights)
        if float(np.linalg.norm(updated - estimate)) <= 1e-7:
            return updated
        estimate = updated
    return estimate


def _scene_points(value: np.ndarray) -> np.ndarray:
    """Validate one non-empty finite Nx3 scene array."""

    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("scene_points must have shape [points, 3]")
    if points.shape[0] == 0:
        raise ValueError("scene_points must not be empty")
    if not np.isfinite(points).all():
        raise ValueError("scene_points must be finite")
    return points


def _vector_array(value: Sequence[float], name: str) -> np.ndarray:
    """Return one finite NumPy three-vector."""

    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite three-vector")
    return vector


def _normalize(vector: object, fallback: object) -> np.ndarray:
    """Normalize one vector or a validated nonzero fallback."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm > 1e-8:
        return value / norm
    fallback_value = np.asarray(fallback, dtype=np.float64).reshape(3)
    fallback_norm = float(np.linalg.norm(fallback_value))
    if fallback_norm <= 1e-8:
        raise ValueError("normalization fallback must be nonzero")
    return fallback_value / fallback_norm


def _vector_tuple(value: object) -> Vector3:
    """Convert one finite array-like vector into a plain tuple."""

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("vector must contain three finite values")
    return float(vector[0]), float(vector[1]), float(vector[2])
