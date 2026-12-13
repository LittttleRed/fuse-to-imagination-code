"""Two-view WorldStereo camera policy validated by the midpoint experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from data.combine_bev.engine.vggt_utils import as_numpy_array
from data.target_view.contracts.config import WORLDSTEREO_IMAGE_SIZE
from data.utils.camera_geometry import estimate_world_y_down


INFORMATION_VOXEL_SIZE_SCENE_RATIO = 0.01
INFORMATION_VOXEL_MATCH_RADIUS = 1.5
MIN_UNIQUE_INFORMATION_RATIO = 0.05
CAMERA_LIFT_BASELINE_RATIO = 0.10
CAMERA_LIFT_SCENE_RATIO = 0.05
CAMERA_DOWNWARD_TILT_DEGREES = 8.0
MAX_CAMERA_DOWNWARD_PITCH_DEGREES = 25.0
AUTO_FRAME_POINT_PERCENTILE = 99.5
AUTO_FRAME_FILL_FRACTION = 0.90
ANGLE_BOUNDARY_ABSOLUTE_TOLERANCE_DEGREES = 1e-6


@dataclass(frozen=True)
class WorldStereoBevShortcutConfig:
    """Fixed production policy for routing and framing two-source-image records."""

    source_angle_threshold_degrees: float = 60.0
    horizontal_fov_degrees: float = 90.0
    max_horizontal_fov_degrees: float = 120.0
    confidence_percentile: float = 5.0
    max_scene_points: int = 800_000
    trajectory_frames: int = 21
    render_size: tuple[int, int] = WORLDSTEREO_IMAGE_SIZE
    point_radius: int = 1
    near_cone_half_angle_degrees: float = 65.0
    near_cone_scene_scale_ratio: float = 0.20

    def __post_init__(self) -> None:
        """Validate the approved WorldStereo shortcut policy."""

        for value, name in (
            (self.source_angle_threshold_degrees, "source_angle_threshold_degrees"),
            (self.horizontal_fov_degrees, "horizontal_fov_degrees"),
            (self.max_horizontal_fov_degrees, "max_horizontal_fov_degrees"),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number")
            if not 0.0 < float(value) < 180.0:
                raise ValueError(f"{name} must be between 0 and 180 degrees")
        if self.max_horizontal_fov_degrees < self.horizontal_fov_degrees:
            raise ValueError("maximum horizontal FOV must not be smaller than base FOV")
        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be in [0, 100]")
        if type(self.max_scene_points) is not int or self.max_scene_points <= 0:
            raise ValueError("max_scene_points must be positive")
        if self.trajectory_frames != 21:
            raise ValueError("WorldStereo requires exactly 21 trajectory frames")
        if self.render_size != WORLDSTEREO_IMAGE_SIZE:
            raise ValueError(
                "WorldStereo render size must remain fixed at "
                f"{WORLDSTEREO_IMAGE_SIZE[0]}x{WORLDSTEREO_IMAGE_SIZE[1]}"
            )
        if type(self.point_radius) is not int or not 0 <= self.point_radius <= 4:
            raise ValueError("point_radius must be an integer in [0, 4]")
        if not 0.0 < self.near_cone_half_angle_degrees < 180.0:
            raise ValueError("near_cone_half_angle_degrees must be between 0 and 180")
        if self.near_cone_scene_scale_ratio < 0.0:
            raise ValueError("near_cone_scene_scale_ratio must not be negative")

    def to_dict(self) -> dict[str, object]:
        """Return the complete routing and camera contract."""

        return {
            "eligible_source_image_count": 2,
            "source_angle_threshold_degrees": self.source_angle_threshold_degrees,
            "source_angle_comparison": "strictly_less_than",
            "fallback": "seedream",
            "camera_policy": "information_weighted_bev",
            "horizontal_fov_degrees": self.horizontal_fov_degrees,
            "max_horizontal_fov_degrees": self.max_horizontal_fov_degrees,
            "confidence_percentile": self.confidence_percentile,
            "max_scene_points": self.max_scene_points,
            "trajectory_frames": self.trajectory_frames,
            "render_size": list(self.render_size),
            "point_radius": self.point_radius,
            "near_cone_half_angle_degrees": self.near_cone_half_angle_degrees,
            "near_cone_scene_scale_ratio": self.near_cone_scene_scale_ratio,
        }


@dataclass(frozen=True)
class WorldStereoBevCamera:
    """One information-weighted target camera in the VGGT world frame."""

    position: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    horizontal_fov_degrees: float
    diagnostics: Mapping[str, object] = field(default_factory=dict)


def source_forward_angle_degrees(extrinsic: object) -> float:
    """Return the unsigned angle between two source-camera forward axes."""

    poses, _ = _camera_poses(extrinsic)
    return _angle_degrees(poses[0, :3, 2], poses[1, :3, 2])


def is_worldstereo_angle_eligible(
    angle_degrees: float,
    *,
    threshold_degrees: float = 60.0,
) -> bool:
    """Apply the strict angle boundary without floating-point leakage at equality."""

    for value, name in (
        (angle_degrees, "angle_degrees"),
        (threshold_degrees, "threshold_degrees"),
    ):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    return float(angle_degrees) < (
        float(threshold_degrees) - ANGLE_BOUNDARY_ABSOLUTE_TOLERANCE_DEGREES
    )


def build_information_weighted_bev_camera(
    reconstruction: object,
    *,
    config: WorldStereoBevShortcutConfig,
) -> tuple[WorldStereoBevCamera, dict[str, object]]:
    """Build the tested two-view camera with fixed-position dynamic FOV."""

    poses, centers = _camera_poses(getattr(reconstruction, "extrinsic"))
    points_by_view = _valid_scene_points_by_view(
        reconstruction,
        confidence_percentile=config.confidence_percentile,
    )
    points = np.concatenate(points_by_view, axis=0)
    scene_scale = _scene_scale(points)
    second_weight, information = _information_weight(
        points_by_view,
        scene_scale=scene_scale,
    )
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    weighted_rotation = Slerp([0.0, 1.0], rotations)([second_weight]).as_matrix()[0]
    weighted_position = (1.0 - second_weight) * centers[0] + second_weight * centers[1]
    world_y_down, gravity = estimate_world_y_down(
        poses[:, :3, 0],
        poses[:, :3, 1],
    )
    baseline = float(np.linalg.norm(centers[1] - centers[0]))
    lift = min(
        CAMERA_LIFT_BASELINE_RATIO * baseline,
        CAMERA_LIFT_SCENE_RATIO * scene_scale,
    )
    position = weighted_position - lift * world_y_down
    forward, tilt = _tilt_forward_toward_world_down(
        weighted_rotation[:, 2],
        world_y_down,
    )
    world_up = -world_y_down
    projected_up = world_up - float(np.dot(world_up, forward)) * forward
    fallback_up = -weighted_rotation[:, 1]
    fallback_up -= float(np.dot(fallback_up, forward)) * forward
    up = _normalize(projected_up, fallback=fallback_up)
    diagnostics: dict[str, object] = {
        "policy": "information_weighted_bev",
        "position_policy": "unique_information_weighted_camera_chord_with_lift",
        "orientation_policy": "weighted_slerp_with_bounded_world_down_pitch",
        "source_forward_angle_degrees": source_forward_angle_degrees(
            getattr(reconstruction, "extrinsic")
        ),
        "source_baseline": baseline,
        "source_baseline_scene_scale_ratio": baseline / scene_scale,
        "scene_scale": scene_scale,
        "valid_point_count": int(points.shape[0]),
        "valid_point_counts_by_source": [int(view.shape[0]) for view in points_by_view],
        "information_weighting": information,
        "source_2_weight": second_weight,
        "pre_lift_position_xyz": weighted_position.tolist(),
        "world_y_down_xyz": world_y_down.tolist(),
        "gravity_estimation": gravity,
        "camera_lift_world": lift,
        "camera_lift_baseline_ratio": CAMERA_LIFT_BASELINE_RATIO,
        "camera_lift_scene_ratio": CAMERA_LIFT_SCENE_RATIO,
        "downward_tilt": tilt,
        "configured_downward_tilt_degrees": CAMERA_DOWNWARD_TILT_DEGREES,
        "maximum_downward_pitch_degrees": MAX_CAMERA_DOWNWARD_PITCH_DEGREES,
    }
    camera = WorldStereoBevCamera(
        position=position,
        forward=forward,
        up=up,
        horizontal_fov_degrees=config.horizontal_fov_degrees,
        diagnostics=diagnostics,
    )
    framed = _frame_union_points_with_dynamic_fov(
        camera,
        points,
        scene_scale=scene_scale,
        image_size=config.render_size,
        max_horizontal_fov_degrees=config.max_horizontal_fov_degrees,
    )
    return framed, dict(framed.diagnostics)


def worldstereo_camera_payload(
    camera: WorldStereoBevCamera,
    *,
    image_size: tuple[int, int],
) -> dict[str, object]:
    """Build the resolved-camera contract consumed by the scene adapter."""

    width, height = image_size
    focal = 0.5 * width / math.tan(math.radians(camera.horizontal_fov_degrees) / 2.0)
    return {
        "schema_version": "combine_bev/worldstereo_camera/v1",
        "policy": "information-weighted-bev",
        "fov_degrees": camera.horizontal_fov_degrees,
        "render_image_size": [width, height],
        "intrinsic": [
            [focal, 0.0, (width - 1.0) / 2.0],
            [0.0, focal, (height - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        "world_pose": {
            "position_xyz": camera.position.tolist(),
            "forward_xyz": camera.forward.tolist(),
            "up_hint_xyz": camera.up.tolist(),
        },
        "diagnostics": dict(camera.diagnostics),
    }


def homogeneous_extrinsics(extrinsic: object) -> np.ndarray:
    """Normalize two VGGT world-to-camera matrices to homogeneous form."""

    matrices = as_numpy_array(extrinsic, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[0] != 2:
        raise ValueError("WorldStereo shortcut requires exactly two extrinsics")
    if matrices.shape[1:] == (4, 4):
        return matrices
    if matrices.shape[1:] == (3, 4):
        homogeneous = np.repeat(
            np.eye(4, dtype=np.float64)[None],
            matrices.shape[0],
            axis=0,
        )
        homogeneous[:, :3, :4] = matrices
        return homogeneous
    raise ValueError("extrinsics must have shape [2, 4, 4] or [2, 3, 4]")


def _camera_poses(extrinsic: object) -> tuple[np.ndarray, np.ndarray]:
    """Return camera-to-world poses and centers for exactly two views."""

    poses = np.linalg.inv(homogeneous_extrinsics(extrinsic))
    return poses, poses[:, :3, 3]


def _valid_scene_points_by_view(
    reconstruction: object,
    *,
    confidence_percentile: float,
    max_candidates_per_view: int = 150_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Select valid points per view using the midpoint experiment policy."""

    points = as_numpy_array(getattr(reconstruction, "world_points"), dtype=np.float64)
    confidence = as_numpy_array(getattr(reconstruction, "world_points_conf"))
    images = as_numpy_array(getattr(reconstruction, "image_tensor"))
    if points.ndim != 4 or points.shape[0] != 2 or points.shape[-1] != 3:
        raise ValueError("VGGT world points must have shape [2, H, W, 3]")
    if confidence.shape == (*points.shape[:-1], 1):
        confidence = confidence[..., 0]
    if confidence.shape != points.shape[:-1]:
        raise ValueError("VGGT confidence must align with world-point pixels")
    if images.ndim != 4:
        raise ValueError("VGGT image tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    if images.shape != points.shape:
        raise ValueError("VGGT image tensor must align with world-point pixels")
    colors = np.clip(images * 255.0, 0.0, 255.0).astype(np.uint8)
    finite = np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
    finite &= confidence > 1e-6
    if not np.any(finite):
        raise ValueError("VGGT produced no finite scene points")
    threshold = float(np.percentile(confidence[finite], confidence_percentile))
    keep = finite & (confidence >= threshold)
    keep &= colors.sum(axis=-1) >= 16
    keep &= ~np.all(colors > 240, axis=-1)
    selected_views: list[np.ndarray] = []
    for view_index in range(2):
        selected = points[view_index][keep[view_index]]
        if selected.shape[0] > max_candidates_per_view:
            indices = np.linspace(
                0,
                selected.shape[0] - 1,
                max_candidates_per_view,
                dtype=np.int64,
            )
            selected = selected[indices]
        selected_views.append(selected)
    if sum(view.shape[0] for view in selected_views) < 128:
        raise ValueError("too few valid VGGT scene points")
    return selected_views[0], selected_views[1]


def _scene_scale(points: np.ndarray) -> float:
    """Return the robust P5-P95 point-cloud diagonal."""

    lower = np.percentile(points, 5.0, axis=0)
    upper = np.percentile(points, 95.0, axis=0)
    return max(float(np.linalg.norm(upper - lower)), 1e-6)


def _voxel_representatives(
    points: np.ndarray,
    *,
    origin: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    """Return one deterministic representative per occupied world voxel."""

    if points.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    keys = np.floor((points - origin[None]) / voxel_size).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(indices)]


def _information_weight(
    points_by_view: tuple[np.ndarray, np.ndarray],
    *,
    scene_scale: float,
) -> tuple[float, dict[str, object]]:
    """Weight camera two by its directional unique voxel contribution."""

    first, second = points_by_view
    union = np.concatenate((first, second), axis=0)
    voxel_size = max(scene_scale * INFORMATION_VOXEL_SIZE_SCENE_RATIO, 1e-6)
    origin = np.min(union, axis=0)
    first_voxels = _voxel_representatives(
        first,
        origin=origin,
        voxel_size=voxel_size,
    )
    second_voxels = _voxel_representatives(
        second,
        origin=origin,
        voxel_size=voxel_size,
    )
    if first_voxels.shape[0] == 0 or second_voxels.shape[0] == 0:
        return 0.5, {
            "status": "equal_weight_fallback",
            "reason": "one_source_has_no_valid_voxels",
            "source_voxel_counts": [
                int(first_voxels.shape[0]),
                int(second_voxels.shape[0]),
            ],
            "source_weights": [0.5, 0.5],
        }
    match_radius = voxel_size * INFORMATION_VOXEL_MATCH_RADIUS
    first_distances, _ = cKDTree(second_voxels).query(first_voxels, k=1)
    second_distances, _ = cKDTree(first_voxels).query(second_voxels, k=1)
    shared_first = int(np.count_nonzero(first_distances <= match_radius))
    shared_second = int(np.count_nonzero(second_distances <= match_radius))
    unique_first = int(first_voxels.shape[0] - shared_first)
    unique_second = int(second_voxels.shape[0] - shared_second)
    unique_total = unique_first + unique_second
    shared_estimate = 0.5 * (shared_first + shared_second)
    union_estimate = max(
        float(first_voxels.shape[0] + second_voxels.shape[0]) - shared_estimate,
        1.0,
    )
    unique_ratio = float(unique_total / union_estimate)
    equal_fallback = unique_total == 0 or unique_ratio < MIN_UNIQUE_INFORMATION_RATIO
    second_weight = 0.5 if equal_fallback else float(unique_second / unique_total)
    return second_weight, {
        "status": "equal_weight_fallback" if equal_fallback else "weighted",
        "reason": (
            "total_unique_information_below_threshold"
            if equal_fallback
            else "directional_unique_voxel_contribution"
        ),
        "voxel_size_scene_ratio": INFORMATION_VOXEL_SIZE_SCENE_RATIO,
        "voxel_size_world": voxel_size,
        "voxel_match_radius_multiplier": INFORMATION_VOXEL_MATCH_RADIUS,
        "voxel_match_radius_world": match_radius,
        "minimum_unique_information_ratio": MIN_UNIQUE_INFORMATION_RATIO,
        "source_voxel_counts": [
            int(first_voxels.shape[0]),
            int(second_voxels.shape[0]),
        ],
        "directional_coverage_ratios": [
            float(shared_first / first_voxels.shape[0]),
            float(shared_second / second_voxels.shape[0]),
        ],
        "unique_voxel_counts": [unique_first, unique_second],
        "unique_information_ratio": unique_ratio,
        "source_weights": [1.0 - second_weight, second_weight],
    }


def _tilt_forward_toward_world_down(
    forward: np.ndarray,
    world_y_down: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply one bounded downward pitch while preserving horizontal direction."""

    normalized_forward = _normalize(forward)
    normalized_down = _normalize(world_y_down)
    down_component = float(
        np.clip(np.dot(normalized_forward, normalized_down), -1.0, 1.0)
    )
    pitch_before = math.degrees(math.asin(down_component))
    pitch_after = min(
        pitch_before + CAMERA_DOWNWARD_TILT_DEGREES,
        MAX_CAMERA_DOWNWARD_PITCH_DEGREES,
    )
    horizontal = normalized_forward - down_component * normalized_down
    horizontal_norm = float(np.linalg.norm(horizontal))
    if horizontal_norm <= 1e-8 or pitch_after <= pitch_before:
        return normalized_forward, {
            "pitch_before_degrees": pitch_before,
            "pitch_after_degrees": pitch_before,
            "pitch_delta_degrees": 0.0,
        }
    horizontal /= horizontal_norm
    pitch_radians = math.radians(pitch_after)
    tilted = (
        math.cos(pitch_radians) * horizontal + math.sin(pitch_radians) * normalized_down
    )
    return _normalize(tilted), {
        "pitch_before_degrees": pitch_before,
        "pitch_after_degrees": pitch_after,
        "pitch_delta_degrees": pitch_after - pitch_before,
    }


def _frame_union_points_with_dynamic_fov(
    camera: WorldStereoBevCamera,
    points: np.ndarray,
    *,
    scene_scale: float,
    image_size: tuple[int, int],
    max_horizontal_fov_degrees: float,
) -> WorldStereoBevCamera:
    """Expand FOV at a fixed camera position to frame the robust point envelope."""

    width, height = image_size
    forward = _normalize(camera.forward)
    right = _normalize(np.cross(forward, camera.up))
    up = _normalize(np.cross(right, forward))
    offsets = points - camera.position[None]
    horizontal = offsets @ right
    vertical = offsets @ up
    depth = offsets @ forward
    front = depth > max(scene_scale * 0.01, 1e-6)
    if np.any(front):
        front_depth = depth[front]
        horizontal_requirement = np.abs(horizontal[front]) / (
            front_depth * AUTO_FRAME_FILL_FRACTION
        )
        vertical_requirement = (
            np.abs(vertical[front])
            * width
            / (front_depth * height * AUTO_FRAME_FILL_FRACTION)
        )
        required_tangent = float(
            np.percentile(
                np.maximum(horizontal_requirement, vertical_requirement),
                AUTO_FRAME_POINT_PERCENTILE,
            )
        )
        required_fov = math.degrees(2.0 * math.atan(required_tangent))
    else:
        required_fov = 180.0
    effective_fov = min(
        max(camera.horizontal_fov_degrees, required_fov),
        max_horizontal_fov_degrees,
    )
    horizontal_tangent = math.tan(math.radians(effective_fov) / 2.0)
    vertical_tangent = horizontal_tangent * height / width
    inside = depth > 0.0
    inside &= np.abs(horizontal) <= depth * horizontal_tangent
    inside &= np.abs(vertical) <= depth * vertical_tangent
    diagnostics = {
        **dict(camera.diagnostics),
        "auto_frame_policy": "dynamic_horizontal_fov_v1",
        "auto_frame_point_percentile": AUTO_FRAME_POINT_PERCENTILE,
        "auto_frame_fill_fraction": AUTO_FRAME_FILL_FRACTION,
        "auto_frame_base_horizontal_fov_degrees": camera.horizontal_fov_degrees,
        "auto_frame_required_horizontal_fov_degrees": required_fov,
        "auto_frame_effective_horizontal_fov_degrees": effective_fov,
        "auto_frame_max_horizontal_fov_degrees": max_horizontal_fov_degrees,
        "auto_frame_fov_clamped": required_fov > max_horizontal_fov_degrees,
        "auto_frame_position_changed": False,
        "auto_frame_front_point_ratio": float(np.mean(front)),
        "auto_frame_full_fov_coverage_ratio": float(np.mean(inside)),
    }
    return WorldStereoBevCamera(
        position=camera.position,
        forward=forward,
        up=up,
        horizontal_fov_degrees=effective_fov,
        diagnostics=diagnostics,
    )


def _normalize(vector: object, fallback: object | None = None) -> np.ndarray:
    """Normalize one finite three-vector with an optional fallback."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if math.isfinite(norm) and norm > 1e-9:
        return value / norm
    if fallback is None:
        raise ValueError("cannot normalize a degenerate vector")
    return _normalize(fallback)


def _angle_degrees(left: object, right: object) -> float:
    """Return the unsigned angle between two vectors."""

    cosine = float(np.clip(np.dot(_normalize(left), _normalize(right)), -1.0, 1.0))
    return math.degrees(math.acos(cosine))
