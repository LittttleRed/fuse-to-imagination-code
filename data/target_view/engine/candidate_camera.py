"""Resolve and compare target camera poses in the frozen scene frame."""

from __future__ import annotations

import math

import numpy as np

from data.target_view.contracts.candidate import TargetViewResolvedCamera
from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.contracts.evidence import TargetViewSceneEvidence
from data.target_view.contracts.planner import SelectTargetViewCameraPose


def resolve_target_view_camera(
    action: SelectTargetViewCameraPose,
    scene_evidence: TargetViewSceneEvidence,
    *,
    candidate_id: str,
    config: TargetViewCandidateConfig,
) -> TargetViewResolvedCamera:
    """Convert one normalized planner pose to a fixed target pinhole camera."""

    if not isinstance(action, SelectTargetViewCameraPose):
        raise TypeError("action must be SelectTargetViewCameraPose")
    if not isinstance(config, TargetViewCandidateConfig):
        raise TypeError("config must be TargetViewCandidateConfig")
    frame = scene_evidence.coordinate_frame
    if action.pose.coordinate_frame_id != frame.frame_id:
        raise ValueError("candidate pose must use the frozen planner frame")
    origin = np.asarray(frame.origin_world, dtype=np.float64)
    basis = np.asarray(frame.basis_columns_world, dtype=np.float64)
    planner_position = np.asarray(action.pose.position, dtype=np.float64)
    planner_forward = np.asarray(action.pose.forward, dtype=np.float64)
    position_world = origin + basis @ (planner_position * frame.scene_scale)
    forward_world = _normalize(basis @ planner_forward)
    world_y_down = _normalize(basis[:, 1])
    focal = config.image_width / (
        2.0 * math.tan(math.radians(config.fov_degrees) * 0.5)
    )
    intrinsic = (
        (focal, 0.0, (config.image_width - 1) * 0.5),
        (0.0, focal, (config.image_height - 1) * 0.5),
        (0.0, 0.0, 1.0),
    )
    return TargetViewResolvedCamera(
        candidate_id=candidate_id,
        reconstruction_id=scene_evidence.reconstruction_id,
        coordinate_frame_id=frame.frame_id,
        planner_pose=action.pose,
        position_world=_vector_tuple(position_world),
        forward_world=_vector_tuple(forward_world),
        up_hint_world=_vector_tuple(-world_y_down),
        intrinsic=intrinsic,
        image_width=config.image_width,
        image_height=config.image_height,
        fov_degrees=config.fov_degrees,
    )


def target_view_pose_distance(
    left: TargetViewResolvedCamera,
    right: TargetViewResolvedCamera,
    *,
    scene_scale: float,
) -> tuple[float, float]:
    """Return normalized position distance and forward angular error."""

    if left.reconstruction_id != right.reconstruction_id:
        raise ValueError("candidate cameras must share one reconstruction")
    if left.coordinate_frame_id != right.coordinate_frame_id:
        raise ValueError("candidate cameras must share one planner frame")
    if not math.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("scene_scale must be finite and positive")
    position_distance = float(
        np.linalg.norm(
            np.asarray(left.position_world) - np.asarray(right.position_world)
        )
        / scene_scale
    )
    forward_dot = float(
        np.clip(
            np.dot(
                np.asarray(left.forward_world),
                np.asarray(right.forward_world),
            ),
            -1.0,
            1.0,
        )
    )
    return position_distance, math.degrees(math.acos(forward_dot))


def is_near_duplicate_target_view_pose(
    candidate: TargetViewResolvedCamera,
    prior_candidates: tuple[TargetViewResolvedCamera, ...],
    *,
    scene_scale: float,
    config: TargetViewCandidateConfig,
) -> bool:
    """Reject a pose only when both configured position and angle are near."""

    for previous in prior_candidates:
        position_distance, forward_error = target_view_pose_distance(
            candidate,
            previous,
            scene_scale=scene_scale,
        )
        if (
            position_distance <= config.duplicate_position_tolerance_scene_ratio
            and forward_error <= config.duplicate_forward_tolerance_degrees
        ):
            return True
    return False


def _normalize(vector: np.ndarray) -> np.ndarray:
    """Return one finite normalized vector."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or norm <= 1e-8:
        raise ValueError("camera direction must be finite and nonzero")
    return value / norm


def _vector_tuple(vector: np.ndarray) -> tuple[float, float, float]:
    """Return one NumPy three-vector as primitive floats."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    if not np.isfinite(value).all():
        raise ValueError("camera vector must be finite")
    return float(value[0]), float(value[1]), float(value[2])
