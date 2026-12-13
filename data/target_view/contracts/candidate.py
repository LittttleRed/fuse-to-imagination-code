"""Portable contracts for resolved target-view camera candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from data.target_view.contracts.evidence import Matrix3, Vector3
from data.target_view.contracts.planner import (
    MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT,
    TargetViewCameraPose,
)
from data.utils.path import validate_path_segment


TargetViewPrecheckStatus = Literal["passed", "failed"]
TargetViewObjectVisibilityStatus = Literal[
    "behind_camera",
    "outside_view",
    "no_rendered_depth_support",
    "occluded_by_scene",
    "visible",
    "visible_via_object_proxy",
]


@dataclass(frozen=True)
class TargetViewResolvedCamera:
    """One planner pose resolved into the frozen reconstruction world frame."""

    candidate_id: str
    reconstruction_id: str
    coordinate_frame_id: str
    planner_pose: TargetViewCameraPose
    position_world: Vector3
    forward_world: Vector3
    up_hint_world: Vector3
    intrinsic: Matrix3
    image_width: int
    image_height: int
    fov_degrees: float

    def __post_init__(self) -> None:
        """Validate identities, camera vectors, dimensions, and exact intrinsic."""

        validate_path_segment(self.candidate_id, "candidate_id")
        validate_path_segment(self.reconstruction_id, "reconstruction_id")
        validate_path_segment(self.coordinate_frame_id, "coordinate_frame_id")
        if not isinstance(self.planner_pose, TargetViewCameraPose):
            raise TypeError("planner_pose must be TargetViewCameraPose")
        if self.planner_pose.coordinate_frame_id != self.coordinate_frame_id:
            raise ValueError("planner pose must use the resolved coordinate frame")
        position = _vector3(self.position_world, "position_world", require_unit=False)
        forward = _vector3(self.forward_world, "forward_world", require_unit=True)
        up_hint = _vector3(self.up_hint_world, "up_hint_world", require_unit=True)
        forward_up_dot = abs(sum(a * b for a, b in zip(forward, up_hint, strict=True)))
        if forward_up_dot > MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT:
            raise ValueError(
                "forward_world and up_hint_world are nearly parallel; absolute "
                "normalized dot product must be <= "
                f"{MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT}"
            )
        if type(self.image_width) is not int or self.image_width <= 0:
            raise ValueError("image_width must be a positive integer")
        if type(self.image_height) is not int or self.image_height <= 0:
            raise ValueError("image_height must be a positive integer")
        fov = _finite_float(self.fov_degrees, "fov_degrees")
        if not 0.0 < fov < 180.0:
            raise ValueError("fov_degrees must be in (0, 180)")
        intrinsic = _matrix3(self.intrinsic)
        expected_focal = self.image_width / (2.0 * math.tan(math.radians(fov) * 0.5))
        expected = (
            (expected_focal, 0.0, (self.image_width - 1) * 0.5),
            (0.0, expected_focal, (self.image_height - 1) * 0.5),
            (0.0, 0.0, 1.0),
        )
        if any(
            not math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-6)
            for actual_row, target_row in zip(intrinsic, expected, strict=True)
            for actual, target in zip(actual_row, target_row, strict=True)
        ):
            raise ValueError("intrinsic must match image size and horizontal FOV")
        object.__setattr__(self, "position_world", position)
        object.__setattr__(self, "forward_world", forward)
        object.__setattr__(self, "up_hint_world", up_hint)
        object.__setattr__(self, "intrinsic", intrinsic)
        object.__setattr__(self, "fov_degrees", fov)

    @property
    def image_size(self) -> tuple[int, int]:
        """Return target render dimensions as width and height."""

        return self.image_width, self.image_height

    def to_dict(self) -> dict[str, object]:
        """Return the portable target pinhole camera contract."""

        return {
            "schema_version": "target_view/resolved_camera/v1",
            "candidate_id": self.candidate_id,
            "reconstruction_id": self.reconstruction_id,
            "planner_coordinate_frame_id": self.coordinate_frame_id,
            "base_type": "planner_coordinate_pose",
            "planner_pose": self.planner_pose.to_dict(),
            "world_pose": {
                "position_xyz": list(self.position_world),
                "forward_xyz": list(self.forward_world),
                "up_hint_xyz": list(self.up_hint_world),
            },
            "fov": "wide",
            "fov_degrees": self.fov_degrees,
            "render_image_size": [self.image_width, self.image_height],
            "intrinsic": [list(row) for row in self.intrinsic],
        }


@dataclass(frozen=True)
class TargetViewCandidatePrecheck:
    """Strict blank-region precheck for one cleaned candidate guide."""

    candidate_id: str
    status: TargetViewPrecheckStatus
    reason: str
    blank_region_ratio: float
    blank_region_threshold: float
    white_threshold: int

    def __post_init__(self) -> None:
        """Validate status, finite metrics, and strict threshold semantics."""

        validate_path_segment(self.candidate_id, "candidate_id")
        if self.status not in {"passed", "failed"}:
            raise ValueError(f"unsupported precheck status: {self.status}")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("precheck reason must be a non-empty string")
        ratio = _probability(self.blank_region_ratio, "blank_region_ratio")
        threshold = _probability(
            self.blank_region_threshold,
            "blank_region_threshold",
        )
        if (
            type(self.white_threshold) is not int
            or not 0 <= self.white_threshold <= 255
        ):
            raise ValueError("white_threshold must be an integer in [0, 255]")
        expected_failed = ratio > threshold
        if (self.status == "failed") != expected_failed:
            raise ValueError("precheck status must use strict blank ratio > threshold")
        expected_reason = (
            "discarded_blank_pointcloud_preview" if expected_failed else "ok"
        )
        if self.reason != expected_reason:
            raise ValueError("precheck reason must agree with status")
        object.__setattr__(self, "blank_region_ratio", ratio)
        object.__setattr__(self, "blank_region_threshold", threshold)

    @property
    def non_blank_region_ratio(self) -> float:
        """Return the complementary rendered-content ratio."""

        return 1.0 - self.blank_region_ratio

    def to_dict(self) -> dict[str, object]:
        """Return portable precheck metrics and comparison rule."""

        return {
            "schema_version": "target_view/candidate_precheck/v1",
            "candidate_id": self.candidate_id,
            "status": self.status,
            "reason": self.reason,
            "metrics": {
                "blank_region_ratio": self.blank_region_ratio,
                "non_blank_region_ratio": self.non_blank_region_ratio,
                "blank_region_threshold": self.blank_region_threshold,
                "white_threshold": self.white_threshold,
                "comparison": "blank_region_ratio > blank_region_threshold",
            },
        }

    def to_planner_event(self, camera: TargetViewResolvedCamera) -> dict[str, object]:
        """Return actionable failure feedback for the next planner step."""

        if camera.candidate_id != self.candidate_id:
            raise ValueError("precheck and camera candidate IDs must match")
        return {
            "event": "candidate_precheck_failed",
            "candidate_id": self.candidate_id,
            "failed_tool_name": "select_camera_pose",
            "failed_camera_pose": camera.planner_pose.to_dict(),
            "precheck": self.to_dict(),
            "instruction": (
                "Choose a different camera position and forward direction closer "
                "to source cameras and aimed at the reconstructed point-cloud body."
            ),
        }


@dataclass(frozen=True)
class TargetViewObjectVisibility:
    """Target-camera visibility and marker placement for one object anchor."""

    candidate_id: str
    object_id: str
    object_name: str
    image_id: str
    reconstruction_id: str
    coordinate_frame_id: str
    world_point: Vector3
    color_rgb: tuple[int, int, int]
    status: TargetViewObjectVisibilityStatus
    in_front: bool
    in_frame: bool
    display_marker: bool
    pixel_xy: tuple[float, float] | None
    projected_depth: float | None
    nearest_scene_depth: float | None
    depth_difference: float | None
    depth_tolerance: float
    depth_tolerance_scene_ratio: float
    proxy_radius: float
    proxy_radius_scene_ratio: float
    proxy_projected_radius_pixels: float | None
    proxy_support_pixel_count: int

    def __post_init__(self) -> None:
        """Validate frame identity, metrics, and marker/status consistency."""

        for value, name in (
            (self.candidate_id, "candidate_id"),
            (self.object_id, "object_id"),
            (self.image_id, "image_id"),
            (self.reconstruction_id, "reconstruction_id"),
            (self.coordinate_frame_id, "coordinate_frame_id"),
        ):
            validate_path_segment(value, name)
        if not isinstance(self.object_name, str) or not self.object_name:
            raise ValueError("object_name must be a non-empty string")
        if self.status not in {
            "behind_camera",
            "outside_view",
            "no_rendered_depth_support",
            "occluded_by_scene",
            "visible",
            "visible_via_object_proxy",
        }:
            raise ValueError(f"unsupported object visibility status: {self.status}")
        for value, name in (
            (self.in_front, "in_front"),
            (self.in_frame, "in_frame"),
            (self.display_marker, "display_marker"),
        ):
            if type(value) is not bool:
                raise TypeError(f"{name} must be a boolean")
        world_point = _vector3(self.world_point, "world_point", require_unit=False)
        color = _rgb(self.color_rgb)
        pixel = _optional_pair(self.pixel_xy, "pixel_xy")
        for field_name in (
            "projected_depth",
            "nearest_scene_depth",
            "depth_difference",
            "proxy_projected_radius_pixels",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _finite_float(value, field_name),
                )
        for field_name in (
            "depth_tolerance",
            "depth_tolerance_scene_ratio",
            "proxy_radius",
            "proxy_radius_scene_ratio",
        ):
            value = _finite_float(getattr(self, field_name), field_name)
            if value < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
            object.__setattr__(self, field_name, value)
        if (
            type(self.proxy_support_pixel_count) is not int
            or self.proxy_support_pixel_count < 0
        ):
            raise ValueError("proxy_support_pixel_count must be a non-negative integer")
        visible = self.status in {"visible", "visible_via_object_proxy"}
        if self.display_marker != visible or (pixel is not None) != visible:
            raise ValueError("only visible objects may carry a displayed marker")
        if self.in_frame and not self.in_front:
            raise ValueError("in-frame objects must be in front of the camera")
        object.__setattr__(self, "world_point", world_point)
        object.__setattr__(self, "color_rgb", color)
        object.__setattr__(self, "pixel_xy", pixel)

    def to_dict(self) -> dict[str, object]:
        """Return portable visibility evidence with explicit approximation limits."""

        marker_definition = (
            "projection_of_single_backprojected_object_point"
            if self.status == "visible"
            else "median_depth_support_pixel_inside_projected_object_proxy"
        )
        return {
            "candidate_id": self.candidate_id,
            "object_id": self.object_id,
            "object_name": self.object_name,
            "image_id": self.image_id,
            "color_rgb": list(self.color_rgb),
            "world_point": {
                "coordinate_frame_id": self.reconstruction_id,
                "xyz": list(self.world_point),
                "source": "single_backprojected_object_anchor",
            },
            "pixel_xy": list(self.pixel_xy) if self.pixel_xy is not None else None,
            "marker_position_definition": marker_definition,
            "in_front": self.in_front,
            "in_frame": self.in_frame,
            "display_marker": self.display_marker,
            "visibility": {
                "status": self.status,
                "method": "exact_point_zbuffer_then_projected_object_proxy",
                "coordinate_frame_id": self.coordinate_frame_id,
                "projected_depth": self.projected_depth,
                "nearest_scene_depth": self.nearest_scene_depth,
                "depth_difference": self.depth_difference,
                "depth_tolerance": self.depth_tolerance,
                "depth_tolerance_scene_ratio": self.depth_tolerance_scene_ratio,
                "proxy_radius": self.proxy_radius,
                "proxy_radius_scene_ratio": self.proxy_radius_scene_ratio,
                "proxy_projected_radius_pixels": (self.proxy_projected_radius_pixels),
                "proxy_support_pixel_count": self.proxy_support_pixel_count,
                "claim": "anchor_neighborhood_visibility_only",
            },
        }


def _vector3(value: object, name: str, *, require_unit: bool) -> Vector3:
    """Return one finite vector and optionally require unit length."""

    if not isinstance(value, tuple | list) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    vector = tuple(_finite_float(item, name) for item in value)
    if require_unit and not math.isclose(
        math.sqrt(sum(item * item for item in vector)),
        1.0,
        abs_tol=1e-4,
    ):
        raise ValueError(f"{name} must be a unit vector")
    return vector[0], vector[1], vector[2]


def _matrix3(value: object) -> Matrix3:
    """Return one finite 3x3 matrix."""

    if not isinstance(value, tuple | list) or len(value) != 3:
        raise ValueError("intrinsic must contain three rows")
    rows = tuple(_vector3(row, "intrinsic row", require_unit=False) for row in value)
    return rows[0], rows[1], rows[2]


def _rgb(value: object) -> tuple[int, int, int]:
    """Return one strict RGB triplet."""

    if not isinstance(value, tuple | list) or len(value) != 3:
        raise ValueError("color_rgb must contain three channels")
    if any(type(channel) is not int or not 0 <= channel <= 255 for channel in value):
        raise ValueError("color_rgb channels must be integers in [0, 255]")
    return value[0], value[1], value[2]


def _optional_pair(
    value: object,
    name: str,
) -> tuple[float, float] | None:
    """Return an optional finite two-vector."""

    if value is None:
        return None
    if not isinstance(value, tuple | list) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    return _finite_float(value[0], name), _finite_float(value[1], name)


def _finite_float(value: object, name: str) -> float:
    """Return one finite non-boolean number."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} values must be numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} values must be finite")
    return result


def _probability(value: object, name: str) -> float:
    """Return one finite ratio in the inclusive unit interval."""

    result = _finite_float(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result
