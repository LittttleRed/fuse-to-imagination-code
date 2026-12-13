"""Portable frozen-scene evidence contracts for target-view planning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from data.target_view.contracts.key_objects import TargetViewKeyObject
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


Vector3: TypeAlias = tuple[float, float, float]
Matrix3: TypeAlias = tuple[Vector3, Vector3, Vector3]
ObjectAnchorStatus = Literal["complete", "failed"]


@dataclass(frozen=True)
class TargetViewCoordinateFrame:
    """Right-handed planner frame derived from one frozen reconstruction."""

    frame_id: str
    reconstruction_id: str
    origin_world: Vector3
    x_axis_world: Vector3
    y_down_axis_world: Vector3
    z_axis_world: Vector3
    scene_scale: float
    gravity_estimation: Mapping[str, object] = field(default_factory=dict)
    pca_eigenvalues_descending: Vector3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate frame identity, scale, orthonormality, and handedness."""

        validate_path_segment(self.frame_id, "coordinate_frame.frame_id")
        validate_path_segment(
            self.reconstruction_id,
            "coordinate_frame.reconstruction_id",
        )
        origin = _vector3(self.origin_world, "origin_world", require_unit=False)
        x_axis = _vector3(self.x_axis_world, "x_axis_world", require_unit=True)
        y_axis = _vector3(
            self.y_down_axis_world,
            "y_down_axis_world",
            require_unit=True,
        )
        z_axis = _vector3(self.z_axis_world, "z_axis_world", require_unit=True)
        for name, left, right in (
            ("X/Y", x_axis, y_axis),
            ("X/Z", x_axis, z_axis),
            ("Y/Z", y_axis, z_axis),
        ):
            if abs(_dot(left, right)) > 1e-4:
                raise ValueError(f"coordinate-frame axes {name} must be orthogonal")
        if _dot(_cross(x_axis, y_axis), z_axis) < 1.0 - 1e-4:
            raise ValueError("coordinate-frame axes must form a right-handed basis")
        _require_finite_positive(self.scene_scale, "scene_scale")
        gravity = freeze_json(self.gravity_estimation)
        if not isinstance(gravity, Mapping):
            raise TypeError("gravity_estimation must be a JSON object")
        eigenvalues = _vector3(
            self.pca_eigenvalues_descending,
            "pca_eigenvalues_descending",
            require_unit=False,
        )
        if any(value < 0.0 for value in eigenvalues):
            raise ValueError("pca eigenvalues must be non-negative")
        object.__setattr__(self, "origin_world", origin)
        object.__setattr__(self, "x_axis_world", x_axis)
        object.__setattr__(self, "y_down_axis_world", y_axis)
        object.__setattr__(self, "z_axis_world", z_axis)
        object.__setattr__(self, "scene_scale", float(self.scene_scale))
        object.__setattr__(self, "gravity_estimation", gravity)
        object.__setattr__(self, "pca_eigenvalues_descending", eigenvalues)

    @property
    def basis_columns_world(self) -> Matrix3:
        """Return world-space planner basis vectors as matrix columns."""

        x_axis = self.x_axis_world
        y_axis = self.y_down_axis_world
        z_axis = self.z_axis_world
        return (
            (x_axis[0], y_axis[0], z_axis[0]),
            (x_axis[1], y_axis[1], z_axis[1]),
            (x_axis[2], y_axis[2], z_axis[2]),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the explicit planner coordinate-frame contract."""

        return {
            "frame_id": self.frame_id,
            "reconstruction_id": self.reconstruction_id,
            "origin_world": list(self.origin_world),
            "axes_world": {
                "+X": list(self.x_axis_world),
                "+Y": list(self.y_down_axis_world),
                "+Z": list(self.z_axis_world),
            },
            "basis_columns_world": [list(row) for row in self.basis_columns_world],
            "scene_scale": self.scene_scale,
            "origin_definition": (
                "horizontal geometric median of source camera centers plus their "
                "median height along the estimated world y-down axis"
            ),
            "axis_definition": {
                "+Y": (
                    "robust common orthogonal direction of source-camera x-right "
                    "axes, sign-aligned by average source-camera y-down"
                ),
                "-Y": "world-up, the negation of the estimated world y-down axis",
                "+Z": (
                    "long principal axis of the robust horizontal scene-point "
                    "projection, signed toward aggregate source-camera forward"
                ),
                "+X": "cross(+Y,+Z), the right-handed horizontal short axis",
            },
            "gravity_estimation": normalize_json(self.gravity_estimation),
            "pca_eigenvalues_descending": list(self.pca_eigenvalues_descending),
            "coordinate_units": "dense-reconstruction world units",
            "planner_coordinate_units": "scene_scale normalized",
        }


@dataclass(frozen=True)
class TargetViewPlannerBounds:
    """Robust axis-aligned bounds in one planner coordinate frame."""

    coordinate_frame_id: str
    minimum: Vector3
    maximum: Vector3

    def __post_init__(self) -> None:
        """Validate frame identity and ordered finite bounds."""

        validate_path_segment(self.coordinate_frame_id, "bounds.coordinate_frame_id")
        minimum = _vector3(self.minimum, "bounds.minimum", require_unit=False)
        maximum = _vector3(self.maximum, "bounds.maximum", require_unit=False)
        if any(lower > upper for lower, upper in zip(minimum, maximum, strict=True)):
            raise ValueError("planner bounds minimum must not exceed maximum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def to_dict(self) -> dict[str, object]:
        """Return portable planner bounds with frame identity."""

        return {
            "coordinate_frame_id": self.coordinate_frame_id,
            "min": _xyz_dict(self.minimum),
            "max": _xyz_dict(self.maximum),
            "definition": "1st to 99th percentile of filtered scene points",
        }


@dataclass(frozen=True)
class TargetViewCameraEvidence:
    """One source camera expressed in reconstruction and planner frames."""

    camera_id: str
    source_image_id: str
    source_view_index: int
    reconstruction_id: str
    coordinate_frame_id: str
    center_world: Vector3
    forward_world: Vector3
    x_right_world: Vector3
    y_down_world: Vector3
    intrinsic: Matrix3
    planner_position: Vector3
    planner_forward: Vector3
    planner_y_down: Vector3
    world_confidence_mean: float
    world_confidence_p95: float

    def __post_init__(self) -> None:
        """Validate camera identity, matrices, directions, and confidence."""

        validate_path_segment(self.camera_id, "camera.camera_id")
        validate_path_segment(self.source_image_id, "camera.source_image_id")
        validate_path_segment(self.reconstruction_id, "camera.reconstruction_id")
        validate_path_segment(
            self.coordinate_frame_id,
            "camera.coordinate_frame_id",
        )
        if type(self.source_view_index) is not int or self.source_view_index < 0:
            raise ValueError("source_view_index must be a non-negative integer")
        object.__setattr__(
            self,
            "center_world",
            _vector3(self.center_world, "center_world", require_unit=False),
        )
        for field_name in (
            "forward_world",
            "x_right_world",
            "y_down_world",
            "planner_forward",
            "planner_y_down",
        ):
            object.__setattr__(
                self,
                field_name,
                _vector3(getattr(self, field_name), field_name, require_unit=True),
            )
        object.__setattr__(
            self,
            "planner_position",
            _vector3(
                self.planner_position,
                "planner_position",
                require_unit=False,
            ),
        )
        object.__setattr__(self, "intrinsic", _matrix3(self.intrinsic, "intrinsic"))
        for field_name in ("world_confidence_mean", "world_confidence_p95"):
            value = getattr(self, field_name)
            _require_finite_non_negative(value, field_name)
            object.__setattr__(self, field_name, float(value))

    def to_dict(self) -> dict[str, object]:
        """Return the planner camera packet with explicit frame references."""

        return {
            "camera_id": self.camera_id,
            "source_image_id": self.source_image_id,
            "source_view_index": self.source_view_index,
            "world_pose": {
                "coordinate_frame_id": self.reconstruction_id,
                "position_xyz": list(self.center_world),
                "forward_xyz": list(self.forward_world),
                "x_right_xyz": list(self.x_right_world),
                "y_down_xyz": list(self.y_down_world),
            },
            "intrinsic": [list(row) for row in self.intrinsic],
            "planner_pose": {
                "coordinate_frame_id": self.coordinate_frame_id,
                "position_xyz": list(self.planner_position),
                "forward_xyz": list(self.planner_forward),
                "y_down_xyz": list(self.planner_y_down),
            },
            "world_confidence_mean": self.world_confidence_mean,
            "world_confidence_p95": self.world_confidence_p95,
        }


@dataclass(frozen=True)
class TargetViewObjectAnchor:
    """One key-object point backprojected into the frozen scene when possible."""

    key_object: TargetViewKeyObject
    status: ObjectAnchorStatus
    source_view_index: int
    reconstruction_id: str
    coordinate_frame_id: str
    marker_color_rgb: tuple[int, int, int]
    world_point: Vector3 | None = None
    planner_position: Vector3 | None = None
    world_confidence: float | None = None
    projection: Mapping[str, object] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate complete and failed anchor variants without conflating them."""

        if self.status not in {"complete", "failed"}:
            raise ValueError(f"unsupported object-anchor status: {self.status}")
        if type(self.source_view_index) is not int or self.source_view_index < 0:
            raise ValueError("source_view_index must be a non-negative integer")
        validate_path_segment(self.reconstruction_id, "anchor.reconstruction_id")
        validate_path_segment(
            self.coordinate_frame_id,
            "anchor.coordinate_frame_id",
        )
        color = _rgb(self.marker_color_rgb)
        projection = freeze_json(self.projection)
        if not isinstance(projection, Mapping):
            raise TypeError("projection must be a JSON object")
        if self.status == "complete":
            if self.world_point is None or self.planner_position is None:
                raise ValueError("complete object anchors require both positions")
            if self.world_confidence is None:
                raise ValueError("complete object anchors require world_confidence")
            world_point = _vector3(
                self.world_point,
                "anchor.world_point",
                require_unit=False,
            )
            planner_position = _vector3(
                self.planner_position,
                "anchor.planner_position",
                require_unit=False,
            )
            _require_finite_positive(
                self.world_confidence,
                "anchor.world_confidence",
            )
            if self.reason is not None:
                raise ValueError("complete object anchors cannot have a failure reason")
            object.__setattr__(self, "world_point", world_point)
            object.__setattr__(self, "planner_position", planner_position)
            object.__setattr__(
                self,
                "world_confidence",
                float(self.world_confidence),
            )
        else:
            if any(
                value is not None
                for value in (
                    self.world_point,
                    self.planner_position,
                    self.world_confidence,
                )
            ):
                raise ValueError(
                    "failed object anchors cannot contain sampled geometry"
                )
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("failed object anchors require a reason")
        object.__setattr__(self, "marker_color_rgb", color)
        object.__setattr__(self, "projection", projection)

    def to_dict(self) -> dict[str, object]:
        """Return portable point-anchor evidence without calling it a centroid."""

        payload: dict[str, object] = {
            "status": self.status,
            **self.key_object.to_dict(),
            "source_view_index": self.source_view_index,
            "marker_color_rgb": list(self.marker_color_rgb),
            "projection": normalize_json(self.projection),
        }
        if self.status == "complete":
            payload["world_point"] = {
                "coordinate_frame_id": self.reconstruction_id,
                "xyz": list(self.world_point or ()),
            }
            payload["planner_position"] = {
                "coordinate_frame_id": self.coordinate_frame_id,
                "xyz": list(self.planner_position or ()),
            }
            payload["world_confidence"] = self.world_confidence
        else:
            payload["reason"] = self.reason
        return payload


@dataclass(frozen=True)
class TargetViewGlobalView:
    """One persisted planner-only global point-cloud guide."""

    view_id: str
    source_image_ids: tuple[str, ...]
    reconstruction_id: str
    center_world: Vector3
    forward_world: Vector3
    y_down_world: Vector3
    artifact: ArtifactRef
    rendering: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate source grouping, camera vectors, and PNG artifact."""

        validate_path_segment(self.view_id, "global_view.view_id")
        validate_path_segment(
            self.reconstruction_id,
            "global_view.reconstruction_id",
        )
        if not self.source_image_ids:
            raise ValueError("global view requires source_image_ids")
        if len(self.source_image_ids) != len(set(self.source_image_ids)):
            raise ValueError("global view source_image_ids must be unique")
        for image_id in self.source_image_ids:
            validate_path_segment(image_id, "global_view.source_image_id")
        object.__setattr__(
            self,
            "center_world",
            _vector3(self.center_world, "center_world", require_unit=False),
        )
        for field_name in ("forward_world", "y_down_world"):
            object.__setattr__(
                self,
                field_name,
                _vector3(getattr(self, field_name), field_name, require_unit=True),
            )
        if self.artifact.artifact_type != "image/png":
            raise ValueError("global view artifact must be image/png")
        rendering = freeze_json(self.rendering)
        if not isinstance(rendering, Mapping):
            raise TypeError("global view rendering must be a JSON object")
        object.__setattr__(self, "rendering", rendering)

    def to_dict(self) -> dict[str, object]:
        """Return planner guide identity and camera provenance."""

        return {
            "view_id": self.view_id,
            "source_image_ids": list(self.source_image_ids),
            "description": (
                "camera-driven global point-cloud view with target-view object anchors"
            ),
            "virtual_camera": {
                "coordinate_frame_id": self.reconstruction_id,
                "position_xyz": list(self.center_world),
                "forward_xyz": list(self.forward_world),
                "y_down_xyz": list(self.y_down_world),
            },
            "rendering": normalize_json(self.rendering),
            "artifact": self.artifact.to_dict(),
        }


@dataclass(frozen=True)
class TargetViewSceneEvidence:
    """Frozen K plus accepted-BEV-helper evidence for all target candidates."""

    reconstruction_id: str
    reconstruction_artifact: ArtifactRef
    key_objects_artifact: ArtifactRef
    coordinate_frame_artifact: ArtifactRef
    object_anchors_artifact: ArtifactRef
    camera_packet_artifact: ArtifactRef
    coordinate_frame: TargetViewCoordinateFrame
    planner_bounds: TargetViewPlannerBounds
    filtered_point_count: int
    filtered_confidence_summary: Mapping[str, object]
    source_image_ids: tuple[str, ...]
    accepted_bev_helper_ids: tuple[str, ...]
    cameras: tuple[TargetViewCameraEvidence, ...]
    object_anchors: tuple[TargetViewObjectAnchor, ...]
    global_views: tuple[TargetViewGlobalView, ...]

    def __post_init__(self) -> None:
        """Validate frozen identity and source/global-view coverage."""

        validate_path_segment(self.reconstruction_id, "reconstruction_id")
        if self.coordinate_frame.reconstruction_id != self.reconstruction_id:
            raise ValueError(
                "coordinate frame must reference the frozen reconstruction"
            )
        if self.planner_bounds.coordinate_frame_id != self.coordinate_frame.frame_id:
            raise ValueError("planner bounds must reference the coordinate frame")
        if type(self.filtered_point_count) is not int or self.filtered_point_count <= 0:
            raise ValueError("filtered_point_count must be a positive integer")
        summary = freeze_json(self.filtered_confidence_summary)
        if not isinstance(summary, Mapping):
            raise TypeError("filtered_confidence_summary must be a JSON object")
        _validate_unique_ids(
            self.source_image_ids,
            "source_image_ids",
            require_non_empty=True,
        )
        _validate_unique_ids(
            self.accepted_bev_helper_ids,
            "accepted_bev_helper_ids",
            require_non_empty=False,
        )
        if set(self.source_image_ids) & set(self.accepted_bev_helper_ids):
            raise ValueError("source and helper image ids must be disjoint")
        if (
            tuple(camera.source_image_id for camera in self.cameras)
            != self.source_image_ids
        ):
            raise ValueError("camera order must match source_image_ids")
        for camera in self.cameras:
            if camera.reconstruction_id != self.reconstruction_id:
                raise ValueError("cameras must reference the frozen reconstruction")
            if camera.coordinate_frame_id != self.coordinate_frame.frame_id:
                raise ValueError("cameras must reference the coordinate frame")
        scene_image_ids = {
            *self.source_image_ids,
            *self.accepted_bev_helper_ids,
        }
        for anchor in self.object_anchors:
            if anchor.key_object.image_id not in scene_image_ids:
                raise ValueError("object anchors must reference scene images")
            if anchor.reconstruction_id != self.reconstruction_id:
                raise ValueError("object anchors must reference the reconstruction")
            if anchor.coordinate_frame_id != self.coordinate_frame.frame_id:
                raise ValueError("object anchors must reference the coordinate frame")
        if len(self.global_views) > 3:
            raise ValueError("global_views must contain at most three views")
        if any(
            view.reconstruction_id != self.reconstruction_id
            for view in self.global_views
        ):
            raise ValueError("global views must reference the frozen reconstruction")
        grouped_ids = tuple(
            image_id for view in self.global_views for image_id in view.source_image_ids
        )
        if len(grouped_ids) != len(set(grouped_ids)):
            raise ValueError("global views must not repeat source image ids")
        if self.global_views and set(grouped_ids) != set(self.source_image_ids):
            raise ValueError("global views must partition all source image ids")
        global_artifact_uris = [view.artifact.uri for view in self.global_views]
        if len(global_artifact_uris) != len(set(global_artifact_uris)):
            raise ValueError("global view artifacts must be unique")
        object.__setattr__(self, "filtered_confidence_summary", summary)

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable frozen-scene evidence packet."""

        return {
            "schema_version": "target_view/scene_evidence/v2",
            "reconstruction": {
                "reconstruction_id": self.reconstruction_id,
                "artifact": self.reconstruction_artifact.to_dict(),
                "image_order": [
                    *self.source_image_ids,
                    *self.accepted_bev_helper_ids,
                ],
                "pointcloud_source_policy": (
                    "source_images_plus_all_accepted_bev_helpers"
                ),
                "worldstereo_pointcloud_view_policy": (
                    "all_accepted_bev_helpers_plus_sources_not_covered_by_helpers"
                ),
            },
            "coordinate_frame": self.coordinate_frame.to_dict(),
            "planner_bounds": self.planner_bounds.to_dict(),
            "filtered_point_count": self.filtered_point_count,
            "filtered_confidence_summary": normalize_json(
                self.filtered_confidence_summary
            ),
            "source_image_ids": list(self.source_image_ids),
            "accepted_bev_helper_ids": list(self.accepted_bev_helper_ids),
            "cameras": [camera.to_dict() for camera in self.cameras],
            "objects": [anchor.to_dict() for anchor in self.object_anchors],
            "global_views": [view.to_dict() for view in self.global_views],
            "artifacts": {
                "key_objects": self.key_objects_artifact.to_dict(),
                "coordinate_frame": self.coordinate_frame_artifact.to_dict(),
                "object_anchors": self.object_anchors_artifact.to_dict(),
                "camera_packet": self.camera_packet_artifact.to_dict(),
            },
        }


def _vector3(value: object, name: str, *, require_unit: bool) -> Vector3:
    """Return one finite three-vector and optionally require unit norm."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{name} must contain three numbers")
    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly three numbers")
    vector = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in vector):
        raise ValueError(f"{name} values must be finite")
    if require_unit and abs(math.sqrt(_dot(vector, vector)) - 1.0) > 1e-4:
        raise ValueError(f"{name} must be a unit vector")
    return vector[0], vector[1], vector[2]


def _matrix3(value: object, name: str) -> Matrix3:
    """Return one finite 3x3 matrix."""

    if not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{name} must contain three rows")
    rows = tuple(_vector3(row, f"{name} row", require_unit=False) for row in value)
    return rows[0], rows[1], rows[2]


def _rgb(value: object) -> tuple[int, int, int]:
    """Return one strict uint8 RGB tuple."""

    if not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError("marker_color_rgb must contain three channels")
    channels = tuple(value)
    if any(type(channel) is not int or not 0 <= channel <= 255 for channel in channels):
        raise ValueError("marker_color_rgb channels must be integers in [0, 255]")
    return channels[0], channels[1], channels[2]


def _dot(left: Vector3, right: Vector3) -> float:
    """Return one three-vector dot product."""

    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross(left: Vector3, right: Vector3) -> Vector3:
    """Return one three-vector cross product."""

    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _xyz_dict(vector: Vector3) -> dict[str, float]:
    """Return a named xyz representation."""

    return dict(zip(("x", "y", "z"), vector, strict=True))


def _require_finite_positive(value: object, name: str) -> None:
    """Require one finite number greater than zero."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _require_finite_non_negative(value: object, name: str) -> None:
    """Require one finite number greater than or equal to zero."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_unique_ids(
    values: Sequence[str],
    name: str,
    *,
    require_non_empty: bool,
) -> None:
    """Require one optionally non-empty unique identifier sequence."""

    if require_non_empty and not values:
        raise ValueError(f"{name} must not be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique")
    for value in values:
        validate_path_segment(value, name)
