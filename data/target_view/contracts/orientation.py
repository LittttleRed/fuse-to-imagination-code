"""Estimated object-orientation tool results for target-view planning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from data.target_view.contracts.evidence import Vector3
from data.target_view.contracts.planner import InspectTargetViewObjectOrientation
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


TargetViewOrientationStatus = Literal[
    "complete",
    "ambiguous",
    "failed",
    "unsupported",
]
OrientationFrameKind = Literal["world", "source_camera", "planner"]
Angles3: TypeAlias = tuple[float, float, float]


@dataclass(frozen=True)
class TargetViewOrientationAxes:
    """One right-handed semantic object basis in an explicitly named frame."""

    frame_kind: OrientationFrameKind
    coordinate_frame_id: str
    x_right: Vector3
    y_down: Vector3
    z_front_back: Vector3

    def __post_init__(self) -> None:
        """Validate frame identity and an orthonormal right-handed basis."""

        if self.frame_kind not in {"world", "source_camera", "planner"}:
            raise ValueError(f"unsupported orientation frame: {self.frame_kind}")
        validate_path_segment(
            self.coordinate_frame_id,
            "orientation_axes.coordinate_frame_id",
        )
        x_axis = _unit_vector(self.x_right, "orientation_axes.x_right")
        y_axis = _unit_vector(self.y_down, "orientation_axes.y_down")
        z_axis = _unit_vector(self.z_front_back, "orientation_axes.z_front_back")
        for name, left, right in (
            ("X/Y", x_axis, y_axis),
            ("X/Z", x_axis, z_axis),
            ("Y/Z", y_axis, z_axis),
        ):
            if abs(_dot(left, right)) > 1e-4:
                raise ValueError(f"orientation axes {name} must be orthogonal")
        if _dot(_cross(x_axis, y_axis), z_axis) < 1.0 - 1e-4:
            raise ValueError("orientation axes must form a right-handed basis")
        object.__setattr__(self, "x_right", x_axis)
        object.__setattr__(self, "y_down", y_axis)
        object.__setattr__(self, "z_front_back", z_axis)

    def to_dict(self) -> dict[str, object]:
        """Return this semantic basis with the Stage7 axis convention."""

        return {
            "frame_kind": self.frame_kind,
            "coordinate_frame_id": self.coordinate_frame_id,
            "+X": _xyz_dict(self.x_right),
            "+Y": _xyz_dict(self.y_down),
            "+Z": _xyz_dict(self.z_front_back),
        }


@dataclass(frozen=True)
class TargetViewOrientationEstimate:
    """One Orient Anything estimate transformed into all planning frames."""

    camera_relative_angles_degrees: Angles3
    confidence: float
    confidence_threshold: float
    axes_world: TargetViewOrientationAxes
    axes_source_camera: TargetViewOrientationAxes
    axes_planner: TargetViewOrientationAxes
    segmentation: Mapping[str, object] = field(default_factory=dict)
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate confidence, angles, frame kinds, and immutable diagnostics."""

        angles = _finite_angles(self.camera_relative_angles_degrees)
        confidence = _probability(self.confidence, "orientation confidence")
        threshold = _probability(
            self.confidence_threshold,
            "orientation confidence_threshold",
        )
        expected_kinds = (
            (self.axes_world, "world"),
            (self.axes_source_camera, "source_camera"),
            (self.axes_planner, "planner"),
        )
        for axes, frame_kind in expected_kinds:
            if not isinstance(axes, TargetViewOrientationAxes):
                raise TypeError("orientation axes must be TargetViewOrientationAxes")
            if axes.frame_kind != frame_kind:
                raise ValueError(f"expected {frame_kind} axes, got {axes.frame_kind}")
        segmentation = _frozen_mapping(self.segmentation, "segmentation")
        diagnostics = _frozen_mapping(self.diagnostics, "diagnostics")
        object.__setattr__(self, "camera_relative_angles_degrees", angles)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "confidence_threshold", threshold)
        object.__setattr__(self, "segmentation", segmentation)
        object.__setattr__(self, "diagnostics", diagnostics)

    def to_dict(self) -> dict[str, object]:
        """Return the full estimated orientation evidence."""

        azimuth, polar, rotation = self.camera_relative_angles_degrees
        return {
            "method": "orient_anything_sam2_isolated_object",
            "confidence": self.confidence,
            "confidence_threshold": self.confidence_threshold,
            "camera_relative_angles_degrees": {
                "azimuth": azimuth,
                "polar": polar,
                "rotation": rotation,
            },
            "semantic_axis_definition": {
                "+Z": "object front/back principal axis with unresolved sign",
                "+Y": "object semantic down",
                "+X": "object semantic right from the right-hand rule",
            },
            "axes_world": self.axes_world.to_dict(),
            "axes_source_camera": self.axes_source_camera.to_dict(),
            "axes_planner": self.axes_planner.to_dict(),
            "segmentation": normalize_json(self.segmentation),
            "diagnostics": normalize_json(self.diagnostics),
        }


@dataclass(frozen=True)
class TargetViewOrientationResult:
    """One semantic result returned to the planner after an orientation query."""

    query: InspectTargetViewObjectOrientation
    status: TargetViewOrientationStatus
    reason: str
    reconstruction_id: str
    planner_coordinate_frame_id: str
    source_camera_id: str
    estimate: TargetViewOrientationEstimate | None = None
    planner_image_artifacts: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        """Validate status-dependent evidence and all frame references."""

        if not isinstance(self.query, InspectTargetViewObjectOrientation):
            raise TypeError("query must be InspectTargetViewObjectOrientation")
        if self.status not in {"complete", "ambiguous", "failed", "unsupported"}:
            raise ValueError(f"unsupported orientation status: {self.status}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("orientation reason must be a non-empty string")
        for value, name in (
            (self.reconstruction_id, "orientation reconstruction_id"),
            (
                self.planner_coordinate_frame_id,
                "orientation planner_coordinate_frame_id",
            ),
            (self.source_camera_id, "orientation source_camera_id"),
        ):
            validate_path_segment(value, name)
        if self.status in {"complete", "ambiguous"}:
            if self.estimate is None:
                raise ValueError(f"{self.status} orientation requires an estimate")
            self._validate_estimate_frames()
            expected_status = (
                "complete"
                if self.estimate.confidence >= self.estimate.confidence_threshold
                else "ambiguous"
            )
            if self.status != expected_status:
                raise ValueError(
                    "orientation status must agree with confidence threshold"
                )
        elif self.estimate is not None:
            raise ValueError(f"{self.status} orientation cannot contain an estimate")
        for artifact in self.planner_image_artifacts:
            if not isinstance(artifact, ArtifactRef):
                raise TypeError("planner_image_artifacts must contain ArtifactRef")
            if not artifact.artifact_type.startswith("image/"):
                raise ValueError("planner orientation artifacts must be images")
        if len({artifact.uri for artifact in self.planner_image_artifacts}) != len(
            self.planner_image_artifacts
        ):
            raise ValueError("planner orientation artifacts must be unique")
        object.__setattr__(self, "reason", self.reason.strip())

    def _validate_estimate_frames(self) -> None:
        """Require estimate axes to use this result's frozen frame identities."""

        if self.estimate is None:
            raise RuntimeError("orientation estimate is absent")
        if self.estimate.axes_world.coordinate_frame_id != self.reconstruction_id:
            raise ValueError("world orientation axes must reference reconstruction_id")
        if (
            self.estimate.axes_source_camera.coordinate_frame_id
            != self.source_camera_id
        ):
            raise ValueError("camera orientation axes must reference source_camera_id")
        if (
            self.estimate.axes_planner.coordinate_frame_id
            != self.planner_coordinate_frame_id
        ):
            raise ValueError("planner orientation axes must reference planner frame")

    def to_dict(self) -> dict[str, object]:
        """Return complete sidecar-ready orientation evidence."""

        return {
            "schema_version": "target_view/object_orientation/v2",
            "status": self.status,
            "reason": self.reason,
            "query": self.query.to_resolved_dict(),
            "reconstruction_id": self.reconstruction_id,
            "planner_coordinate_frame_id": self.planner_coordinate_frame_id,
            "source_camera_id": self.source_camera_id,
            "estimate": self.estimate.to_dict() if self.estimate else None,
            "planner_image_artifacts": [
                artifact.to_dict() for artifact in self.planner_image_artifacts
            ],
        }

    def to_planner_event(self) -> dict[str, object]:
        """Return the bounded tool result visible to the camera planner."""

        planner_estimate: dict[str, object] | None = None
        if self.estimate is not None:
            planner_estimate = {
                "confidence": self.estimate.confidence,
                "confidence_threshold": self.estimate.confidence_threshold,
                "axes_planner": self.estimate.axes_planner.to_dict(),
                "front_back_axis_note": (
                    "+Z is one direction of the front/back principal axis; its "
                    "front-versus-back sign is unresolved"
                ),
            }
        return {
            "event": "object_orientation_tool_result",
            "result": {
                "status": self.status,
                "reason": self.reason,
                "object_name": self.query.object_name,
                "image_id": self.query.image_id,
                "bbox_xyxy_normalized_1000": list(self.query.bbox_xyxy),
                "orientation": planner_estimate,
            },
            "instruction": (
                "Use complete estimates only as planning evidence. Treat ambiguous, "
                "failed, or unsupported results as unavailable orientation. Never "
                "resolve the +Z front/back sign without additional evidence."
            ),
        }


def unavailable_orientation_result(
    query: InspectTargetViewObjectOrientation,
    *,
    reason: str,
    reconstruction_id: str,
    planner_coordinate_frame_id: str,
    source_camera_id: str,
) -> TargetViewOrientationResult:
    """Build one unsupported tool result without fabricating an estimate."""

    return TargetViewOrientationResult(
        query=query,
        status="unsupported",
        reason=reason,
        reconstruction_id=reconstruction_id,
        planner_coordinate_frame_id=planner_coordinate_frame_id,
        source_camera_id=source_camera_id,
    )


def _finite_angles(value: object) -> Angles3:
    """Return three finite camera-relative orientation angles."""

    if not isinstance(value, Sequence) or isinstance(
        value,
        str | bytes | bytearray,
    ):
        raise TypeError("camera_relative_angles_degrees must contain three numbers")
    if len(value) != 3:
        raise ValueError(
            "camera_relative_angles_degrees must contain exactly three numbers"
        )
    angles: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError("orientation angles must be numbers")
        numeric = float(item)
        if not math.isfinite(numeric):
            raise ValueError("orientation angles must be finite")
        angles.append(numeric)
    return angles[0], angles[1], angles[2]


def _unit_vector(value: object, name: str) -> Vector3:
    """Return a finite unit vector."""

    if not isinstance(value, Sequence) or isinstance(
        value,
        str | bytes | bytearray,
    ):
        raise TypeError(f"{name} must contain three numbers")
    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly three numbers")
    components: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError(f"{name} values must be numbers")
        components.append(float(item))
    vector = components[0], components[1], components[2]
    if not all(math.isfinite(item) for item in vector):
        raise ValueError(f"{name} values must be finite")
    if abs(math.sqrt(_dot(vector, vector)) - 1.0) > 1e-4:
        raise ValueError(f"{name} must be a unit vector")
    return vector[0], vector[1], vector[2]


def _probability(value: object, name: str) -> float:
    """Return one finite probability in the inclusive unit interval."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return numeric


def _frozen_mapping(value: object, name: str) -> Mapping[str, object]:
    """Return one deeply immutable portable JSON object."""

    frozen = freeze_json(value)
    if not isinstance(frozen, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return frozen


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
    """Return one named xyz object."""

    return dict(zip(("x", "y", "z"), vector, strict=True))
