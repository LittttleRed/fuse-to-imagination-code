"""Strict planner action contracts for target-view camera selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from data.target_view.contracts.evidence import TargetViewSceneEvidence, Vector3
from data.utils.json import normalize_json
from data.utils.path import validate_path_segment


NormalizedBBoxXYXY: TypeAlias = tuple[int, int, int, int]
MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT: float = 0.98
TargetViewPlannerToolName = Literal[
    "select_camera_pose",
    "inspect_object_orientation",
    "stop",
]

_TOOL_USE_FIELDS = {"name", "arguments"}
_SELECT_CAMERA_FIELDS = {
    "camera_position_xyz",
    "camera_forward_xyz",
    "reason_summary",
}
_ORIENTATION_FIELDS = {"image_id", "object_name", "bbox_xyxy"}
_STOP_FIELDS = {"reason_summary"}


@dataclass(frozen=True)
class TargetViewCameraPose:
    """One requested target camera pose in the frozen planner frame."""

    coordinate_frame_id: str
    position: Vector3
    forward: Vector3

    def __post_init__(self) -> None:
        """Validate position and canonicalize a renderable forward direction."""

        validate_path_segment(
            self.coordinate_frame_id,
            "camera_pose.coordinate_frame_id",
        )
        position = _vector3(self.position, "camera_position_xyz")
        forward = _normalized_vector3(self.forward, "camera_forward_xyz")
        if abs(forward[1]) > MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT:
            raise ValueError(
                "camera_forward_xyz is nearly vertical in the planner frame; "
                "abs(normalized y) must be <= "
                f"{MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT} so the camera up axis "
                "remains well-defined"
            )
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "forward", forward)

    def to_dict(self) -> dict[str, object]:
        """Return a portable pose with explicit coordinate-frame identity."""

        return {
            "coordinate_frame_id": self.coordinate_frame_id,
            "camera_position_xyz": _xyz_dict(self.position),
            "camera_forward_xyz": _xyz_dict(self.forward),
        }


@dataclass(frozen=True)
class SelectTargetViewCameraPose:
    """Planner action that selects one candidate target camera pose."""

    pose: TargetViewCameraPose
    reason_summary: str
    tool_name: Literal["select_camera_pose"] = "select_camera_pose"

    def __post_init__(self) -> None:
        """Validate the action reason and pose contract."""

        if not isinstance(self.pose, TargetViewCameraPose):
            raise TypeError("pose must be TargetViewCameraPose")
        reason = _non_empty_string(self.reason_summary, "reason_summary")
        object.__setattr__(self, "reason_summary", reason)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical planner tool-use representation."""

        return {
            "tool_use": {
                "name": self.tool_name,
                "arguments": {
                    "camera_position_xyz": _xyz_dict(self.pose.position),
                    "camera_forward_xyz": _xyz_dict(self.pose.forward),
                    "reason_summary": self.reason_summary,
                },
            }
        }


@dataclass(frozen=True)
class InspectTargetViewObjectOrientation:
    """Planner action requesting orientation for one named image region."""

    object_name: str
    image_id: str
    bbox_xyxy: NormalizedBBoxXYXY
    tool_name: Literal["inspect_object_orientation"] = "inspect_object_orientation"

    def __post_init__(self) -> None:
        """Validate image, object label, and normalized integer bbox."""

        validate_path_segment(self.image_id, "orientation_query.image_id")
        if not isinstance(self.object_name, str) or not self.object_name:
            raise ValueError("object_name must be a non-empty string")
        bbox = _normalized_bbox(self.bbox_xyxy)
        object.__setattr__(self, "bbox_xyxy", bbox)

    @property
    def cache_key(self) -> tuple[str, str, NormalizedBBoxXYXY]:
        """Return the record-local key for reusing an identical inspection."""

        return self.image_id, self.object_name, self.bbox_xyxy

    def to_dict(self) -> dict[str, object]:
        """Return the canonical Stage7-compatible tool-use representation."""

        return {
            "tool_use": {
                "name": self.tool_name,
                "arguments": {
                    "image_id": self.image_id,
                    "object_name": self.object_name,
                    "bbox_xyxy": list(self.bbox_xyxy),
                },
            }
        }

    def to_resolved_dict(self) -> dict[str, object]:
        """Return the validated image-region query."""

        return {
            "tool_name": self.tool_name,
            "object_name": self.object_name,
            "image_id": self.image_id,
            "bbox_xyxy_normalized_1000": list(self.bbox_xyxy),
        }


@dataclass(frozen=True)
class StopTargetViewPlanning:
    """Planner action that finishes after enough verified views exist."""

    reason_summary: str
    tool_name: Literal["stop"] = "stop"

    def __post_init__(self) -> None:
        """Validate the terminal planner reason."""

        reason = _non_empty_string(self.reason_summary, "reason_summary")
        object.__setattr__(self, "reason_summary", reason)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical planner tool-use representation."""

        return {
            "tool_use": {
                "name": self.tool_name,
                "arguments": {"reason_summary": self.reason_summary},
            }
        }


TargetViewPlannerAction: TypeAlias = (
    SelectTargetViewCameraPose
    | InspectTargetViewObjectOrientation
    | StopTargetViewPlanning
)


def parse_target_view_planner_action(
    payload: Mapping[str, object],
    scene_evidence: TargetViewSceneEvidence,
) -> TargetViewPlannerAction:
    """Parse one exact planner tool call against frozen scene evidence."""

    normalized = normalize_json(payload)
    if not isinstance(normalized, Mapping):
        raise TypeError("target-view planner payload must be a JSON object")
    if set(normalized) != {"tool_use"}:
        raise ValueError(
            "target-view planner payload must contain only tool_use; "
            f"received fields: {sorted(normalized)!r}"
        )
    tool_use = normalized.get("tool_use")
    if not isinstance(tool_use, Mapping):
        raise TypeError("tool_use must be a JSON object")
    if set(tool_use) != _TOOL_USE_FIELDS:
        raise ValueError(f"tool_use must contain exactly {sorted(_TOOL_USE_FIELDS)!r}")
    arguments = tool_use.get("arguments")
    if not isinstance(arguments, Mapping):
        raise TypeError("tool_use.arguments must be a JSON object")

    tool_name = tool_use.get("name")
    if tool_name == "select_camera_pose":
        return _parse_camera_action(arguments, scene_evidence)
    if tool_name == "inspect_object_orientation":
        return _parse_orientation_action(arguments, scene_evidence)
    if tool_name == "stop":
        _require_exact_fields(arguments, _STOP_FIELDS, "stop")
        return StopTargetViewPlanning(
            reason_summary=_non_empty_string(
                arguments.get("reason_summary"),
                "reason_summary",
            )
        )
    raise ValueError(f"unsupported target-view planner tool: {tool_name!r}")


def _parse_camera_action(
    arguments: Mapping[str, object],
    scene_evidence: TargetViewSceneEvidence,
) -> SelectTargetViewCameraPose:
    """Parse one final camera selection in the frozen planner frame."""

    _require_exact_fields(arguments, _SELECT_CAMERA_FIELDS, "select_camera_pose")
    return SelectTargetViewCameraPose(
        pose=TargetViewCameraPose(
            coordinate_frame_id=scene_evidence.coordinate_frame.frame_id,
            position=_xyz_argument(
                arguments.get("camera_position_xyz"),
                "camera_position_xyz",
            ),
            forward=_xyz_argument(
                arguments.get("camera_forward_xyz"),
                "camera_forward_xyz",
            ),
        ),
        reason_summary=_non_empty_string(
            arguments.get("reason_summary"),
            "reason_summary",
        ),
    )


def _parse_orientation_action(
    arguments: Mapping[str, object],
    scene_evidence: TargetViewSceneEvidence,
) -> InspectTargetViewObjectOrientation:
    """Resolve and validate one object-orientation inspection request."""

    _require_exact_fields(
        arguments,
        _ORIENTATION_FIELDS,
        "inspect_object_orientation",
    )
    image_id = _non_empty_string(arguments.get("image_id"), "image_id")
    available_image_ids = {
        *scene_evidence.source_image_ids,
        *scene_evidence.accepted_bev_helper_ids,
    }
    if image_id not in available_image_ids:
        raise ValueError(f"orientation image_id is not available: {image_id!r}")
    object_name = _non_empty_string(arguments.get("object_name"), "object_name")
    bbox = _normalized_bbox(arguments.get("bbox_xyxy"))
    return InspectTargetViewObjectOrientation(
        object_name=object_name,
        image_id=image_id,
        bbox_xyxy=bbox,
    )


def _require_exact_fields(
    payload: Mapping[str, object],
    expected: set[str],
    tool_name: str,
) -> None:
    """Require an exact tool argument shape."""

    if set(payload) != expected:
        raise ValueError(
            f"{tool_name} arguments must contain exactly {sorted(expected)!r}"
        )


def _xyz_argument(value: object, name: str) -> Vector3:
    """Parse either an xyz object or a three-value array."""

    if isinstance(value, Mapping):
        if set(value) != {"x", "y", "z"}:
            raise ValueError(f"{name} must contain exactly x, y, and z")
        raw = tuple(value[axis] for axis in ("x", "y", "z"))
    elif isinstance(value, Sequence) and not isinstance(
        value,
        str | bytes | bytearray,
    ):
        if len(value) != 3:
            raise ValueError(f"{name} must contain exactly three values")
        raw = tuple(value)
    else:
        raise TypeError(f"{name} must be an xyz object or three-value array")
    return _vector3(raw, name)


def _normalized_bbox(value: object) -> NormalizedBBoxXYXY:
    """Round one finite normalized bbox exactly as Stage7 does."""

    if not isinstance(value, Sequence) or isinstance(
        value,
        str | bytes | bytearray,
    ):
        raise TypeError("bbox_xyxy must be a four-value JSON array")
    if len(value) != 4:
        raise ValueError("bbox_xyxy must contain exactly four values")
    coordinates: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise TypeError("bbox_xyxy coordinates must be numbers")
        numeric = float(item)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1000.0:
            raise ValueError("bbox_xyxy coordinates must be finite and in [0, 1000]")
        coordinates.append(round(numeric))
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must satisfy x1 < x2 and y1 < y2")
    return x1, y1, x2, y2


def _vector3(value: object, name: str) -> Vector3:
    """Return one finite three-vector without changing its magnitude."""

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
            raise TypeError(f"{name} components must be numbers")
        numeric = float(item)
        if not math.isfinite(numeric):
            raise ValueError(f"{name} components must be finite")
        components.append(numeric)
    return components[0], components[1], components[2]


def _normalized_vector3(value: object, name: str) -> Vector3:
    """Return one finite nonzero vector normalized to unit length."""

    vector = _vector3(value, name)
    norm = math.sqrt(sum(component * component for component in vector))
    if norm <= 1e-8:
        raise ValueError(f"{name} must be nonzero")
    if math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return vector
    return vector[0] / norm, vector[1] / norm, vector[2] / norm


def _non_empty_string(value: object, name: str) -> str:
    """Return one stripped non-empty string."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _xyz_dict(vector: Vector3) -> dict[str, float]:
    """Return one named xyz object."""

    return dict(zip(("x", "y", "z"), vector, strict=True))
