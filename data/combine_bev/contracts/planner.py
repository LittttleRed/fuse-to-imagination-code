"""Planner tool contracts for Combine-BEV visual trajectory construction."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from data.combine_bev.contracts.key_objects import (
    MAX_KEY_OBJECTS,
    PlannerKeyObject,
    validate_key_object_coverage,
)
from data.combine_bev.contracts.state import ImagePoolEntry
from data.utils.json import normalize_json
from data.utils.path import validate_path_segment


PlannerToolName = Literal["select_images", "stop"]


@dataclass(frozen=True)
class PlannerAction:
    """One validated tool-style decision emitted by a planning VLM."""

    tool_name: PlannerToolName
    reason_summary: str
    selected_image_ids: tuple[str, ...] = field(default_factory=tuple)
    key_objects: tuple[PlannerKeyObject, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Validate action shape and image-id fields."""

        if self.tool_name not in {"select_images", "stop"}:
            raise ValueError(f"unsupported planner tool: {self.tool_name}")
        if not self.reason_summary:
            raise ValueError("reason_summary must not be empty")

        if self.tool_name == "select_images":
            if len(self.selected_image_ids) < 2:
                raise ValueError("select_images requires at least two image ids")
            if len(set(self.selected_image_ids)) != len(self.selected_image_ids):
                raise ValueError("select_images image ids must be unique")
            for image_id in self.selected_image_ids:
                validate_path_segment(image_id, "selected_image_id")
            validate_key_object_coverage(
                self.key_objects,
                self.selected_image_ids,
            )
            return

        if self.selected_image_ids:
            raise ValueError(f"{self.tool_name} must not set selected_image_ids")
        if self.key_objects:
            raise ValueError(f"{self.tool_name} must not set key_objects")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical tool-use JSON representation."""

        arguments: dict[str, object] = {"reason_summary": self.reason_summary}
        if self.tool_name == "select_images":
            arguments["image_ids"] = list(self.selected_image_ids)
            arguments["key_objects"] = [
                key_object.to_dict() for key_object in self.key_objects
            ]
        return {
            "tool_use": {
                "name": self.tool_name,
                "arguments": arguments,
            }
        }


def parse_planner_action_for_pool(
    payload: Mapping[str, object],
    image_pool: Sequence[ImagePoolEntry],
) -> PlannerAction:
    """Parse and validate one planner action against the current image pool."""

    active_ids = {entry.image_id for entry in image_pool}
    return parse_planner_action(
        payload,
        active_image_ids=active_ids,
    )


def parse_key_objects_for_images(
    payload: Mapping[str, object],
    *,
    image_ids: Sequence[str],
) -> tuple[PlannerKeyObject, ...]:
    """Parse an annotation-only response without planner selection constraints."""

    normalized = normalize_json(payload)
    if not isinstance(normalized, Mapping):
        raise TypeError("key-object payload must be a JSON object")
    selected_image_ids = tuple(str(image_id).strip() for image_id in image_ids)
    if not selected_image_ids or any(not image_id for image_id in selected_image_ids):
        raise ValueError("image_ids must contain non-empty values")
    if len(selected_image_ids) != len(set(selected_image_ids)):
        raise ValueError("image_ids must be unique")
    return _parse_key_objects(
        normalized.get("key_objects"),
        selected_image_ids=selected_image_ids,
    )


def parse_planner_action(
    payload: Mapping[str, object],
    *,
    active_image_ids: Sequence[str] | set[str],
) -> PlannerAction:
    """Parse and validate one tool-use payload from a planning VLM."""

    normalized = normalize_json(payload)
    if not isinstance(normalized, Mapping):
        raise TypeError("planner payload must be a JSON object")

    tool_use = normalized.get("tool_use")
    if not isinstance(tool_use, Mapping):
        raise ValueError("planner payload requires tool_use")

    tool_name = _parse_tool_name(tool_use.get("name"))
    arguments = tool_use.get("arguments")
    if not isinstance(arguments, Mapping):
        raise ValueError("tool_use.arguments must be a JSON object")

    reason_summary = _require_non_empty_string(arguments, "reason_summary")
    active_set = _normalize_id_set(active_image_ids, "active_image_ids")

    if tool_name == "stop":
        return PlannerAction(
            tool_name="stop",
            reason_summary=reason_summary,
        )
    if tool_name == "select_images":
        selected_image_ids = _parse_selected_image_ids(arguments.get("image_ids"))
        _validate_selected_ids(
            selected_image_ids,
            active_image_ids=active_set,
        )
        key_objects = _parse_key_objects(
            arguments.get("key_objects"),
            selected_image_ids=selected_image_ids,
        )
        return PlannerAction(
            tool_name="select_images",
            reason_summary=reason_summary,
            selected_image_ids=selected_image_ids,
            key_objects=key_objects,
        )

    raise AssertionError("validated planner tool was not handled")


def _parse_tool_name(value: object) -> PlannerToolName:
    """Parse one supported planner tool name."""

    if value not in {"select_images", "stop"}:
        raise ValueError(f"unsupported planner tool: {value!r}")
    return value


def _require_non_empty_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string from a JSON object."""

    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _parse_selected_image_ids(value: object) -> tuple[str, ...]:
    """Parse selected image ids from tool arguments."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError("select_images requires image_ids as a JSON array")
    selected = tuple(str(item).strip() for item in value if str(item).strip())
    if len(selected) != len(value):
        raise ValueError("image_ids must contain only non-empty values")
    return selected


def _parse_key_objects(
    value: object,
    *,
    selected_image_ids: tuple[str, ...],
) -> tuple[PlannerKeyObject, ...]:
    """Parse, normalize, and deduplicate Stage6 key-object annotations."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError("select_images requires key_objects as a JSON array")
    if not value:
        raise ValueError("select_images requires a non-empty key_objects array")
    if len(value) > MAX_KEY_OBJECTS:
        raise ValueError(f"key_objects must contain at most {MAX_KEY_OBJECTS} items")

    key_objects: list[PlannerKeyObject] = []
    seen: set[PlannerKeyObject] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"key_objects[{index}] must be a JSON object")
        key_object = PlannerKeyObject(
            image_id=_parse_key_object_image_id(item.get("image_id"), index),
            object_name=_normalize_object_name(item.get("object_name"), index),
            point_xy=_normalize_point_xy(item.get("point_xy"), index),
        )
        if key_object not in seen:
            key_objects.append(key_object)
            seen.add(key_object)

    normalized = tuple(key_objects)
    validate_key_object_coverage(normalized, selected_image_ids)
    return normalized


def _parse_key_object_image_id(value: object, index: int) -> str:
    """Normalize one annotation image id."""

    image_id = str(value or "").strip()
    if not image_id:
        raise ValueError(f"key_objects[{index}].image_id must not be empty")
    validate_path_segment(image_id, f"key_objects[{index}].image_id")
    return image_id


def _normalize_object_name(value: object, index: int) -> str:
    """Normalize one object label to the Stage6 snake-case form."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value or "").strip().lower(),
    ).strip("_")
    if not normalized:
        raise ValueError(f"key_objects[{index}].object_name must not be empty")
    if len(normalized) > 64:
        raise ValueError(
            f"key_objects[{index}].object_name must contain at most 64 characters"
        )
    return normalized


def _normalize_point_xy(value: object, index: int) -> tuple[int, int]:
    """Round one normalized point to integer coordinates in the valid range."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError(f"key_objects[{index}].point_xy must be a JSON array")
    if len(value) != 2:
        raise ValueError(
            f"key_objects[{index}].point_xy must contain exactly two coordinates"
        )
    coordinates: list[int] = []
    for coordinate in value:
        try:
            numeric = float(coordinate)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"key_objects[{index}].point_xy coordinates must be numeric"
            ) from exc
        if not math.isfinite(numeric) or not 0 <= numeric <= 1000:
            raise ValueError(
                f"key_objects[{index}].point_xy coordinates must be in [0, 1000]"
            )
        coordinates.append(round(numeric))
    return coordinates[0], coordinates[1]


def _normalize_id_set(values: Sequence[str] | set[str], name: str) -> set[str]:
    """Normalize and validate a collection of image ids."""

    normalized: set[str] = set()
    for value in values:
        image_id = str(value).strip()
        if not image_id:
            raise ValueError(f"{name} contains an empty image id")
        validate_path_segment(image_id, name)
        normalized.add(image_id)
    return normalized


def _validate_selected_ids(
    selected_image_ids: tuple[str, ...],
    *,
    active_image_ids: set[str],
) -> None:
    """Validate that all selected images are currently usable."""

    if len(selected_image_ids) < 2:
        raise ValueError("select_images requires at least two image ids")
    if len(set(selected_image_ids)) != len(selected_image_ids):
        raise ValueError("select_images image ids must be unique")
    for image_id in selected_image_ids:
        validate_path_segment(image_id, "selected_image_id")
    missing = sorted(set(selected_image_ids) - active_image_ids)
    if missing:
        raise ValueError(f"select_images chose inactive image ids: {missing}")
