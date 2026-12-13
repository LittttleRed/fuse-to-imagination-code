"""Strict key-object point contracts for target-view planning."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from data.utils.digest import validate_sha256_digest
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


MAX_TARGET_VIEW_KEY_OBJECTS = 8
_OBJECT_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_RESPONSE_FIELDS = {"objects"}
_OBJECT_FIELDS = {"object_name", "image_id", "point_xy"}


@dataclass(frozen=True)
class TargetViewKeyObject:
    """One concrete scene-image object selected for viewpoint planning."""

    object_id: str
    object_name: str
    image_id: str
    point_xy: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate stable identity, scene-image reference, and normalized point."""

        validate_path_segment(self.object_id, "key_object.object_id")
        validate_path_segment(self.image_id, "key_object.image_id")
        if not self.object_name or len(self.object_name) > 64:
            raise ValueError("object_name must contain 1 to 64 characters")
        if _OBJECT_NAME_PATTERN.fullmatch(self.object_name) is None:
            raise ValueError("object_name must be canonical snake_case")
        if len(self.point_xy) != 2:
            raise ValueError("point_xy must contain exactly two coordinates")
        if any(
            type(value) is not int or not 0 <= value <= 1000 for value in self.point_xy
        ):
            raise ValueError("point_xy coordinates must be integers in [0, 1000]")

    def to_dict(self) -> dict[str, object]:
        """Return the portable key-object representation."""

        return {
            "object_id": self.object_id,
            "object_name": self.object_name,
            "image_id": self.image_id,
            "point_xy_normalized_1000": list(self.point_xy),
        }


@dataclass(frozen=True)
class TargetViewKeyObjectSelection:
    """One validated annotation-VLM selection with prompt provenance."""

    objects: tuple[TargetViewKeyObject, ...]
    image_ids: tuple[str, ...]
    prompt_version: str
    prompt_sha256: str
    response: Mapping[str, object] = field(repr=False)

    def __post_init__(self) -> None:
        """Validate image coverage, object bounds, and immutable response JSON."""

        if not self.image_ids:
            raise ValueError("image_ids must not be empty")
        if len(self.image_ids) != len(set(self.image_ids)):
            raise ValueError("image_ids must be unique")
        for image_id in self.image_ids:
            validate_path_segment(image_id, "image_id")
        if len(self.objects) > MAX_TARGET_VIEW_KEY_OBJECTS:
            raise ValueError(
                f"objects must contain at most {MAX_TARGET_VIEW_KEY_OBJECTS} items"
            )
        object_ids = [item.object_id for item in self.objects]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("object_id values must be unique")
        unknown = sorted({item.image_id for item in self.objects} - set(self.image_ids))
        if unknown:
            raise ValueError(f"key objects reference unknown scene images: {unknown}")
        if not isinstance(self.prompt_version, str) or not self.prompt_version:
            raise ValueError("prompt_version must be a non-empty string")
        validate_sha256_digest(self.prompt_sha256, "prompt_sha256")
        response = freeze_json(self.response)
        if not isinstance(response, Mapping):
            raise TypeError("response must be a JSON object")
        object.__setattr__(self, "response", response)

    def to_dict(self) -> dict[str, object]:
        """Return a sidecar-ready selection representation."""

        return {
            "schema_version": "target_view/key_objects/v3",
            "image_ids": list(self.image_ids),
            "prompt": {
                "version": self.prompt_version,
                "sha256": self.prompt_sha256,
            },
            "objects": [item.to_dict() for item in self.objects],
            "raw_response": normalize_json(self.response),
        }


def parse_target_view_key_objects(
    payload: Mapping[str, object],
    *,
    image_ids: Sequence[str],
    max_objects: int,
) -> tuple[TargetViewKeyObject, ...]:
    """Parse one exact annotation-VLM response without dropping invalid items."""

    if set(payload) != _RESPONSE_FIELDS:
        raise ValueError("key-object response must contain exactly the objects field")
    if (
        type(max_objects) is not int
        or not 1 <= max_objects <= MAX_TARGET_VIEW_KEY_OBJECTS
    ):
        raise ValueError(
            f"max_objects must be between 1 and {MAX_TARGET_VIEW_KEY_OBJECTS}"
        )
    valid_image_ids = tuple(image_ids)
    if not valid_image_ids or len(valid_image_ids) != len(set(valid_image_ids)):
        raise ValueError("image_ids must be non-empty and unique")
    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, Sequence) or isinstance(
        raw_objects,
        str | bytes | bytearray,
    ):
        raise TypeError("objects must be a JSON array")
    if len(raw_objects) > max_objects:
        raise ValueError(f"objects must contain at most {max_objects} items")

    name_counts: dict[str, int] = {}
    objects: list[TargetViewKeyObject] = []
    annotations: set[tuple[str, str, tuple[int, int]]] = set()
    for index, item in enumerate(raw_objects):
        if not isinstance(item, Mapping):
            raise TypeError(f"objects[{index}] must be a JSON object")
        if set(item) != _OBJECT_FIELDS:
            raise ValueError(
                f"objects[{index}] must contain exactly {sorted(_OBJECT_FIELDS)!r}"
            )
        object_name = _required_string(item, "object_name", index=index)
        if _OBJECT_NAME_PATTERN.fullmatch(object_name) is None:
            raise ValueError(f"objects[{index}].object_name must be snake_case")
        image_id = _required_string(item, "image_id", index=index)
        if image_id not in valid_image_ids:
            raise ValueError(
                f"objects[{index}].image_id references unknown scene image: {image_id}"
            )
        point_xy = _normalized_point(item.get("point_xy"), index=index)
        annotation = (object_name, image_id, point_xy)
        if annotation in annotations:
            raise ValueError(f"objects[{index}] duplicates an earlier annotation")
        annotations.add(annotation)
        name_counts[object_name] = name_counts.get(object_name, 0) + 1
        objects.append(
            TargetViewKeyObject(
                object_id=f"{object_name}-{name_counts[object_name]:02d}",
                object_name=object_name,
                image_id=image_id,
                point_xy=point_xy,
            )
        )
    return tuple(objects)


def _required_string(
    payload: Mapping[str, object],
    key: str,
    *,
    index: int,
) -> str:
    """Read one required non-empty object-selection string."""

    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"objects[{index}].{key} must be a non-empty string")
    return value.strip()


def _normalized_point(value: object, *, index: int) -> tuple[int, int]:
    """Parse one strict normalized integer point."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"objects[{index}].point_xy must be a JSON array")
    if len(value) != 2:
        raise ValueError(f"objects[{index}].point_xy must contain two coordinates")
    point = tuple(value)
    if any(type(coordinate) is not int for coordinate in point):
        raise TypeError(f"objects[{index}].point_xy coordinates must be integers")
    if any(not 0 <= coordinate <= 1000 for coordinate in point):
        raise ValueError(f"objects[{index}].point_xy must be within [0, 1000]")
    return point[0], point[1]
