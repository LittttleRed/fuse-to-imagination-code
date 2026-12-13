"""Key-object point contracts shared by Combine-BEV planning stages."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from data.utils.path import validate_path_segment


_OBJECT_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
MAX_KEY_OBJECTS = 32


@dataclass(frozen=True)
class PlannerKeyObject:
    """One normalized object point attached to a selected planner image."""

    image_id: str
    object_name: str
    point_xy: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate image identity, canonical name, and normalized coordinates."""

        validate_path_segment(self.image_id, "key_object.image_id")
        if not self.object_name or len(self.object_name) > 64:
            raise ValueError("key_object.object_name must contain 1 to 64 characters")
        if _OBJECT_NAME_PATTERN.fullmatch(self.object_name) is None:
            raise ValueError("key_object.object_name must be canonical snake_case")
        if len(self.point_xy) != 2:
            raise ValueError("key_object.point_xy must contain exactly two coordinates")
        for coordinate in self.point_xy:
            if type(coordinate) is not int or not 0 <= coordinate <= 1000:
                raise ValueError(
                    "key_object.point_xy coordinates must be integers in [0, 1000]"
                )

    def to_dict(self) -> dict[str, object]:
        """Return the canonical planner JSON representation."""

        return {
            "image_id": self.image_id,
            "object_name": self.object_name,
            "point_xy": list(self.point_xy),
        }


def validate_key_object_coverage(
    key_objects: Sequence[PlannerKeyObject],
    selected_image_ids: Sequence[str],
) -> None:
    """Require bounded, unique annotations covering every selected image."""

    if not key_objects:
        raise ValueError("select_images requires a non-empty key_objects array")
    if len(key_objects) > MAX_KEY_OBJECTS:
        raise ValueError(f"key_objects must contain at most {MAX_KEY_OBJECTS} items")
    if len(set(key_objects)) != len(key_objects):
        raise ValueError("key_objects must not contain duplicate annotations")

    selected_set = set(selected_image_ids)
    referenced_set = {key_object.image_id for key_object in key_objects}
    unknown = sorted(referenced_set - selected_set)
    if unknown:
        raise ValueError(f"key_objects reference unselected image ids: {unknown}")
    missing = [
        image_id for image_id in selected_image_ids if image_id not in referenced_set
    ]
    if missing:
        raise ValueError(f"key_objects do not cover selected image ids: {missing}")
