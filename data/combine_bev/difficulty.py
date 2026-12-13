"""Canonical spatial-reasoning difficulty metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from data.pipeline.record import ProcessedRecord
from data.utils.json import normalize_json


SPATIAL_DIFFICULTY_METADATA_KEY: Final[str] = "spatial_difficulty"
SPATIAL_DIFFICULTY_SCHEMA: Final[str] = "spatial_interleave/difficulty/v1"

SpatialDifficultyLabel = Literal[
    "two_view_easy",
    "two_view_medium",
    "two_view_hard",
    "multi_view",
]
_SPATIAL_DIFFICULTY_LABELS: Final[frozenset[str]] = frozenset(
    {"two_view_easy", "two_view_medium", "two_view_hard", "multi_view"}
)


@dataclass(frozen=True, slots=True)
class SpatialDifficulty:
    """One source-view difficulty classification with auditable evidence."""

    label: SpatialDifficultyLabel
    source_image_count: int
    camera_forward_angle_degrees: float | None = None

    def __post_init__(self) -> None:
        """Validate that the label, source count, and angle agree."""

        if self.label not in _SPATIAL_DIFFICULTY_LABELS:
            raise ValueError(f"unsupported spatial difficulty label: {self.label}")
        if type(self.source_image_count) is not int or self.source_image_count < 2:
            raise ValueError("source_image_count must be an integer of at least two")
        if self.source_image_count == 2:
            if self.label == "multi_view":
                raise ValueError("two-image records cannot use the multi_view label")
            angle = self.camera_forward_angle_degrees
            if angle is None or not math.isfinite(angle) or not 0.0 <= angle <= 180.0:
                raise ValueError(
                    "two-view difficulty requires a finite camera angle in [0, 180]"
                )
            object.__setattr__(self, "camera_forward_angle_degrees", round(angle, 6))
            return
        if self.label != "multi_view":
            raise ValueError("records with at least three images must use multi_view")
        if self.camera_forward_angle_degrees is not None:
            raise ValueError(
                "multi_view records do not carry one pairwise camera angle"
            )

    def to_dict(self) -> dict[str, object]:
        """Return the stable record metadata representation."""

        return {
            "schema_version": SPATIAL_DIFFICULTY_SCHEMA,
            "label": self.label,
            "source_image_count": self.source_image_count,
            "camera_forward_angle_degrees": self.camera_forward_angle_degrees,
            "policy": (
                "source_image_count_gte_3/v1"
                if self.label == "multi_view"
                else "frozen_source_camera_forward_angle_3d/v1"
            ),
        }


def classify_spatial_difficulty(
    *,
    source_image_count: int,
    camera_context: Mapping[str, object] | None,
) -> SpatialDifficulty:
    """Classify source views using count and the frozen two-camera directions."""

    if type(source_image_count) is not int or source_image_count < 2:
        raise ValueError("source_image_count must be an integer of at least two")
    if source_image_count >= 3:
        return SpatialDifficulty(
            label="multi_view",
            source_image_count=source_image_count,
        )
    if not isinstance(camera_context, Mapping):
        raise TypeError("two-view difficulty requires camera_context as an object")
    images = camera_context.get("images")
    if not isinstance(images, Sequence) or isinstance(
        images,
        str | bytes | bytearray,
    ):
        raise TypeError("camera_context.images must be an array")
    if len(images) != 2:
        raise ValueError("two-view camera_context must contain exactly two images")
    forwards = tuple(
        _forward_vector(item, index=index) for index, item in enumerate(images)
    )
    angle = _vector_angle_degrees(forwards[0], forwards[1])
    if angle < 60.0:
        label: SpatialDifficultyLabel = "two_view_easy"
    elif angle <= 90.0:
        label = "two_view_medium"
    else:
        label = "two_view_hard"
    return SpatialDifficulty(
        label=label,
        source_image_count=source_image_count,
        camera_forward_angle_degrees=angle,
    )


def with_spatial_difficulty(
    record: ProcessedRecord,
    difficulty: SpatialDifficulty,
) -> ProcessedRecord:
    """Return one record carrying canonical top-level difficulty metadata."""

    if not isinstance(difficulty, SpatialDifficulty):
        raise TypeError("difficulty must be SpatialDifficulty")
    metadata = normalize_json(record.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")
    next_metadata = dict(metadata)
    next_metadata[SPATIAL_DIFFICULTY_METADATA_KEY] = difficulty.to_dict()
    return replace(record, metadata=next_metadata)


def _forward_vector(value: object, *, index: int) -> tuple[float, float, float]:
    """Parse and normalize one camera forward vector from persisted context."""

    if not isinstance(value, Mapping):
        raise TypeError(f"camera_context.images[{index}] must be an object")
    forward = value.get("forward_xyz")
    if not isinstance(forward, Mapping):
        raise TypeError(f"camera_context.images[{index}].forward_xyz must be an object")
    components: list[float] = []
    for axis in ("x", "y", "z"):
        component = forward.get(axis)
        if isinstance(component, bool) or not isinstance(component, int | float):
            raise TypeError(
                f"camera_context.images[{index}].forward_xyz.{axis} must be numeric"
            )
        parsed = float(component)
        if not math.isfinite(parsed):
            raise ValueError(
                f"camera_context.images[{index}].forward_xyz.{axis} must be finite"
            )
        components.append(parsed)
    norm = math.sqrt(sum(component * component for component in components))
    if norm <= 1e-8:
        raise ValueError(f"camera_context.images[{index}].forward_xyz must be nonzero")
    return (
        components[0] / norm,
        components[1] / norm,
        components[2] / norm,
    )


def _vector_angle_degrees(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    """Return the unsigned 3D angle between two normalized vectors."""

    cosine = sum(a * b for a, b in zip(left, right, strict=True))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
