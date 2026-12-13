"""Portable manifests for spatial interleave reasoning records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from data.pipeline.record import ProcessedRecord
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


SPATIAL_INTERLEAVE_METADATA_KEY = "spatial_interleave"
SOURCE_MANIFEST_SCHEMA = "spatial_interleave/source_manifest/v1"
DERIVED_METADATA_KEY = "derived"
STATIC_SCENE_COMPATIBILITY_KEY = "static_scene_compatibility"
STATIC_SCENE_COMPATIBILITY_SCHEMA = "spatial_interleave/static_scene_compatibility/v1"
TARGET_VIEW_KEY = "target_view"
INTERLEAVE_REASONING_KEY = "interleave_reasoning"


@dataclass(frozen=True)
class SpatialInterleaveImage:
    """One ordered source image available to spatial reasoning providers."""

    image_id: str
    media_id: str
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate image identity and freeze portable metadata."""

        validate_path_segment(self.image_id, "image_id")
        validate_path_segment(self.media_id, "media_id")
        metadata = freeze_json(self.metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("image metadata must be a JSON object")
        object.__setattr__(self, "metadata", metadata)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "image_id": self.image_id,
            "media_id": self.media_id,
            "metadata": normalize_json(self.metadata),
        }


@dataclass(frozen=True)
class SpatialInterleaveManifest:
    """Question, answer, and ordered views for spatial interleave reasoning."""

    question: str
    answer: str
    images: tuple[SpatialInterleaveImage, ...]
    options: Mapping[str, str] = field(default_factory=dict)
    key_objects: tuple[Mapping[str, object], ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate task fields, source images, and optional object hints."""

        if not self.question:
            raise ValueError("question must not be empty")
        if not self.answer:
            raise ValueError("answer must not be empty")
        if len(self.images) < 2:
            raise ValueError("spatial interleave records require at least two images")

        image_ids = [image.image_id for image in self.images]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("image_id values must be unique")

        options = _freeze_string_mapping(self.options, "options")
        key_objects = tuple(
            _freeze_object_mapping(item, f"key_objects[{index}]")
            for index, item in enumerate(self.key_objects)
        )
        metadata = freeze_json(self.metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("task metadata must be a JSON object")
        object.__setattr__(self, "options", options)
        object.__setattr__(self, "key_objects", key_objects)
        object.__setattr__(self, "metadata", metadata)

    @classmethod
    def from_record(cls, record: ProcessedRecord) -> SpatialInterleaveManifest:
        """Parse and validate a spatial manifest from a canonical record."""

        payload = record.metadata.get(SPATIAL_INTERLEAVE_METADATA_KEY)
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"record metadata requires {SPATIAL_INTERLEAVE_METADATA_KEY!r}"
            )

        schema_version = _require_str(payload, "schema_version")
        if schema_version != SOURCE_MANIFEST_SCHEMA:
            raise ValueError(f"unsupported spatial interleave schema: {schema_version}")

        images = _parse_images(payload.get("images"))
        available_media = {media.media_id for media in record.media}
        for image in images:
            if image.media_id not in available_media:
                raise ValueError(
                    f"source image {image.image_id!r} references unknown "
                    f"media_id: {image.media_id}"
                )

        return cls(
            question=_require_str(payload, "question"),
            answer=_require_str(payload, "answer"),
            options=_optional_string_mapping(payload.get("options"), "options"),
            images=images,
            key_objects=_optional_object_sequence(
                payload.get("key_objects"),
                "key_objects",
            ),
            metadata=_optional_mapping(payload.get("metadata"), "metadata"),
        )

    def to_metadata(self) -> dict[str, object]:
        """Return the portable metadata payload for this manifest."""

        return {
            "schema_version": SOURCE_MANIFEST_SCHEMA,
            "question": self.question,
            "answer": self.answer,
            "options": normalize_json(self.options),
            "images": [image.to_dict() for image in self.images],
            "key_objects": [normalize_json(item) for item in self.key_objects],
            "metadata": normalize_json(self.metadata),
        }


def _require_str(payload: Mapping[str, object], key: str) -> str:
    """Read one non-empty string field from a JSON object."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _optional_mapping(value: object, name: str) -> Mapping[str, object]:
    """Normalize one optional JSON object field."""

    if value is None:
        return {}
    normalized = freeze_json(value)
    if not isinstance(normalized, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return normalized


def _optional_string_mapping(value: object, name: str) -> Mapping[str, str]:
    """Normalize one optional JSON object whose keys and values are strings."""

    if value is None:
        return {}
    normalized = normalize_json(value)
    if not isinstance(normalized, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return _freeze_string_mapping(normalized, name)


def _freeze_string_mapping(
    value: Mapping[str, object],
    name: str,
) -> Mapping[str, str]:
    """Freeze one mapping whose keys and values must be strings."""

    normalized = freeze_json(value)
    if not isinstance(normalized, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    for key, item in normalized.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise TypeError(f"{name} must map strings to strings")
    return normalized


def _freeze_object_mapping(value: object, name: str) -> Mapping[str, object]:
    """Freeze one object-hint mapping."""

    normalized = freeze_json(value)
    if not isinstance(normalized, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return normalized


def _optional_object_sequence(
    value: object,
    name: str,
) -> tuple[Mapping[str, object], ...]:
    """Normalize one optional array of JSON objects."""

    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{name} must be a JSON array")
    return tuple(
        _freeze_object_mapping(item, f"{name}[{index}]")
        for index, item in enumerate(value)
    )


def _parse_images(value: object) -> tuple[SpatialInterleaveImage, ...]:
    """Parse ordered source image declarations from manifest JSON."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError("images must be a JSON array")

    images: list[SpatialInterleaveImage] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f"images[{index}] must be a JSON object")
        images.append(
            SpatialInterleaveImage(
                image_id=_require_str(item, "image_id"),
                media_id=_require_str(item, "media_id"),
                metadata=_optional_mapping(item.get("metadata"), "image metadata"),
            )
        )
    return tuple(images)
