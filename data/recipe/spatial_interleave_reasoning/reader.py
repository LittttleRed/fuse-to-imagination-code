"""Canonical reader for spatial interleave reasoning JSONL sources."""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.spatial_interleave_reasoning.source import (
    SpatialInterleaveJsonlSource,
)
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.media import mime_type_from_extension


class SpatialInterleaveJsonlReader(SourceReader[ProcessedRecord]):
    """Stream canonical records from a local spatial interleave JSONL source."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded records in JSONL order."""

        source = self.source
        if not isinstance(source, SpatialInterleaveJsonlSource):
            raise TypeError("SpatialInterleaveJsonlReader requires its source type")
        records_path = root.expanduser().resolve() / source.records_name
        batch: list[ProcessedRecord] = []
        record_index = 0
        with records_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise DatasetProcessingError(
                        f"records.jsonl line {line_number} must be a JSON object"
                    )
                batch.append(
                    _processed_record(
                        value,
                        source_root=root.expanduser().resolve(),
                        source_file=source.records_name,
                        source_row=line_number - 1,
                        record_index=record_index,
                    )
                )
                record_index += 1
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
        if batch:
            yield tuple(batch)


def _processed_record(
    row: Mapping[str, Any],
    *,
    source_root: Path,
    source_file: str,
    source_row: int,
    record_index: int,
) -> ProcessedRecord:
    """Convert one JSON object into the canonical build-time record."""

    question = _required_text(row, "question")
    answer = _required_text(row, "answer")
    subset = _optional_text(row, "subset") or "default"
    split = _optional_text(row, "split") or "train"
    record_id = _optional_text(row, "id") or f"{record_index:08d}"
    options = _optional_string_mapping(row.get("options"), "options")
    source_metadata = _optional_mapping(row.get("metadata"), "metadata")
    key_objects = _optional_object_sequence(
        row.get("key_objects", row.get("objects")),
        "key_objects",
    )

    images_payload = row.get("images")
    if not isinstance(images_payload, Sequence) or isinstance(
        images_payload,
        str | bytes | bytearray,
    ):
        raise DatasetProcessingError("images must be a JSON array")
    media: list[MediaInput] = []
    images: list[SpatialInterleaveImage] = []
    for index, item in enumerate(images_payload, start=1):
        if not isinstance(item, Mapping):
            raise DatasetProcessingError(f"images[{index - 1}] must be an object")
        media_input, image = _image_entry(source_root, item, index=index)
        media.append(media_input)
        images.append(image)

    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options=options,
        images=tuple(images),
        key_objects=key_objects,
        metadata={
            **dict(source_metadata),
            "source_file": source_file,
            "source_row": source_row,
        },
    )
    return ProcessedRecord(
        subset=subset,
        split=split,
        id=record_id,
        media=tuple(media),
        items=(
            RecordItem(type="text", role="user", text=question),
            *(
                RecordItem(
                    type="image",
                    role="user",
                    media_id=item.media_id,
                    media_role="understanding",
                )
                for item in images
            ),
        ),
        metadata={
            **dict(source_metadata),
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Mirror source fields into the existing Combine-BEV manifest contract."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": dict(manifest.options),
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "spatial_interleave_reasoning",
            "key_objects": [dict(item) for item in manifest.key_objects],
        },
    }


def _image_entry(
    source_root: Path,
    payload: Mapping[str, object],
    *,
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Parse one source image and return media plus manifest entry."""

    image_id = _optional_text(payload, "image_id") or str(index)
    media_id = _optional_text(payload, "media_id") or f"view_{index:03d}"
    logical_path = _portable_media_path(payload.get("path"))
    path = source_root.joinpath(*logical_path.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"image payload does not exist: {path}")
    extension = logical_path.suffix.lower().removeprefix(".")
    mime_type = _optional_text(payload, "mime_type") or mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(
            f"unsupported image extension for {logical_path.as_posix()}: {extension!r}"
        )
    metadata = _optional_mapping(payload.get("metadata"), "image metadata")
    return (
        MediaInput(
            media_id=media_id,
            extension=extension,
            mime_type=mime_type,
            payload=path,
        ),
        SpatialInterleaveImage(
            image_id=image_id,
            media_id=media_id,
            metadata={"path": logical_path.as_posix(), **dict(metadata)},
        ),
    )


def _required_text(row: Mapping[str, object], field: str) -> str:
    """Read one required non-empty string field."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"{field} must be a non-empty string")
    return value


def _optional_text(row: Mapping[str, object], field: str) -> str | None:
    """Read one optional non-empty string field."""

    value = row.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"{field} must be a non-empty string when set")
    return value


def _optional_mapping(value: object, name: str) -> Mapping[str, object]:
    """Read one optional JSON object."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise DatasetProcessingError(f"{name} must be a JSON object")
    return value


def _optional_string_mapping(value: object, name: str) -> Mapping[str, str]:
    """Read one optional mapping of strings to strings."""

    mapping = _optional_mapping(value, name)
    for key, item in mapping.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise DatasetProcessingError(f"{name} must map strings to strings")
    return mapping  # type: ignore[return-value]


def _optional_object_sequence(
    value: object,
    name: str,
) -> tuple[Mapping[str, object], ...]:
    """Read one optional array of object metadata."""

    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise DatasetProcessingError(f"{name} must be a JSON array")
    items: list[Mapping[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise DatasetProcessingError(f"{name}[{index}] must be a JSON object")
        items.append(item)
    return tuple(items)


def _portable_media_path(value: object) -> PurePosixPath:
    """Validate one source-relative media path."""

    if not isinstance(value, str) or not value:
        raise DatasetProcessingError("image path must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe image path: {value}")
    return path
