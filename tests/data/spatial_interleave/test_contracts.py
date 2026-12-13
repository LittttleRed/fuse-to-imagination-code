"""Tests for spatial interleave source manifests."""

from __future__ import annotations

import pytest

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
)


def _record(metadata: dict[str, object]) -> ProcessedRecord:
    """Build one canonical spatial interleave test record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m0", "jpg", "image/jpeg", b"left"),
            MediaInput("m1", "jpg", "image/jpeg", b"right"),
        ),
        items=(
            RecordItem(type="text", role="user", text="Where is the chair?"),
            RecordItem(
                type="image",
                role="user",
                media_id="m0",
                media_role="understanding",
            ),
            RecordItem(
                type="image",
                role="user",
                media_id="m1",
                media_role="understanding",
            ),
        ),
        metadata=metadata,
    )


def test_manifest_parses_valid_record() -> None:
    """Parse ordered task fields, object hints, and source image references."""

    record = _record(
        {
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "left",
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "m1"},
                ],
                "key_objects": [{"name": "chair"}],
                "metadata": {"scene_id": "room"},
            }
        }
    )

    manifest = SpatialInterleaveManifest.from_record(record)

    assert manifest.question == "Where is the chair?"
    assert manifest.answer == "left"
    assert manifest.options == {"A": "left", "B": "right"}
    assert manifest.key_objects[0]["name"] == "chair"
    assert manifest.to_metadata()["schema_version"] == SOURCE_MANIFEST_SCHEMA


def test_manifest_rejects_unknown_media_reference() -> None:
    """Reject image manifests that cannot be resolved against record media."""

    record = _record(
        {
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "left",
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "missing"},
                ],
            }
        }
    )

    with pytest.raises(ValueError, match="unknown media_id"):
        SpatialInterleaveManifest.from_record(record)
