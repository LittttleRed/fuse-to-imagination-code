"""Tests for Combine-BEV source manifests."""

from __future__ import annotations

import pytest

from data.combine_bev import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA,
    CombineBevManifest,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem


def _record(metadata: dict[str, object]) -> ProcessedRecord:
    """Build one canonical record with two source images."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput(
                media_id="m0",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"left",
            ),
            MediaInput(
                media_id="m1",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"right",
            ),
        ),
        items=(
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
            RecordItem(type="text", role="user", text="Where is the chair?"),
        ),
        metadata=metadata,
    )


def test_manifest_parses_valid_record() -> None:
    """Parse ordered task fields and source image references."""

    record = _record(
        {
            COMBINE_BEV_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "A",
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "m1"},
                ],
                "metadata": {"question_type": "msr"},
            }
        }
    )

    manifest = CombineBevManifest.from_record(record)

    assert manifest.question == "Where is the chair?"
    assert manifest.answer == "A"
    assert manifest.options == {"A": "left", "B": "right"}
    assert [image.image_id for image in manifest.images] == ["1", "2"]
    assert manifest.to_metadata()["schema_version"] == SOURCE_MANIFEST_SCHEMA


def test_manifest_rejects_unknown_media_reference() -> None:
    """Reject manifests that cannot be resolved against record media."""

    record = _record(
        {
            COMBINE_BEV_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "A",
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "missing"},
                ],
            }
        }
    )

    with pytest.raises(ValueError, match="unknown media_id"):
        CombineBevManifest.from_record(record)


def test_manifest_requires_at_least_two_images() -> None:
    """Reject source records that cannot support multi-view reasoning."""

    record = _record(
        {
            COMBINE_BEV_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "A",
                "images": [{"image_id": "1", "media_id": "m0"}],
            }
        }
    )

    with pytest.raises(ValueError, match="at least two images"):
        CombineBevManifest.from_record(record)
