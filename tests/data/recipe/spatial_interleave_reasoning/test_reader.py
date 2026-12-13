"""Tests for the spatial interleave JSONL reader."""

from __future__ import annotations

import json
from pathlib import Path

from data.combine_bev.contracts.manifest import COMBINE_BEV_METADATA_KEY
from data.recipe.spatial_interleave_reasoning.reader import (
    SpatialInterleaveJsonlReader,
)
from data.recipe.spatial_interleave_reasoning.source import (
    SpatialInterleaveJsonlSource,
)
from data.spatial_interleave import SPATIAL_INTERLEAVE_METADATA_KEY


def _source_root(tmp_path: Path) -> Path:
    """Create a minimal local JSONL source with two image payloads."""

    image_root = tmp_path / "images"
    image_root.mkdir()
    (image_root / "left.jpg").write_bytes(b"left")
    (image_root / "right.jpg").write_bytes(b"right")
    record = {
        "id": "sample_0001",
        "question": "Where is the chair from image 2?",
        "answer": "left",
        "options": {"A": "left", "B": "right"},
        "images": [
            {"image_id": "1", "path": "images/left.jpg"},
            {"image_id": "2", "path": "images/right.jpg"},
        ],
        "key_objects": [{"name": "chair"}],
    }
    (tmp_path / "records.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_reader_maps_jsonl_to_canonical_record(tmp_path: Path) -> None:
    """Map local source rows into ProcessedRecord plus dual manifests."""

    root = _source_root(tmp_path)
    source = SpatialInterleaveJsonlSource.from_path(root)
    reader = SpatialInterleaveJsonlReader(source, batch_size=2)

    batches = list(reader.read(source.resolve(root)))

    assert len(batches) == 1
    record = batches[0][0]
    assert record.record_id == "default/train/sample_0001"
    assert [media.media_id for media in record.media] == ["view_001", "view_002"]
    assert SPATIAL_INTERLEAVE_METADATA_KEY in record.metadata
    assert COMBINE_BEV_METADATA_KEY in record.metadata
    spatial = record.metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert spatial["key_objects"] == [{"name": "chair"}]


def test_source_revision_tracks_media_payloads(tmp_path: Path) -> None:
    """Bind local source provenance to referenced media bytes."""

    root = _source_root(tmp_path)
    first = SpatialInterleaveJsonlSource.from_path(root)

    (root / "images" / "right.jpg").write_bytes(b"changed")
    second = SpatialInterleaveJsonlSource.from_path(root)

    assert first.revision != second.revision
