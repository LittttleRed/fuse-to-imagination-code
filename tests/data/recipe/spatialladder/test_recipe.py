"""SpatialLadder source, reader, and registration tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data.pipeline.error import SourceValidationError
from data.recipe import spatial_interleave_reasoning, spatialladder
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT
from data.recipe.registry import recipe_names
from data.recipe.spatialladder.constants import SPATIALLADDER_SUPPORTED_QUESTION_TYPES
from data.recipe.spatialladder.source import SpatialLadderSource
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.utils.json import canonical_json_bytes


def test_reader_maps_options_and_eight_views(spatialladder_source_root: Path) -> None:
    """Map one selected source row to the shared canonical record."""

    source = SpatialLadderSource.from_path(spatialladder_source_root)
    reader = spatialladder.create_reader(source, batch_size=2)
    record = next(reader.read(source.resolve()))[0]
    manifest = SpatialInterleaveManifest.from_record(record)

    assert record.record_id == "spatialladder/train/question-00000007"
    assert manifest.options == {"A": "left", "B": "right"}
    assert len(manifest.images) == 8


def test_source_accepts_manifest_bound_processed_subset(
    spatialladder_source_root: Path,
) -> None:
    """Bind a derived JSONL without weakening the canonical source policy."""

    processed = spatialladder_source_root / "processed"
    source_index = processed / "SpatialLadder_8view_mv_selection.jsonl"
    selected = processed / "SpatialLadder_first_round_1of9.jsonl"
    selected.write_bytes(source_index.read_bytes())
    payload = selected.read_bytes()
    manifest = {
        "dataset": "SpatialLadder",
        "format": "first_round/uniform_hash_sample/v1",
        "source_index": {
            "byte_size": source_index.stat().st_size,
            "file": source_index.relative_to(spatialladder_source_root).as_posix(),
            "sha256": hashlib.sha256(source_index.read_bytes()).hexdigest(),
        },
        "selected_index": {
            "byte_size": len(payload),
            "file": selected.relative_to(spatialladder_source_root).as_posix(),
            "records": 1,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    selected.with_suffix(".manifest.json").write_bytes(canonical_json_bytes(manifest))

    source = SpatialLadderSource.from_path(selected)

    assert source.selection_file == "processed/SpatialLadder_first_round_1of9.jsonl"
    assert "spatialladder" in recipe_names()
    assert spatialladder.transform_names() == (
        spatial_interleave_reasoning.transform_names()
    )


def test_build_spec_binds_selected_index(spatialladder_source_root: Path) -> None:
    """Record the exact selection path in immutable build provenance."""

    source = SpatialLadderSource.from_path(spatialladder_source_root)
    spec = spatialladder.build_spec(
        source,
        (),
        code_revision="a" * 40,
        target_bytes=1024,
    )

    assert spec.dataset_id == "spatialladder"
    mapping = spec.inputs[0].mappings[0]
    assert mapping["selection_index"] == (
        "processed/SpatialLadder_8view_mv_selection.jsonl"
    )
    assert mapping["question_types"] == (
        "object count",
        "relative direction",
        "relative distance",
    )


def test_published_selection_records_expanded_task_policy(
    spatialladder_source_root: Path,
) -> None:
    """The public combined index must not inherit the old three-task label."""

    root = spatialladder_source_root
    index = root / "processed/SpatialLadder.jsonl"
    index.write_bytes(
        (root / "processed/SpatialLadder_8view_mv_selection.jsonl").read_bytes()
    )
    payload = index.read_bytes()
    manifest = {
        "dataset": "SpatialLadder",
        "format": PUBLISHED_INDEX_FORMAT,
        "index": {
            "byte_size": len(payload),
            "file": "processed/SpatialLadder.jsonl",
            "records": 1,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "media": [],
        "required_files": [],
    }
    unsigned = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["revision"] = hashlib.sha256(unsigned).hexdigest()
    (root / "processed/SpatialLadder.manifest.json").write_bytes(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    )

    source = SpatialLadderSource.from_path(root)
    spec = spatialladder.build_spec(
        source, (), code_revision="a" * 40, target_bytes=1024
    )
    mapping = spec.inputs[0].mappings[0]
    assert mapping["format"] == PUBLISHED_INDEX_FORMAT
    assert set(mapping["question_types"]) == set(SPATIALLADDER_SUPPORTED_QUESTION_TYPES)


def _published_selection_with_numeric_answer(root: Path) -> Path:
    """Add a numeric task to a manifest-bound published selection."""

    raw_path = root / "spld_spatial_data.jsonl"
    absolute = {
        **json.loads(raw_path.read_text()),
        "question_id": 8,
        "question": "What is the distance between the chair and table in meters?",
        "question_type": "absolute distance",
        "options": None,
        "answer": "3.1",
    }
    with raw_path.open("ab") as stream:
        stream.write(canonical_json_bytes(absolute))
    index = root / "processed/SpatialLadder.jsonl"
    relative = json.loads(
        (root / "processed/SpatialLadder_8view_mv_selection.jsonl").read_text()
    )
    numeric = {
        "question_id": 8,
        "source_row": 1,
        "data_type": "multi_view",
        "question_type": "absolute distance",
        "image_count": 8,
    }
    payload = canonical_json_bytes(relative) + canonical_json_bytes(numeric)
    index.write_bytes(payload)
    media = []
    for image in sorted((root / "images/scene").glob("*.jpg")):
        data = image.read_bytes()
        media.append(
            {
                "path": image.relative_to(root).as_posix(),
                "byte_size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest = {
        "dataset": "SpatialLadder",
        "format": PUBLISHED_INDEX_FORMAT,
        "index": {
            "byte_size": len(payload),
            "file": "processed/SpatialLadder.jsonl",
            "records": 2,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "media": media,
        "required_files": [],
    }
    unsigned = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["revision"] = hashlib.sha256(unsigned).hexdigest()
    index.with_suffix(".manifest.json").write_bytes(canonical_json_bytes(manifest))
    return index


def test_published_selection_preserves_numeric_answers_and_options(
    spatialladder_source_root: Path,
) -> None:
    """Read numeric answers and options from the published task selection."""

    index = _published_selection_with_numeric_answer(spatialladder_source_root)
    source = SpatialLadderSource.from_path(index)
    root = source.resolve(strict=True)
    records = [
        record
        for batch in spatialladder.create_reader(source, batch_size=1).read(root)
        for record in batch
    ]
    assert [record.id for record in records] == [
        "question-00000007",
        "question-00000008",
    ]
    relative, absolute = map(SpatialInterleaveManifest.from_record, records)
    assert relative.options == {"A": "left", "B": "right"}
    assert absolute.options == {}
    assert absolute.answer == "3.1"
    assert len(absolute.images) == 8
    spec = spatialladder.build_spec(
        source, (), code_revision="a" * 40, target_bytes=1024
    )
    assert spec.inputs[0].mappings[0]["question_types"] == (
        SPATIALLADDER_SUPPORTED_QUESTION_TYPES
    )
    assert spec.inputs[0].mappings[0]["format"] == PUBLISHED_INDEX_FORMAT


def test_published_selection_rejects_index_tampering(
    spatialladder_source_root: Path,
) -> None:
    """Keep the published selection content-bound after preparation."""

    index = _published_selection_with_numeric_answer(spatialladder_source_root)
    index.write_bytes(
        index.read_bytes().replace(b'"question_id":8', b'"question_id":9')
    )
    with pytest.raises(SourceValidationError, match="bytes changed"):
        SpatialLadderSource.from_path(index)


def test_published_selection_strictly_checks_media(
    spatialladder_source_root: Path,
) -> None:
    """Catch media modifications independently from the selection manifest."""

    index = _published_selection_with_numeric_answer(spatialladder_source_root)
    source = SpatialLadderSource.from_path(index)
    image = spatialladder_source_root / "images/scene/frame-0.jpg"
    image.write_bytes(b"x" * image.stat().st_size)
    with pytest.raises(SourceValidationError, match="checksum changed"):
        source.resolve(strict=True)
