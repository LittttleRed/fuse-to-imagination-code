"""CA-VQA source, reader, and registration tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from data.recipe import ca_vqa, spatial_interleave_reasoning
from data.recipe.ca_vqa.source import CAVQASource
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT
from data.recipe.registry import recipe_names
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.utils.json import canonical_json_bytes


def test_reader_strips_inline_options(ca_vqa_source_root: Path) -> None:
    """Normalize one local multichoice row into the shared task contract."""

    source = CAVQASource.from_path(ca_vqa_source_root)
    reader = ca_vqa.create_reader(source, batch_size=1)
    record = next(reader.read(source.resolve()))[0]
    manifest = SpatialInterleaveManifest.from_record(record)

    assert manifest.question == "Where is the chair relative to the table?"
    assert manifest.options == {"A": "left", "B": "right"}
    assert manifest.answer == "B"
    assert len(manifest.images) == 2


def test_source_accepts_manifest_bound_processed_subset(
    ca_vqa_source_root: Path,
) -> None:
    """Bind a derived JSONL to the immutable prepared source manifest."""

    records = ca_vqa_source_root / "records.jsonl"
    selected = ca_vqa_source_root / "processed/CA_VQA_first_round_1of9.jsonl"
    selected.write_bytes(records.read_bytes())
    payload = selected.read_bytes()
    manifest = {
        "dataset": "CA-VQA",
        "format": "first_round/uniform_hash_sample/v1",
        "source_index": {
            "byte_size": records.stat().st_size,
            "file": records.relative_to(ca_vqa_source_root).as_posix(),
            "sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
        },
        "selected_index": {
            "byte_size": len(payload),
            "file": selected.relative_to(ca_vqa_source_root).as_posix(),
            "records": 1,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    selected.with_suffix(".manifest.json").write_bytes(canonical_json_bytes(manifest))

    source = CAVQASource.from_path(selected)

    assert source.selection_file == "processed/CA_VQA_first_round_1of9.jsonl"
    assert "ca_vqa" in recipe_names()
    assert ca_vqa.transform_names() == (spatial_interleave_reasoning.transform_names())


def test_build_spec_binds_selected_index(ca_vqa_source_root: Path) -> None:
    """Record the exact local selection in immutable build provenance."""

    source = CAVQASource.from_path(ca_vqa_source_root)
    spec = ca_vqa.build_spec(
        source,
        (),
        code_revision="b" * 40,
        target_bytes=1024,
    )

    assert spec.dataset_id == "ca_vqa"
    mapping = spec.inputs[0].mappings[0]
    assert mapping["selection_index"] == "records.jsonl"
    assert tuple(mapping["tasks"]) == ("binary", "cardinality", "multichoice")


def test_published_index_omits_qa_but_reader_restores_from_downloaded_source(
    ca_vqa_source_root: Path,
) -> None:
    """A public selection contains only locators, while local QA stays usable."""

    root = ca_vqa_source_root
    processed = root / "processed"
    source_row = json.loads((root / "records.jsonl").read_text())
    locator = {
        key: source_row[key]
        for key in ("id", "task", "image_count", "images", "source")
    }
    payload = canonical_json_bytes(locator)
    index_path = processed / "CA-VQA.jsonl"
    index_path.write_bytes(payload)
    manifest = {
        "dataset": "CA-VQA",
        "format": PUBLISHED_INDEX_FORMAT,
        "index": {
            "byte_size": len(payload),
            "file": "processed/CA-VQA.jsonl",
            "records": 1,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "media": [],
        "required_files": [],
    }
    manifest["revision"] = hashlib.sha256(
        canonical_json_bytes(manifest, trailing_newline=False)
    ).hexdigest()
    (processed / "CA-VQA.manifest.json").write_bytes(canonical_json_bytes(manifest))

    redacted = json.loads(index_path.read_text())
    assert set(redacted) == {"id", "task", "image_count", "images", "source"}
    source = CAVQASource.from_path(root)
    record = next(ca_vqa.create_reader(source, batch_size=1).read(source.resolve()))[0]
    task = SpatialInterleaveManifest.from_record(record)
    assert task.question == "Where is the chair relative to the table?"
    assert task.options == {"A": "left", "B": "right"}
    assert task.answer == "B"
