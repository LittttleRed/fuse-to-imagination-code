"""Tests for auditable SpatialLadder eight-view MV preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.datasets.spatialladder.prepare import (
    EXCLUDED_FILENAME,
    MANIFEST_FILENAME,
    REPORT_FILENAME,
    SELECTION_FILENAME,
    prepare,
)


def _record(
    question_id: int,
    *,
    data_type: str,
    question_type: str,
    image_count: int,
) -> dict[str, object]:
    """Build one compact SpatialLadder-shaped source record."""

    options: list[str] | None = ["A. left", "B. right"]
    answer = "A"
    if question_type == "object count":
        options = None
        answer = "2"
    return {
        "question_id": question_id,
        "question": f"Question {question_id}?",
        "options": options,
        "answer": answer,
        "image": [f"scene/test-{index}.jpg" for index in range(image_count)],
        "question_type": question_type,
        "data_type": data_type,
    }


def _write_source(root: Path, rows: list[dict[str, object]]) -> None:
    """Write source JSONL, image fixtures, and matching HF metadata."""

    raw = root / "spld_spatial_data.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    for row in rows:
        images = row["image"]
        assert isinstance(images, list)
        for relative in images:
            assert isinstance(relative, str)
            path = root / "images" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode("utf-8"))
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    metadata = root / ".cache/huggingface/download/spld_spatial_data.jsonl.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(f"{'a' * 40}\n{digest}\n0\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read one generated JSONL index."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_partitions_approved_eight_view_mv_tasks(tmp_path: Path) -> None:
    """Keep exactly the approved three tasks and bind deterministic outputs."""

    source = tmp_path / "spatialladder"
    rows = [
        _record(
            1,
            data_type="multi_view",
            question_type="relative direction",
            image_count=8,
        ),
        _record(
            2,
            data_type="multi_view",
            question_type="relative distance",
            image_count=8,
        ),
        _record(
            3,
            data_type="multi_view",
            question_type="object count",
            image_count=8,
        ),
        _record(
            4,
            data_type="multi_view",
            question_type="object size",
            image_count=8,
        ),
        _record(
            5,
            data_type="video",
            question_type="relative direction",
            image_count=16,
        ),
        _record(
            6,
            data_type="multi_view",
            question_type="relative direction",
            image_count=7,
        ),
    ]
    _write_source(source, rows)
    output = tmp_path / "processed"

    first_manifest = prepare(source, output)
    first_bytes = {
        name: (output / name).read_bytes()
        for name in (
            SELECTION_FILENAME,
            EXCLUDED_FILENAME,
            MANIFEST_FILENAME,
            REPORT_FILENAME,
        )
    }
    second_manifest = prepare(source, output)

    assert second_manifest == first_manifest
    assert {name: (output / name).read_bytes() for name in first_bytes} == first_bytes
    assert [row["question_id"] for row in _read_jsonl(output / SELECTION_FILENAME)] == [
        1,
        2,
        3,
    ]
    assert [row["reason"] for row in _read_jsonl(output / EXCLUDED_FILENAME)] == [
        "question_type_not_selected",
        "data_type_not_multi_view",
        "image_count_not_eight",
    ]
    assert first_manifest["source"]["upstream_revision"] == "a" * 40
    assert first_manifest["counts"] == {
        "source_records": 6,
        "selected_records": 3,
        "excluded_records": 3,
        "source_unique_images": 16,
        "selected_unique_images": 8,
        "source_by_data_type": {"multi_view": 5, "video": 1},
        "source_by_question_type": {
            "object count": 1,
            "object size": 1,
            "relative direction": 3,
            "relative distance": 1,
        },
        "source_by_image_count": {"7": 1, "8": 4, "16": 1},
        "selected_by_question_type": {
            "object count": 1,
            "relative direction": 1,
            "relative distance": 1,
        },
        "excluded_by_reason": {
            "data_type_not_multi_view": 1,
            "image_count_not_eight": 1,
            "question_type_not_selected": 1,
        },
    }


def test_prepare_rejects_duplicate_question_ids(tmp_path: Path) -> None:
    """Fail closed when source-row identity is ambiguous."""

    source = tmp_path / "spatialladder"
    row = _record(
        1,
        data_type="multi_view",
        question_type="relative direction",
        image_count=8,
    )
    _write_source(source, [row, row])

    with pytest.raises(ValueError, match="duplicate SpatialLadder question_id"):
        prepare(source)
