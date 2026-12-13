"""Tests for auditable SPAR-7M-RGBD preprocessing indexes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.datasets.spar_7m_rgbd.prepare import (
    MANIFEST_FILENAME,
    OTHER_FILENAME,
    QUALITY_FILENAME,
    REPORT_FILENAME,
    prepare,
)


def _record(
    sample_id: str, category: str, image_count: int, *, answer: str = "A"
) -> dict[str, object]:
    """Build one compact SPAR-shaped test record."""

    return {
        "id": sample_id,
        "type": category,
        "image": [f"images/{sample_id}-{index}.jpg" for index in range(image_count)],
        "conversations": [
            {"from": "human", "value": "Question?\nA. one\nB. two\nC. three\nD. four"},
            {"from": "gpt", "value": answer},
        ],
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write source rows as UTF-8 JSONL."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _source_tree(tmp_path: Path) -> Path:
    """Create all required source roots and return the SPAR root."""

    source = tmp_path / "spar"
    for source_name in ("scannet", "scannetpp", "structured3d"):
        (source / source_name / "qa_jsonl").mkdir(parents=True)
    return source


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read one generated JSONL index."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_partitions_quality_and_other_categories(tmp_path: Path) -> None:
    """Build deterministic indexes while excluding rows outside 2-to-8 images."""

    source = _source_tree(tmp_path)
    _write_rows(
        source / "scannet/qa_jsonl/train/camera_motion_infer/select/questions.jsonl",
        [
            _record("quality-two", "camera_motion_infer", 2),
            _record("quality-nine", "camera_motion_infer", 9),
        ],
    )
    _write_rows(
        source / "scannetpp/qa_jsonl/train/depth_prediction_oc/select/questions.jsonl",
        [_record("other-three", "depth_prediction_oc", 3)],
    )
    _write_rows(
        source / "structured3d/qa_jsonl/train/room_size/select/questions.jsonl",
        [_record("other-one", "room_size", 1)],
    )
    output = tmp_path / "selection"

    first_manifest = prepare(source, output)
    first_bytes = {
        name: (output / name).read_bytes()
        for name in (
            QUALITY_FILENAME,
            OTHER_FILENAME,
            MANIFEST_FILENAME,
            REPORT_FILENAME,
        )
    }
    second_manifest = prepare(source, output)

    assert second_manifest == first_manifest
    assert {name: (output / name).read_bytes() for name in first_bytes} == first_bytes
    assert [row["id"] for row in _read_jsonl(output / QUALITY_FILENAME)] == [
        "quality-two"
    ]
    assert [row["id"] for row in _read_jsonl(output / OTHER_FILENAME)] == [
        "other-three"
    ]
    assert first_manifest["counts"] == {
        "source_files": 3,
        "source_records": 4,
        "eligible_records": 2,
        "quality_records": 1,
        "other_records": 1,
        "outside_image_range_records": 2,
        "source_by_image_count": {"1": 1, "2": 1, "3": 1, "9": 1},
        "quality_by_category": {"camera_motion_infer": 1},
        "other_by_category": {"depth_prediction_oc": 1},
        "quality_by_source": {"scannet": 1},
        "other_by_source": {"scannetpp": 1},
        "quality_by_split": {"train": 1},
        "other_by_split": {"train": 1},
        "quality_by_image_count": {"2": 1},
        "other_by_image_count": {"3": 1},
    }


def test_prepare_rejects_non_multiple_choice_rows(tmp_path: Path) -> None:
    """Fail closed instead of mixing a malformed answer into either index."""

    source = _source_tree(tmp_path)
    _write_rows(
        source / "scannet/qa_jsonl/train/camera_motion_infer/select/questions.jsonl",
        [_record("invalid", "camera_motion_infer", 2, answer="left")],
    )

    with pytest.raises(ValueError, match="answer_not_single_abcd"):
        prepare(source, tmp_path / "selection")
