"""MindCube preprocessing contracts."""

from __future__ import annotations

import json
from pathlib import Path

from data.utils.digest import file_sha256
from scripts.datasets.mindcube.prepare import prepare


def _jsonl(path: Path) -> list[dict[str, object]]:
    """Read one generated JSONL index."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prepare_preserves_raw_data_and_writes_auditable_indexes(
    mindcube_source_root: Path,
) -> None:
    """Keep raw bytes while partitioning all rows into two JSONL indexes."""

    data_root = mindcube_source_root / "data"
    raw_path = data_root / "raw/MindCube.jsonl"
    tinybench_path = data_root / "raw/MindCube_tinybench.jsonl"
    raw_digest = file_sha256(raw_path)
    tinybench_digest = file_sha256(tinybench_path)

    manifest = prepare(mindcube_source_root)

    assert file_sha256(raw_path) == raw_digest
    assert file_sha256(tinybench_path) == tinybench_digest
    assert manifest["counts"]["selected_records"] == 2
    assert manifest["counts"]["excluded_records"] == 2
    assert manifest["counts"]["tinybench_records"] == 1
    assert manifest["counts"]["excluded_by_reason"] == {
        "held_out_mindcube_tinybench": 1,
        "rotation_not_supported_for_spatial_data_generation": 1,
    }
    selected = _jsonl(data_root / "processed/MindCube_train_selection.jsonl")
    excluded = _jsonl(data_root / "processed/MindCube_train_excluded.jsonl")
    assert [row["source_row"] for row in selected] == [0, 1]
    assert excluded == [
        {
            "id": "rotation_tinybench_q0_1",
            "image_count": 2,
            "reason": "held_out_mindcube_tinybench",
            "scene_type": "rotation",
            "source_row": 2,
        },
        {
            "id": "rotation_group003_q1_2",
            "image_count": 2,
            "reason": "rotation_not_supported_for_spatial_data_generation",
            "scene_type": "rotation",
            "source_row": 3,
        },
    ]


def test_prepare_is_byte_deterministic(mindcube_source_root: Path) -> None:
    """Produce identical indexes and manifest on repeated runs."""

    processed = mindcube_source_root / "data/processed"
    names = (
        "MindCube_train_selection.jsonl",
        "MindCube_train_excluded.jsonl",
        "MindCube_train_selection.manifest.json",
    )
    before = {name: (processed / name).read_bytes() for name in names}

    prepare(mindcube_source_root)

    assert {name: (processed / name).read_bytes() for name in names} == before
