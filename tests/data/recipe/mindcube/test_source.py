"""Prepared MindCube source validation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data.pipeline.error import SourceValidationError
from data.pipeline.source.input import LocalJsonlInput
from data.recipe.mindcube.source import MindCubeSource


def test_source_binds_selection_revision(mindcube_source_root: Path) -> None:
    """Bind the generated manifest revision to a local JSONL source input."""

    source = MindCubeSource.from_path(mindcube_source_root)

    assert source.revision is not None
    assert (
        source.resolve(mindcube_source_root, strict=True)
        == (mindcube_source_root / "data").resolve()
    )
    source.validate_input(
        LocalJsonlInput(
            source_id=source.source_id,
            revision=source.revision,
        )
    )


def test_source_strict_validation_rejects_changed_selected_media(
    mindcube_source_root: Path,
) -> None:
    """Detect same-size media corruption through strict SHA-256 validation."""

    source = MindCubeSource.from_path(mindcube_source_root)
    path = mindcube_source_root / "data/other_all_image/among/front.jpg"
    original = path.read_bytes()
    path.write_bytes(b"X" * len(original))

    with pytest.raises(SourceValidationError, match="SHA-256 changed"):
        source.resolve(mindcube_source_root, strict=True)


def test_source_rejects_rotation_in_selection_index(
    mindcube_source_root: Path,
) -> None:
    """Fail closed if a hand-edited index adds an excluded scene family."""

    selection = mindcube_source_root / "data/processed/MindCube_train_selection.jsonl"
    with selection.open("a", encoding="utf-8") as file:
        file.write(
            '{"id":"rotation_group003_q1_2","image_count":2,'
            '"scene_type":"rotation","source_row":3}\n'
        )

    with pytest.raises(SourceValidationError, match="size has changed"):
        MindCubeSource.from_path(mindcube_source_root)


def test_source_binds_derived_processed_jsonl(mindcube_source_root: Path) -> None:
    """Bind a derived subset without weakening benchmark exclusions."""

    processed = mindcube_source_root / "data/processed"
    source_index = processed / "MindCube_train_selection.jsonl"
    selected = processed / "MindCube_first_round_1of9.jsonl"
    selected.write_bytes(source_index.read_bytes())
    payload = selected.read_bytes()
    data_root = mindcube_source_root / "data"
    manifest = {
        "dataset": "MindCube",
        "format": "first_round/uniform_hash_sample/v1",
        "source_index": {
            "byte_size": source_index.stat().st_size,
            "file": source_index.relative_to(data_root).as_posix(),
            "sha256": hashlib.sha256(source_index.read_bytes()).hexdigest(),
        },
        "selected_index": {
            "byte_size": len(payload),
            "file": selected.relative_to(data_root).as_posix(),
            "image_counts": {"2": 1, "3": 1},
            "records": 2,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    selected.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    source = MindCubeSource.from_path(selected)

    assert source.selection_file == "processed/MindCube_first_round_1of9.jsonl"
