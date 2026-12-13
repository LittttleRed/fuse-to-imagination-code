"""Synthetic SpatialLadder recipe fixtures."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from data.utils.json import canonical_json_bytes


def _contract(
    path: Path, root: Path, *, records: int | None = None
) -> dict[str, object]:
    """Build one immutable source-relative file contract."""

    payload = path.read_bytes()
    result: dict[str, object] = {
        "byte_size": len(payload),
        "file": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if records is not None:
        result["records"] = records
    return result


@pytest.fixture
def spatialladder_source_root(tmp_path: Path) -> Path:
    """Create a minimal audited 8-view SpatialLadder source."""

    root = tmp_path / "spatialladder"
    processed = root / "processed"
    processed.mkdir(parents=True)
    image_paths: list[str] = []
    for index in range(8):
        relative = f"images/scene/frame-{index}.jpg"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"frame-{index}".encode())
        image_paths.append(relative.removeprefix("images/"))
    raw = {
        "question_id": 7,
        "question": "Where is the chair relative to the table?",
        "options": ["A. left", "B. right"],
        "answer": "A",
        "image": image_paths,
        "question_type": "relative direction",
        "data_type": "multi_view",
    }
    raw_path = root / "spld_spatial_data.jsonl"
    raw_path.write_bytes(canonical_json_bytes(raw))
    selection = {
        "question_id": 7,
        "source_row": 0,
        "data_type": "multi_view",
        "question_type": "relative direction",
        "image_count": 8,
    }
    selection_path = processed / "SpatialLadder_8view_mv_selection.jsonl"
    selection_path.write_bytes(canonical_json_bytes(selection))
    excluded_path = processed / "SpatialLadder_8view_mv_excluded.jsonl"
    excluded_path.write_text("{}\n", encoding="utf-8")
    media = []
    for relative in sorted(f"images/{value}" for value in image_paths):
        contract = _contract(root / relative, root)
        contract["path"] = contract.pop("file")
        media.append(contract)
    manifest: dict[str, object] = {
        "counts": {"selected_records": 1},
        "filter": {
            "data_type": "multi_view",
            "exclusion_precedence": [
                "data_type_not_multi_view",
                "image_count_not_eight",
                "question_type_not_selected",
            ],
            "image_count": 8,
            "question_types": [
                "object count",
                "relative direction",
                "relative distance",
            ],
        },
        "format": "spatialladder/8view_mv_selection/v1",
        "indexes": {
            "selection": _contract(selection_path, root, records=1),
            "excluded": _contract(excluded_path, root, records=1),
        },
        "media": media,
        "source": _contract(raw_path, root, records=1),
    }
    manifest["revision"] = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    (processed / "SpatialLadder_8view_mv_selection.manifest.json").write_bytes(
        canonical_json_bytes(manifest)
    )
    return root
