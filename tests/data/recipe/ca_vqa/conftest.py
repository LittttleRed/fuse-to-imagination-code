"""Synthetic CA-VQA recipe fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.datasets.ca_vqa.finalize_source import build_manifest
from data.utils.json import canonical_json_bytes


@pytest.fixture
def ca_vqa_source_root(tmp_path: Path) -> Path:
    """Create a minimal prepared CA-VQA subset and source manifest."""

    root = tmp_path / "ca_vqa"
    root.mkdir()
    images: list[str] = []
    for index in range(2):
        relative = f"images/aa/group/frame-{index:02d}.jpg"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"frame-{index}".encode())
        images.append(relative)
    row = {
        "answer": "B",
        "camera_metadata": "camera/aa/group.json",
        "id": "multichoice:fixture:000000:00000001",
        "image_count": 2,
        "images": images,
        "ordinal": 0,
        "question": (
            "Where is the chair relative to the table?\n"
            "A. left\nB. right\n"
            "Answer with the option's letter from the given choices directly."
        ),
        "source": {"qa_index": 1, "record_index": 0, "shard": "fixture"},
        "stratum": "relative_position",
        "task": "multichoice",
        "visual_group_id": "a" * 64,
    }
    (root / "records.jsonl").write_bytes(canonical_json_bytes(row))
    (root / "sampling-state.json").write_bytes(
        canonical_json_bytes({"schema_version": "fixture"})
    )
    manifest = build_manifest(root)
    destination = root / "processed/CA_VQA_source.manifest.json"
    destination.parent.mkdir()
    destination.write_bytes(canonical_json_bytes(manifest))
    return root
