"""Synthetic SPAR source fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from data.utils.json import canonical_json_bytes


def _contract(
    path: Path, root: Path, *, records: int | None = None
) -> dict[str, object]:
    """Build one immutable file contract relative to a source root."""

    payload = path.read_bytes()
    value: dict[str, object] = {
        "file": path.relative_to(root).as_posix(),
        "byte_size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if records is not None:
        value["records"] = records
    return value


def _manifest(value: dict[str, object]) -> bytes:
    """Serialize one self-hashed manifest."""

    revision = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    return canonical_json_bytes({**value, "revision": revision})


@pytest.fixture
def spar_source_root(tmp_path: Path) -> Path:
    """Create a minimal manifest-bound SPAR train selection."""

    root = tmp_path / "spar"
    processed = root / "processed"
    qa = root / "scannet/qa_jsonl/train/obj_spatial_relation_oo_mv/select"
    images = root / "scannet/images/scene0000_00/image_color"
    processed.mkdir(parents=True)
    qa.mkdir(parents=True)
    images.mkdir(parents=True)
    Image.new("RGB", (32, 32), (220, 220, 220)).save(images / "1.jpg")
    Image.new("RGB", (32, 32), (180, 180, 180)).save(images / "2.jpg")

    raw = {
        "id": "scene0000_00_1",
        "conversations": [
            {
                "from": "human",
                "value": (
                    "Where is the red object relative to the blue object?\n"
                    "A. left\nB. right\nC. above\nD. below\n"
                    "Answer with one letter."
                ),
            },
            {"from": "gpt", "value": "A"},
        ],
        "image": [
            "scene0000_00/image_color/1.jpg",
            "scene0000_00/image_color/2.jpg",
        ],
        "type": "obj_spatial_relation_oo_mv",
        "red_bbox": [[63, 63, 375, 375]],
        "blue_bbox": [[469, 469, 875, 875]],
        "bbox_img_idx": [[0, 1]],
    }
    raw_path = qa / "select_1.jsonl"
    raw_path.write_bytes(canonical_json_bytes(raw))
    source_file = raw_path.relative_to(root).as_posix()
    index = {
        "category": "obj_spatial_relation_oo_mv",
        "declared_format": "select",
        "id": "scene0000_00_1",
        "image_count": 2,
        "source": "scannet",
        "source_file": source_file,
        "source_row": 0,
        "split": "train",
    }
    selection_path = processed / "SPAR_quality_train_30k.jsonl"
    selection_path.write_bytes(canonical_json_bytes(index))
    quality_candidates = processed / "SPAR_quality_categories_2to8.jsonl"
    quality_candidates.write_bytes(canonical_json_bytes(index))

    upstream_base = {
        "format": "spar_7m_rgbd/2to8_category_selection/v1",
        "indexes": {
            "quality_categories": _contract(
                quality_candidates,
                processed,
                records=1,
            )
        },
        "source_files": [_contract(raw_path, root, records=1)],
    }
    upstream_path = processed / "SPAR_2to8_selection.manifest.json"
    upstream_path.write_bytes(_manifest(upstream_base))
    upstream = json.loads(upstream_path.read_text())
    quality_base = {
        "format": "spar_7m_rgbd/quality_train_scene_balanced_selection/v1",
        "upstream": {"revision": upstream["revision"]},
        "index": _contract(selection_path, processed, records=1),
    }
    (processed / "SPAR_quality_train_30k.manifest.json").write_bytes(
        _manifest(quality_base)
    )
    return root
