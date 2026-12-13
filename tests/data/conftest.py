"""Shared synthetic data-source fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.datasets.mindcube.prepare import prepare


def _sha256(path: Path) -> str:
    """Return one test file digest."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def mindcube_source_root(tmp_path: Path) -> Path:
    """Create full and TinyBench rows with both supported exclusion reasons."""

    repository = tmp_path / "MindCube"
    data_root = repository / "data"
    raw_root = data_root / "raw"
    image_root = data_root / "other_all_image"
    raw_root.mkdir(parents=True)
    image_root.mkdir()
    image_paths = {
        "among/front.jpg": b"among-front",
        "among/right.jpg": b"among-right",
        "around/first.jpg": b"around-first",
        "around/second.jpg": b"around-second",
        "around/third.jpg": b"around-third",
        "rotation/first.jpg": b"rotation-first",
        "rotation/second.jpg": b"rotation-second",
    }
    for relative, payload in image_paths.items():
        path = image_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    selected_rows = (
        {
            "id": "among_group001_q0_1_1",
            "type": "0_frame",
            "category": ["perpendicular", "OO", "self"],
            "meta_info": [["chair", "table"], [None, "face"]],
            "question": "Where did I move? A. Left B. Right",
            "images": [
                "other_all_image/among/front.jpg",
                "other_all_image/among/right.jpg",
            ],
            "gt_answer": "A",
        },
        {
            "id": "aroundnew_group002_q2_1",
            "type": 3,
            "category": ["linear", "P-O", "sequence"],
            "meta_info": [["desk"], [None]],
            "question": "Which image is last? A. One B. Two C. Three",
            "images": [
                "other_all_image/around/first.jpg",
                "other_all_image/around/second.jpg",
                "other_all_image/around/third.jpg",
            ],
            "gt_answer": "C",
        },
    )
    tinybench_row = {
        "id": "rotation_tinybench_q0_1",
        "type": "two_view_clockwise",
        "category": ["rotation", "P-P", "sequence"],
        "meta_info": [["cube"], [None]],
        "question": "Held-out rotation? A. Left B. Right",
        "images": [
            "other_all_image/rotation/first.jpg",
            "other_all_image/rotation/second.jpg",
        ],
        "gt_answer": "A",
    }
    rotation_row = {
        "id": "rotation_group003_q1_2",
        "type": "two_view_clockwise",
        "category": ["rotation", "P-P", "sequence"],
        "meta_info": [["cube"], [None]],
        "question": "How was the object rotated? A. Left B. Right",
        "images": [
            "other_all_image/rotation/first.jpg",
            "other_all_image/rotation/second.jpg",
        ],
        "gt_answer": "B",
    }
    full_payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in selected_rows
    )
    full_payload += '{"id":"rotation_tinybench_q0_1","broken":\n'
    full_payload += (
        json.dumps(rotation_row, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    (raw_root / "MindCube.jsonl").write_text(
        full_payload,
        encoding="utf-8",
    )
    (raw_root / "MindCube_tinybench.jsonl").write_text(
        json.dumps(tinybench_row, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    prepare(repository)
    return repository


@pytest.fixture
def mv_stride_source_root(tmp_path: Path) -> Path:
    """Create one selected multiple-choice row and one selected open row."""

    root = tmp_path / "MV-STRIDE"
    processed = root / "processed"
    processed.mkdir(parents=True)
    source_rows = {
        "infinigen": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "<image><image>Where is the chair?\n"
                            "Options: A: left, B: right, C: front, D: behind\n"
                        ),
                    },
                    {"role": "assistant", "content": "A: left"},
                ],
                "images": [
                    "images/infinigen/scene-a/first.png",
                    "images/infinigen/scene-a/second.png",
                ],
                "category": "Positional Relationship(Obj.-Obj.)",
                "scene_name": "scene-a",
                "data_source": "infinigen",
            }
        ],
        "scannetpp": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "<image><image>Describe the camera displacement.",
                    },
                    {"role": "assistant", "content": "forward"},
                ],
                "images": [
                    "images/scannetpp/scene-b/images/first.jpg",
                    "images/scannetpp/scene-b/images/second.jpg",
                ],
                "category": "Cam_trans_forward",
                "scene_name": "scene-b",
                "data_source": "scannetpp",
            }
        ],
    }
    annotation_names = {
        "infinigen": (
            "Infinigen_MultilevelCategories_20260403_sampled_MCA_Multistage_atomic.json"
        ),
        "scannetpp": (
            "ScannetppIphone_MultilevelCategories_20260313_sampled_"
            "MCA_Multistage_atomic.json"
        ),
    }
    source_files: dict[str, object] = {}
    for source_name, rows in source_rows.items():
        annotation = root / "annotations" / source_name / annotation_names[source_name]
        config = root / "configs" / f"qa_config_{source_name}.json"
        annotation.parent.mkdir(parents=True)
        config.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        config.write_text("{}\n", encoding="utf-8")
        image_bytes = 0
        for image_index, relative in enumerate(rows[0]["images"], start=1):
            image = root / relative
            image.parent.mkdir(parents=True, exist_ok=True)
            payload = f"{source_name}-{image_index}".encode()
            image.write_bytes(payload)
            image_bytes += len(payload)
        source_files[source_name] = {
            "annotation": {
                "path": annotation.relative_to(root).as_posix(),
                "byte_size": annotation.stat().st_size,
                "sha256": _sha256(annotation),
            },
            "config": {
                "path": config.relative_to(root).as_posix(),
                "byte_size": config.stat().st_size,
                "sha256": _sha256(config),
            },
            "image_inventory": {"files": 2, "byte_size": image_bytes},
        }

    selection_rows = [
        {
            "answer_option": "A",
            "category": "Positional Relationship(Obj.-Obj.)",
            "id": "infinigen:000000",
            "image_count": 2,
            "image_group_sha256": "1" * 64,
            "level": "Level III",
            "scene_name": "scene-a",
            "source": "infinigen",
            "source_file": source_files["infinigen"]["annotation"]["path"],
            "source_row": 0,
        },
        {
            "answer_option": None,
            "category": "Cam_trans_forward",
            "id": "scannetpp:000000",
            "image_count": 2,
            "image_group_sha256": "2" * 64,
            "level": "Level II",
            "scene_name": "scene-b",
            "source": "scannetpp",
            "source_file": source_files["scannetpp"]["annotation"]["path"],
            "source_row": 0,
        },
    ]
    selection = processed / "MV_STRIDE_level23_120k.jsonl"
    selection.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in selection_rows
        ),
        encoding="utf-8",
    )
    manifest = {
        "category_targets": {},
        "constraints": {
            "accepted_levels": ["Level II", "Level III"],
            "image_count_range": [2, 6],
        },
        "format": "mv_stride/scene_capped_selection/v1",
        "index": {
            "byte_size": selection.stat().st_size,
            "file": selection.name,
            "records": 2,
            "sha256": _sha256(selection),
        },
        "seed": 20260923,
        "selected_stats": {"records": 2},
        "source_files": source_files,
        "source_targets": {"infinigen": 1, "scannetpp": 1},
        "target_total": 2,
    }
    (processed / "MV_STRIDE_level23_120k.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return root
