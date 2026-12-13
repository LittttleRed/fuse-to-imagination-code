"""Stable MindCube full-corpus selection filenames and source semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_MINDCUBE_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/MindCube/data"
MINDCUBE_DATASET_ID: Final[str] = "mindcube"
MINDCUBE_SOURCE_ID: Final[str] = "mindcube_train_selection"
MINDCUBE_FORMAT: Final[str] = "mindcube/train_selection/v2"
MINDCUBE_RAW_FILE: Final[str] = "raw/MindCube.jsonl"
MINDCUBE_TINYBENCH_FILE: Final[str] = "raw/MindCube_tinybench.jsonl"
MINDCUBE_SELECTION_FILE: Final[str] = "processed/MindCube_train_selection.jsonl"
MINDCUBE_EXCLUDED_FILE: Final[str] = "processed/MindCube_train_excluded.jsonl"
MINDCUBE_MANIFEST_FILE: Final[str] = "processed/MindCube_train_selection.manifest.json"
MINDCUBE_REPORT_FILE: Final[str] = "processed/MindCube_train_selection_report.md"
MINDCUBE_INCLUDED_SCENE_TYPES: Final[tuple[str, ...]] = ("among", "around")
MINDCUBE_EXCLUDED_SCENE_TYPES: Final[tuple[str, ...]] = ("rotation",)
MINDCUBE_ROTATION_EXCLUSION_REASON: Final[str] = (
    "rotation_not_supported_for_spatial_data_generation"
)
MINDCUBE_TINYBENCH_EXCLUSION_REASON: Final[str] = "held_out_mindcube_tinybench"
MINDCUBE_METADATA_KEY: Final[str] = "mindcube"
MINDCUBE_SOURCE_SCHEMA: Final[str] = "mindcube/source_manifest/v1"
