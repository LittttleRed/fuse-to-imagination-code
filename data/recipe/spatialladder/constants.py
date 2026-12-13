"""Stable SpatialLadder selection identity and source semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_SPATIALLADDER_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/SpatialLadder"
SPATIALLADDER_DATASET_ID: Final[str] = "spatialladder"
SPATIALLADDER_SOURCE_ID: Final[str] = "spatialladder_8view_mv_selection"
SPATIALLADDER_FORMAT: Final[str] = "spatialladder/8view_mv_selection/v1"
SPATIALLADDER_TASK_SELECTION_FORMAT: Final[str] = "spatialladder/task_selection/v1"
SPATIALLADDER_RAW_FILE: Final[str] = "spld_spatial_data.jsonl"
SPATIALLADDER_SELECTION_FILE: Final[str] = (
    "processed/SpatialLadder_8view_mv_selection.jsonl"
)
SPATIALLADDER_EXCLUDED_FILE: Final[str] = (
    "processed/SpatialLadder_8view_mv_excluded.jsonl"
)
SPATIALLADDER_MANIFEST_FILE: Final[str] = (
    "processed/SpatialLadder_8view_mv_selection.manifest.json"
)
SPATIALLADDER_METADATA_KEY: Final[str] = "spatialladder"
SPATIALLADDER_SOURCE_SCHEMA: Final[str] = "spatialladder/source_manifest/v1"
SPATIALLADDER_QUESTION_TYPES: Final[tuple[str, ...]] = (
    "object count",
    "relative direction",
    "relative distance",
)
SPATIALLADDER_SUPPORTED_QUESTION_TYPES: Final[tuple[str, ...]] = (
    *SPATIALLADDER_QUESTION_TYPES,
    "absolute distance",
    "object size",
)
