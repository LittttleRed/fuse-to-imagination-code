"""Stable MV-STRIDE 120K selection identity and source semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_MV_STRIDE_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/MV-STRIDE"
MV_STRIDE_DATASET_ID: Final[str] = "mv_stride"
MV_STRIDE_SOURCE_ID: Final[str] = "mv_stride_level23_120k"
MV_STRIDE_FORMAT: Final[str] = "mv_stride/scene_capped_selection/v1"
MV_STRIDE_SELECTION_FILE: Final[str] = "processed/MV_STRIDE_level23_120k.jsonl"
MV_STRIDE_MANIFEST_FILE: Final[str] = "processed/MV_STRIDE_level23_120k.manifest.json"
MV_STRIDE_METADATA_KEY: Final[str] = "mv_stride"
MV_STRIDE_SOURCE_SCHEMA: Final[str] = "mv_stride/source_manifest/v1"
MV_STRIDE_SOURCES: Final[tuple[str, ...]] = ("infinigen", "scannetpp")
MV_STRIDE_LEVELS: Final[tuple[str, ...]] = ("Level II", "Level III")
MV_STRIDE_MIN_IMAGES: Final[int] = 2
MV_STRIDE_MAX_IMAGES: Final[int] = 6
