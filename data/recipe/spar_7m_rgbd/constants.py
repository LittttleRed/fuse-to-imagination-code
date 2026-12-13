"""Stable SPAR-7M-RGBD selection identity and source semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_SPAR_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/SPAR-7M-RGBD/spar"
SPAR_DATASET_ID: Final[str] = "spar_7m_rgbd"
SPAR_SOURCE_ID: Final[str] = "spar_quality_train_selection"
SPAR_SELECTION_FILE: Final[str] = "processed/SPAR_quality_train_30k.jsonl"
SPAR_SELECTION_MANIFEST_FILE: Final[str] = (
    "processed/SPAR_quality_train_30k.manifest.json"
)
SPAR_UPSTREAM_MANIFEST_FILE: Final[str] = "processed/SPAR_2to8_selection.manifest.json"
SPAR_SOURCE_SCHEMA: Final[str] = "spar_7m_rgbd/source_manifest/v1"
SPAR_METADATA_KEY: Final[str] = "spar_7m_rgbd"
SPAR_QUALITY_CATEGORIES: Final[tuple[str, ...]] = (
    "camera_motion_infer",
    "obj_spatial_relation_oc_mv",
    "obj_spatial_relation_oo_mv",
    "spatial_imagination_oc_mv",
    "spatial_imagination_oo_mv",
)
