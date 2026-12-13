"""Stable CA-VQA local selection identity and source semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CA_VQA_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/CA-VQA"
CA_VQA_DATASET_ID: Final[str] = "ca_vqa"
CA_VQA_SOURCE_ID: Final[str] = "ca_vqa_local_selected"
CA_VQA_FORMAT: Final[str] = "ca_vqa/local_selected_source/v1"
CA_VQA_RECORDS_FILE: Final[str] = "records.jsonl"
CA_VQA_STATE_FILE: Final[str] = "sampling-state.json"
CA_VQA_MANIFEST_FILE: Final[str] = "processed/CA_VQA_source.manifest.json"
CA_VQA_METADATA_KEY: Final[str] = "ca_vqa"
CA_VQA_SOURCE_SCHEMA: Final[str] = "ca_vqa/source_manifest/v1"
CA_VQA_TASKS: Final[tuple[str, ...]] = ("binary", "cardinality", "multichoice")
