"""Tests for the manifest-bound SPAR source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data.pipeline.error import SourceValidationError
from data.recipe.spar_7m_rgbd.source import SPARSource


def test_source_binds_quality_manifest_and_strict_raw_annotation(
    spar_source_root: Path,
) -> None:
    """Bind the official train selection and audit raw QA bytes in strict mode."""

    source = SPARSource.from_path(spar_source_root)

    assert source.selection_file == "processed/SPAR_quality_train_30k.jsonl"
    assert source.resolve(strict=True) == spar_source_root.resolve()


def test_source_rejects_non_train_selection(spar_source_root: Path) -> None:
    """Fail closed if a selection tries to introduce validation data."""

    selection = spar_source_root / "processed/SPAR_quality_train_30k.jsonl"
    row = json.loads(selection.read_text())
    row["split"] = "val"
    selection.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(SourceValidationError):
        SPARSource.from_path(spar_source_root)


def test_source_binds_pose_filtered_quality_candidate_selection(
    spar_source_root: Path,
) -> None:
    """Bind a pose-filtered subset to the audited quality-candidate index."""

    processed = spar_source_root / "processed"
    source_index = processed / "SPAR_quality_categories_2to8.jsonl"
    selection = processed / "SPAR_second_round_pose_filtered.jsonl"
    selection.write_bytes((processed / "SPAR_quality_train_30k.jsonl").read_bytes())
    manifest = {
        "dataset": "SPAR-7M-RGBD",
        "format": "spar_7m_rgbd/pose_filtered_train_selection/v1",
        "source_index": _file_contract(source_index),
        "selected_index": _file_contract(selection),
        "sampling": {"method": "stable_sha256_rank/v1", "seed": 7},
    }
    selection.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    source = SPARSource.from_path(selection)

    assert source.selection_file == "processed/SPAR_second_round_pose_filtered.jsonl"
    assert source.resolve(strict=True) == spar_source_root.resolve()


def _file_contract(path: Path) -> dict[str, object]:
    """Return one local immutable file contract for a source test."""

    payload = path.read_bytes()
    return {
        "byte_size": len(payload),
        "file": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
