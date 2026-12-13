"""Prepared MV-STRIDE source validation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data.pipeline.error import SourceValidationError
from data.pipeline.source.input import LocalJsonlInput
from data.recipe.mv_stride.source import MVStrideSource


def _pilot_manifest(root: Path) -> Path:
    """Create a renamed prepared selection bound to the fixture source files."""

    processed = root / "processed"
    canonical_selection = processed / "MV_STRIDE_level23_120k.jsonl"
    pilot_selection = processed / "MV_STRIDE_camera5_pilot_2.jsonl"
    pilot_selection.write_bytes(canonical_selection.read_bytes())
    manifest = json.loads(
        (processed / "MV_STRIDE_level23_120k.manifest.json").read_text(encoding="utf-8")
    )
    manifest["index"] = {
        "byte_size": pilot_selection.stat().st_size,
        "file": pilot_selection.name,
        "records": 2,
        "sha256": hashlib.sha256(pilot_selection.read_bytes()).hexdigest(),
    }
    pilot_manifest = processed / "MV_STRIDE_camera5_pilot_2.manifest.json"
    pilot_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return pilot_manifest


def test_source_binds_manifest_revision(mv_stride_source_root: Path) -> None:
    """Bind the prepared manifest and validate strict image inventory counts."""

    source = MVStrideSource.from_path(mv_stride_source_root)

    assert source.revision is not None
    assert source.resolve(mv_stride_source_root, strict=True) == (
        mv_stride_source_root.resolve()
    )
    source.validate_input(
        LocalJsonlInput(source_id=source.source_id, revision=source.revision)
    )


def test_source_rejects_changed_selection(mv_stride_source_root: Path) -> None:
    """Reject hand edits that are not reflected in the prepared manifest."""

    selection = mv_stride_source_root / "processed/MV_STRIDE_level23_120k.jsonl"
    selection.write_text(selection.read_text(encoding="utf-8") + "{}\n")

    with pytest.raises(SourceValidationError, match="size has changed"):
        MVStrideSource.from_path(mv_stride_source_root)


def test_source_binds_explicit_prepared_manifest(
    mv_stride_source_root: Path,
) -> None:
    """Keep a pilot manifest and its sibling index bound through resolution."""

    pilot_manifest = _pilot_manifest(mv_stride_source_root)

    source = MVStrideSource.from_path(pilot_manifest)

    assert source.manifest_file == ("processed/MV_STRIDE_camera5_pilot_2.manifest.json")
    assert source.selection_file == "processed/MV_STRIDE_camera5_pilot_2.jsonl"
    assert (
        source.resolve(pilot_manifest, strict=True) == mv_stride_source_root.resolve()
    )
    with pytest.raises(SourceValidationError, match="manifest changed"):
        source.resolve(mv_stride_source_root)


def test_source_accepts_zero_count_for_an_unselected_bound_source(
    mv_stride_source_root: Path,
) -> None:
    """Allow a strict ScanNet++-only selection while binding both raw sources."""

    processed = mv_stride_source_root / "processed"
    canonical = processed / "MV_STRIDE_level23_120k.jsonl"
    selection = processed / "MV_STRIDE_scannetpp_only.jsonl"
    rows = canonical.read_text(encoding="utf-8").splitlines(keepends=True)
    selection.write_text(rows[1], encoding="utf-8")
    manifest = json.loads(
        (processed / "MV_STRIDE_level23_120k.manifest.json").read_text(encoding="utf-8")
    )
    manifest["index"] = {
        "byte_size": selection.stat().st_size,
        "file": selection.name,
        "records": 1,
        "sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
    }
    manifest["source_targets"] = {"infinigen": 0, "scannetpp": 1}
    manifest["target_total"] = 1
    selection.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    source = MVStrideSource.from_path(selection)

    assert source.resolve(selection, strict=True) == mv_stride_source_root.resolve()


def test_source_binds_derived_processed_jsonl(mv_stride_source_root: Path) -> None:
    """Bind a derived subset to the canonical source manifest and index."""

    processed = mv_stride_source_root / "processed"
    source_index = processed / "MV_STRIDE_level23_120k.jsonl"
    selected = processed / "MV_STRIDE_first_round_1of9.jsonl"
    selected.write_bytes(source_index.read_bytes())
    payload = selected.read_bytes()
    manifest = {
        "dataset": "MV-STRIDE",
        "format": "first_round/uniform_hash_sample/v1",
        "source_index": {
            "byte_size": source_index.stat().st_size,
            "file": source_index.as_posix(),
            "sha256": hashlib.sha256(source_index.read_bytes()).hexdigest(),
        },
        "selected_index": {
            "byte_size": len(payload),
            "file": selected.as_posix(),
            "image_counts": {"2": 2},
            "records": 2,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    selected.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    source = MVStrideSource.from_path(selected)

    assert source.selection_file == "processed/MV_STRIDE_first_round_1of9.jsonl"
    assert source.source_manifest_file == (
        "processed/MV_STRIDE_level23_120k.manifest.json"
    )
