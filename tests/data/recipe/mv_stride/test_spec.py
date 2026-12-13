"""MV-STRIDE build provenance tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from data.pipeline.source.input import LocalJsonlInput
from data.recipe import mv_stride


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_build_spec_binds_selection_and_manifest(
    mv_stride_source_root: Path,
) -> None:
    """Record the prepared revision and exact selection mapping."""

    source = mv_stride.create_source_from_path(mv_stride_source_root)
    spec = mv_stride.build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    assert spec.dataset_id == "mv_stride"
    assert isinstance(spec.inputs[0], LocalJsonlInput)
    assert spec.inputs[0].revision == source.revision
    mapping = spec.inputs[0].mappings[0]
    assert mapping["selection_index"] == ("processed/MV_STRIDE_level23_120k.jsonl")
    assert mapping["image_count_range"] == (2, 6)


def test_build_spec_binds_explicit_pilot_files(
    mv_stride_source_root: Path,
) -> None:
    """Record the exact alternate manifest and index selected by the caller."""

    processed = mv_stride_source_root / "processed"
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
    source = mv_stride.create_source_from_path(pilot_manifest)

    spec = mv_stride.build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    mapping = spec.inputs[0].mappings[0]
    assert mapping["selection_index"] == ("processed/MV_STRIDE_camera5_pilot_2.jsonl")
    assert mapping["manifest"] == ("processed/MV_STRIDE_camera5_pilot_2.manifest.json")
