"""Tests for SPAR WDS build identity."""

from __future__ import annotations

from pathlib import Path

from data.recipe import spar_7m_rgbd


def test_spec_binds_selection_and_bbox_mapping(spar_source_root: Path) -> None:
    """Record the exact selection and source-owned bbox rendering policy."""

    source = spar_7m_rgbd.create_source_from_path(spar_source_root)
    spec = spar_7m_rgbd.build_spec(
        source,
        (),
        code_revision="a" * 40,
        target_bytes=1_000_000,
    )

    assert spec.dataset_id == "spar_7m_rgbd"
    mapping = spec.inputs[0].mappings[0]
    assert mapping["selection_index"] == "processed/SPAR_quality_train_30k.jsonl"
    assert mapping["bbox_rendering"] == "in_memory_normalized_xyxy_official_route/v2"
