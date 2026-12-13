"""MindCube build provenance tests."""

from __future__ import annotations

from pathlib import Path

from data.pipeline.source.input import LocalJsonlInput
from data.recipe import mindcube


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_build_spec_binds_raw_source_and_selection_index(
    mindcube_source_root: Path,
) -> None:
    """Record the prepared revision and exact selection mapping."""

    source = mindcube.create_source_from_path(mindcube_source_root)

    spec = mindcube.build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    assert spec.dataset_id == "mindcube"
    assert isinstance(spec.inputs[0], LocalJsonlInput)
    assert spec.inputs[0].revision == source.revision
    assert spec.inputs[0].mappings[0]["selection_index"] == (
        "processed/MindCube_train_selection.jsonl"
    )
    assert spec.inputs[0].mappings[0]["source_file"] == "raw/MindCube.jsonl"
    assert spec.inputs[0].mappings[0]["benchmark_exclusion_file"] == (
        "raw/MindCube_tinybench.jsonl"
    )
    assert spec.inputs[0].mappings[0]["excluded_scene_types"] == ("rotation",)
