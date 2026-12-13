"""Spatial interleave reasoning build specification tests."""

from __future__ import annotations

import json
from pathlib import Path

from data.pipeline.source.input import LocalJsonlInput
from data.recipe import spatial_interleave_reasoning
from data.recipe.spatial_interleave_reasoning.spec import (
    SPATIAL_INTERLEAVE_REASONING_DATASET_ID,
)
from data.target_view.transforms import TARGET_VIEW_TRANSFORM_NAME
from data.target_view.engine.scaffold import TargetViewScaffoldEngine
from data.target_view.transforms import TargetViewSynthesisTransform


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _source_root(tmp_path: Path) -> Path:
    """Create a minimal source root for build spec tests."""

    (tmp_path / "left.jpg").write_bytes(b"left")
    (tmp_path / "right.jpg").write_bytes(b"right")
    (tmp_path / "records.jsonl").write_text(
        json.dumps(
            {
                "question": "Q",
                "answer": "A",
                "images": [
                    {"path": "left.jpg"},
                    {"path": "right.jpg"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_build_spec_binds_local_jsonl_input(tmp_path: Path) -> None:
    """Record local source revision and ordered transform configs."""

    source = spatial_interleave_reasoning.create_source_from_path(
        _source_root(tmp_path)
    )
    transform = TargetViewSynthesisTransform(
        engine=TargetViewScaffoldEngine(reason="later")
    )

    spec = spatial_interleave_reasoning.build_spec(
        source,
        (transform,),
        dataset_id=SPATIAL_INTERLEAVE_REASONING_DATASET_ID,
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    assert spec.dataset_id == SPATIAL_INTERLEAVE_REASONING_DATASET_ID
    assert isinstance(spec.inputs[0], LocalJsonlInput)
    assert spec.inputs[0].revision == source.revision
    assert spec.transforms[0]["name"] == TARGET_VIEW_TRANSFORM_NAME
