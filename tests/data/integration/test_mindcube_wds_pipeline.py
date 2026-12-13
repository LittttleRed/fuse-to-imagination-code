"""Prepared MindCube selection to self-contained WDS integration test."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from data.pipeline import DatasetPipeline
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.recipe import mindcube
from data.recipe.mindcube.constants import MINDCUBE_METADATA_KEY


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_zero_transform_build_contains_selected_rows_only(
    tmp_path: Path,
    mindcube_source_root: Path,
) -> None:
    """Publish retained rows without storing held-out or rotation records."""

    source = mindcube.create_source_from_path(mindcube_source_root)
    reader = mindcube.create_reader(source, batch_size=2)
    spec = mindcube.build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    published = DatasetPipeline(
        reader,
        transforms=(),
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=mindcube_source_root,
        output=tmp_path / "output",
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    rows = pq.read_table(published.root / "records.parquet").to_pylist()
    assert [row["record_id"] for row in rows] == [
        "mindcube/train/among_group001_q0_1_1",
        "mindcube/train/aroundnew_group002_q2_1",
    ]
    metadata = [json.loads(row["metadata_json"]) for row in rows]
    assert [value[MINDCUBE_METADATA_KEY]["question_type"] for value in metadata] == [
        "among",
        "around",
    ]
