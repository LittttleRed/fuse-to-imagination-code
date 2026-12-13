"""MindCube selection reader tests."""

from __future__ import annotations

from pathlib import Path

from data.combine_bev.contracts.manifest import COMBINE_BEV_METADATA_KEY
from data.recipe.mindcube.constants import MINDCUBE_METADATA_KEY
from data.recipe.mindcube.reader import MindCubeReader
from data.recipe.mindcube.source import MindCubeSource
from data.spatial_interleave.contracts import SPATIAL_INTERLEAVE_METADATA_KEY


def test_reader_maps_only_selected_rows_to_canonical_records(
    mindcube_source_root: Path,
) -> None:
    """Preserve source order and omit TinyBench plus rotation before WDS."""

    source = MindCubeSource.from_path(mindcube_source_root)
    reader = MindCubeReader(source, batch_size=1)

    records = [
        record
        for batch in reader.read(source.resolve(mindcube_source_root))
        for record in batch
    ]

    assert [record.record_id for record in records] == [
        "mindcube/train/among_group001_q0_1_1",
        "mindcube/train/aroundnew_group002_q2_1",
    ]
    assert [len(record.media) for record in records] == [2, 3]
    assert [
        record.metadata[MINDCUBE_METADATA_KEY]["question_type"] for record in records
    ] == [
        "among",
        "around",
    ]
    assert records[0].metadata[MINDCUBE_METADATA_KEY]["categories"] == [
        "perpendicular",
        "O-O",
        "self",
    ]
    assert records[1].metadata[MINDCUBE_METADATA_KEY]["sample_type"] == "3"
    for record in records:
        assert SPATIAL_INTERLEAVE_METADATA_KEY in record.metadata
        assert COMBINE_BEV_METADATA_KEY in record.metadata
        assert "pipeline_rejection" not in record.metadata
