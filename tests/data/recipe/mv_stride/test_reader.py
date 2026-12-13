"""MV-STRIDE selected-row reader tests."""

from __future__ import annotations

from pathlib import Path

from data.combine_bev.contracts.manifest import COMBINE_BEV_METADATA_KEY
from data.recipe.mv_stride.constants import MV_STRIDE_METADATA_KEY
from data.recipe.mv_stride.reader import MVStrideReader
from data.recipe.mv_stride.source import MVStrideSource
from data.spatial_interleave.contracts import SPATIAL_INTERLEAVE_METADATA_KEY


def test_reader_maps_both_sources_and_normalizes_answer_formats(
    mv_stride_source_root: Path,
) -> None:
    """Split A-D options while preserving open atomic answers."""

    source = MVStrideSource.from_path(mv_stride_source_root)
    reader = MVStrideReader(source, batch_size=1)

    records = [
        record
        for batch in reader.read(source.resolve(mv_stride_source_root))
        for record in batch
    ]

    assert [record.id for record in records] == [
        "infinigen:000000",
        "scannetpp:000000",
    ]
    first_manifest = records[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    second_manifest = records[1].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert first_manifest["question"] == "Where is the chair?"
    assert first_manifest["answer"] == "A"
    assert first_manifest["options"] == {
        "A": "left",
        "B": "right",
        "C": "front",
        "D": "behind",
    }
    assert second_manifest["answer"] == "forward"
    assert second_manifest["options"] == {}
    for record in records:
        assert len(record.media) == 2
        assert MV_STRIDE_METADATA_KEY in record.metadata
        assert SPATIAL_INTERLEAVE_METADATA_KEY in record.metadata
        assert COMBINE_BEV_METADATA_KEY in record.metadata
