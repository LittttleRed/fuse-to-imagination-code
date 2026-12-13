"""Canonical WDS records.parquet reader contracts."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline.builder import PublishedDataset
from data.pipeline.error import DatasetProcessingError
from data.pipeline.source.wds import (
    WDSSource,
    WDSReader,
    WDSRecordReader,
)
from data.wds.records import RECORDS_SCHEMA


def test_wds_record_reader_yields_bounded_canonical_batches(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Restore the uniform records.parquet contract independently of recipe."""

    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )
    reader = WDSRecordReader(source, batch_size=2)
    batches = list(reader.read(self_contained_dataset.root))

    assert reader.source is source
    assert [len(batch) for batch in batches] == [2, 2]
    records = [record for batch in batches for record in batch]
    assert [record.record_id for record in records] == [
        "default/train/000000",
        "default/train/000001",
        "default/train/000002",
        "default/train/000003",
    ]
    assert [record.items[-1].text for record in records] == [
        "text only",
        "bytes",
        "oversized",
        "path",
    ]


def test_wds_reader_restores_payloads_and_metadata(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Restore the canonical ProcessedRecord contract for downstream transforms."""

    source = WDSSource.from_root(self_contained_dataset.root)
    batches = list(
        WDSReader(source, batch_size=2).read(
            self_contained_dataset.root
        )
    )
    records = [record for batch in batches for record in batch]

    assert [len(batch) for batch in batches] == [2, 2]
    assert [record.record_id for record in records] == [
        "default/train/000000",
        "default/train/000001",
        "default/train/000002",
        "default/train/000003",
    ]
    assert records[0].media == ()
    assert [record.media[0].payload for record in records[1:]] == [
        b"small-media",
        b"x" * 6000,
        b"path-backed-media",
    ]
    assert [record.metadata for record in records] == [
        {"source_row": index} for index in range(4)
    ]


def test_wds_reader_rejects_changed_media(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Verify each payload while restoring it from its persisted byte range."""

    rows = pq.read_table(
        self_contained_dataset.root / "records.parquet"
    ).to_pylist()
    location = rows[1]["locations"][0]
    shard = self_contained_dataset.root / location["shard"]
    content = bytearray(shard.read_bytes())
    content[location["offset"]] ^= 0xFF
    shard.write_bytes(content)
    source = WDSSource.from_root(self_contained_dataset.root)

    with pytest.raises(DatasetProcessingError, match="media hash mismatch"):
        list(WDSReader(source).read(self_contained_dataset.root))


def test_wds_record_reader_rejects_disagreeing_record_identity(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Reject a persisted identity that disagrees with its subset and split."""

    path = self_contained_dataset.root / "records.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["record_id"] = "other/train/000000"
    pq.write_table(pa.Table.from_pylist(rows, schema=RECORDS_SCHEMA), path)

    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )
    with pytest.raises(DatasetProcessingError, match="identity fields disagree"):
        list(WDSRecordReader(source).read(self_contained_dataset.root))


def test_wds_record_reader_rejects_unknown_media_reference(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Apply the shared persisted-row contract during bounded reading."""

    path = self_contained_dataset.root / "records.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1]["items"][0]["media_id"] = "missing"
    pq.write_table(pa.Table.from_pylist(rows, schema=RECORDS_SCHEMA), path)

    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )
    with pytest.raises(DatasetProcessingError, match="unknown media_id"):
        list(WDSRecordReader(source).read(self_contained_dataset.root))
