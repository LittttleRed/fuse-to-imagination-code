"""Atomic TAR shard writer contracts."""

from pathlib import Path

import pytest

from data.pipeline.builder.writers import TarShardWriter
from data.pipeline.record import ProcessedRecord
from data.utils.digest import file_sha256
from data.wds.sample import Sample, sample_key_for


def test_tar_writer_context_requires_explicit_finish(tmp_path: Path) -> None:
    """Reject normal TAR writer exit without successful finalization."""

    with pytest.raises(RuntimeError, match="TarShardWriter.*without finish"):
        with TarShardWriter(tmp_path, target_bytes=1024):
            pass


def test_tar_writer_uses_temporary_file_and_canonical_locations(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
) -> None:
    """Write pending shard bytes to .tmp while exposing canonical paths."""

    root = tmp_path / "staging"
    (root / "shards").mkdir(parents=True)
    record = processed_records[1]
    sample = Sample.from_processed(record)
    sample_key = sample_key_for(record.record_id)

    with TarShardWriter(root, target_bytes=1024) as writer:
        _, locations = writer.write(record, sample, sample_key)
        entries = writer.finish()

    assert entries[0].shard == "shards/shard-000000.tar"
    assert entries[0].sha256 == file_sha256(
        root / "shards/shard-000000.tar.tmp"
    )
    assert entries[0].byte_size == (
        root / "shards/shard-000000.tar.tmp"
    ).stat().st_size
    assert locations[0].shard == "shards/shard-000000.tar"
    assert (root / "shards/shard-000000.tar.tmp").is_file()
    assert not (root / "shards/shard-000000.tar").exists()
