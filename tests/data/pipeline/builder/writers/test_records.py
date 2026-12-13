"""Explicit records.parquet writer finalization contracts."""

from pathlib import Path

import pytest

from data.pipeline.builder.writers import RecordParquetWriter
from data.utils.digest import file_sha256


def test_record_writer_context_requires_explicit_finish(tmp_path: Path) -> None:
    """Reject normal records writer exit without successful finalization."""

    with pytest.raises(RuntimeError, match="RecordParquetWriter.*without finish"):
        with RecordParquetWriter(tmp_path / "records.parquet"):
            pass


def test_record_writer_reports_the_hash_computed_while_writing(
    tmp_path: Path,
) -> None:
    """Return the exact Parquet identity without a producer-side readback."""

    path = tmp_path / "records.parquet"
    with RecordParquetWriter(path) as writer:
        sha256, byte_size = writer.finish()

    assert sha256 == file_sha256(path)
    assert byte_size == path.stat().st_size
