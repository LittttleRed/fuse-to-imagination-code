"""Tests for single-file Parquet schema inspection helpers."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.utils.schema.parquet import infer_parquet_schema, verify_parquet_schema


def _write_table(path: Path, schema: pa.Schema) -> None:
    """Write an empty Parquet table using the requested schema."""

    pq.write_table(pa.Table.from_pylist([], schema=schema), path)


def test_infer_parquet_schema_returns_structural_schema(tmp_path: Path) -> None:
    """Discard file metadata while preserving the physical field contract."""

    schema = pa.schema([pa.field("id", pa.string())], metadata={b"source": b"test"})
    path = tmp_path / "records.parquet"
    _write_table(path, schema)

    assert infer_parquet_schema(path) == schema.remove_metadata()


def test_verify_parquet_schema_accepts_matching_structure(tmp_path: Path) -> None:
    """Accept matching fields even when expected metadata differs."""

    schema = pa.schema([pa.field("id", pa.string())])
    path = tmp_path / "records.parquet"
    _write_table(path, schema)

    verify_parquet_schema(path, schema.with_metadata({b"source": b"expected"}))


def test_verify_parquet_schema_rejects_mismatched_structure(tmp_path: Path) -> None:
    """Reject a file whose physical fields differ from the expectation."""

    path = tmp_path / "records.parquet"
    _write_table(path, pa.schema([pa.field("id", pa.int64())]))

    with pytest.raises(ValueError, match="Parquet schema mismatch"):
        verify_parquet_schema(path, pa.schema([pa.field("id", pa.string())]))
