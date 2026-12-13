"""Single-file helpers for structural Parquet schema inference and verification."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def infer_parquet_schema(file: Path) -> pa.Schema:
    """Read one Parquet file's structural Arrow schema without metadata."""

    return pq.read_schema(file).remove_metadata()


def verify_parquet_schema(file: Path, expected: pa.Schema) -> None:
    """Require one Parquet file to use the expected structural Arrow schema."""

    actual = infer_parquet_schema(file)
    if actual != expected.remove_metadata():
        raise ValueError(f"Parquet schema mismatch: {file}")
