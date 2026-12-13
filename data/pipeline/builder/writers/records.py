"""Deterministic Parquet writing for Project WDS records."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq

from data.utils.digest import Sha256Writer
from data.wds.records import RECORDS_SCHEMA, WDSRecord


_ROW_GROUP_SIZE: Final[int] = 4096


class RecordParquetWriter:
    """Write canonical WDS records in fixed, deterministic row groups."""

    def __init__(
        self,
        path: Path,
        schema_metadata: Mapping[bytes, bytes] | None = None,
    ) -> None:
        """Open a Parquet writer with optional merged schema metadata."""

        self._schema = RECORDS_SCHEMA
        if schema_metadata is not None:
            metadata = dict(RECORDS_SCHEMA.metadata or {})
            metadata.update(schema_metadata)
            self._schema = RECORDS_SCHEMA.with_metadata(metadata)

        sink = Sha256Writer(path.open("wb"))
        try:
            writer = pq.ParquetWriter(
                sink,
                self._schema,
                compression="zstd",
                version="2.6",
                data_page_version="2.0",
                write_statistics=True,
            )
        except Exception:
            sink.close()
            raise
        self._sink = sink
        self._writer = writer
        self._rows: list[dict[str, object]] = []
        self._closed: bool = False
        self._identity: tuple[str, int] | None = None
        self.record_count: int = 0

    def __enter__(self) -> RecordParquetWriter:
        """Return this open writer for context-managed use."""

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release unfinished output without masking an active exception."""

        if self._closed:
            return
        if exc_type is None:
            self._release()
            raise RuntimeError("RecordParquetWriter exited without finish()")
        try:
            self._release()
        except Exception:
            pass

    def write(self, record: WDSRecord) -> None:
        """Buffer one canonical record and flush a full fixed row group."""

        self.write_row(record.to_dict())

    def write_row(self, record: Mapping[str, object]) -> None:
        """Buffer one Arrow-compatible row for deterministic final merging."""

        if self._closed:
            raise RuntimeError("record Parquet writer is closed")
        self._rows.append(dict(record))
        self.record_count += 1
        if len(self._rows) == _ROW_GROUP_SIZE:
            self._flush()

    def finish(self) -> tuple[str, int]:
        """Finish records.parquet and return its SHA-256 and byte count."""

        if self._closed:
            raise RuntimeError("record Parquet writer is already finished")
        return self._release()

    def _release(self) -> tuple[str, int]:
        """Release the underlying Parquet writer exactly once."""

        if self._closed:
            if self._identity is None:
                raise RuntimeError("record Parquet writer did not finish successfully")
            return self._identity
        try:
            self._flush()
            self._writer.close()
            self._identity = (self._sink.sha256, self._sink.byte_count)
        finally:
            try:
                self._sink.close()
            finally:
                self._closed = True
        return self._identity

    def _flush(self) -> None:
        """Write the current non-empty row buffer as one row group."""

        if not self._rows:
            return
        table = pa.Table.from_pylist(self._rows, schema=self._schema)
        self._writer.write_table(table, row_group_size=len(self._rows))
        self._rows.clear()
