"""Bounded reader for canonical Project WDS records.parquet rows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import BinaryIO

import pyarrow.parquet as pq

from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord
from data.pipeline.source.base import SourceReader
from data.wds.records import (
    RECORDS_SCHEMA,
    WDSRecord,
    wds_record_from_row,
)


class WDSRecordReader(SourceReader[WDSRecord]):
    """Stream persisted records from any canonical Project WDS dataset."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[WDSRecord, ...], None, None]:
        """Yield bounded batches in strict canonical record order."""

        records_path = root.expanduser().resolve() / "records.parquet"
        with records_path.open("rb") as file:
            parquet = pq.ParquetFile(file)
            if parquet.schema_arrow != RECORDS_SCHEMA:
                raise DatasetProcessingError(
                    "records.parquet does not use the canonical schema"
                )

            previous_key: tuple[str, str, str] | None = None
            for batch in parquet.iter_batches(batch_size=self._batch_size):
                try:
                    records = tuple(
                        wds_record_from_row(row) for row in batch.to_pylist()
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise DatasetProcessingError(
                        f"records.parquet contains an invalid logical row: {error}"
                    ) from error

                for record in records:
                    item_id = record.record_id.rsplit("/", 1)[-1]
                    ordering_key = (
                        record.subset,
                        record.split,
                        item_id,
                    )
                    if previous_key is not None and ordering_key <= previous_key:
                        raise DatasetProcessingError(
                            "records.parquet is not in strict canonical order"
                        )
                    previous_key = ordering_key

                yield records


class WDSReader(SourceReader[ProcessedRecord]):
    """Restore canonical build-time records from self-contained Project WDS."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded records with verified media payload bytes."""

        resolved_root = root.expanduser().resolve()
        rows = WDSRecordReader(
            self._source,
            batch_size=self._batch_size,
        ).read(resolved_root)
        shard_path: Path | None = None
        shard_file: BinaryIO | None = None
        try:
            with closing(rows) as batches:
                for batch in batches:
                    processed: list[ProcessedRecord] = []
                    for record in batch:
                        media_inputs: list[MediaInput] = []
                        for media, location in zip(
                            record.media,
                            record.locations,
                            strict=True,
                        ):
                            if (
                                location.dataset_id is not None
                                or location.revision is not None
                            ):
                                raise DatasetProcessingError(
                                    "WDS build input currently requires "
                                    "self-contained media locations"
                                )

                            next_shard_path = resolved_root / location.shard
                            if next_shard_path != shard_path:
                                if shard_file is not None:
                                    shard_file.close()
                                try:
                                    shard_file = next_shard_path.open("rb")
                                except OSError as error:
                                    raise DatasetProcessingError(
                                        f"cannot open WDS shard {location.shard}: "
                                        f"{error}"
                                    ) from error
                                shard_path = next_shard_path

                            if shard_file is None:
                                raise RuntimeError("WDS shard reader was not opened")
                            try:
                                shard_file.seek(location.offset)
                                payload = shard_file.read(location.size)
                            except OSError as error:
                                raise DatasetProcessingError(
                                    f"cannot read WDS media {location.member}: {error}"
                                ) from error
                            if len(payload) != location.size:
                                raise DatasetProcessingError(
                                    f"short WDS media read: {location.member}"
                                )
                            if hashlib.sha256(payload).hexdigest() != media.sha256:
                                raise DatasetProcessingError(
                                    f"WDS media hash mismatch: {location.member}"
                                )

                            media_inputs.append(
                                MediaInput(
                                    media_id=media.media_id,
                                    extension=media.member.rsplit(".", 1)[-1],
                                    mime_type=media.mime_type,
                                    payload=payload,
                                    width=media.width,
                                    height=media.height,
                                )
                            )

                        metadata = json.loads(record.metadata_json)
                        if not isinstance(metadata, dict):
                            raise DatasetProcessingError(
                                "WDS record metadata must be a JSON object"
                            )
                        processed.append(
                            ProcessedRecord(
                                subset=record.subset,
                                split=record.split,
                                id=record.record_id.rsplit("/", 1)[-1],
                                media=tuple(media_inputs),
                                items=record.items,
                                metadata=metadata,
                            )
                        )
                    yield tuple(processed)
        finally:
            if shard_file is not None:
                shard_file.close()
