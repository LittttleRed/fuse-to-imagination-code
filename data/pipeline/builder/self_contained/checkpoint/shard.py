"""Immutable completed-shard checkpoints for resumable WDS builds."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pyarrow.parquet as pq

from data.pipeline.builder.self_contained.checkpoint.record import (
    read_record_checkpoint,
)
from data.pipeline.builder.self_contained.recovery import require_recovery_file
from data.pipeline.builder.writers import RecordParquetWriter, TarShardWriter
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.utils.fs import fsync_directory, fsync_file
from data.utils.json import canonical_json_bytes
from data.wds.records import WDSRecord
from data.wds.sample import Sample, sample_key_for
from data.wds.shard_manifest import ShardManifestEntry
from data.wds.validation.self_contained import validate_self_contained_shard


_CHECKPOINT_METADATA_KEY: Final[bytes] = b"wds.checkpoint"
_ROW_GROUP_SIZE: Final[int] = 4096
@dataclass(frozen=True)
class CompletedShardCheckpoint:
    """One validated immutable shard and its consumed ordinal range."""

    path: Path
    entry: ShardManifestEntry
    ordinal_start: int
    ordinal_end: int


def commit_completed_shard(
    *,
    staging: Path,
    build_id: str,
    target_bytes: int,
    shard_index: int,
    pending: Sequence[tuple[int, Path]],
    pending_footprint: int,
) -> CompletedShardCheckpoint:
    """Materialize and atomically commit one completed self-contained shard."""

    shard_name = f"shard-{shard_index:06d}.tar"
    shard_path = staging / "shards" / shard_name
    shard_temporary = shard_path.with_name(f"{shard_name}.tmp")
    checkpoint_path = shard_path.with_name(f"shard-{shard_index:06d}.complete.parquet")
    checkpoint_temporary = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp")
    ordinal_start = pending[0][0]
    ordinal_end = pending[-1][0]
    committed = False

    try:
        rows: list[WDSRecord] = []
        with TarShardWriter(
            staging,
            target_bytes=max(target_bytes, pending_footprint),
            start_index=shard_index,
        ) as shard_writer:
            for ordinal, record_path in pending:
                record = read_record_checkpoint(
                    record_path,
                    build_id=build_id,
                    ordinal=ordinal,
                    verify_payload=False,
                )
                rows.append(_project_record(record, shard_writer))
            entries = shard_writer.finish()

        if len(entries) != 1:
            raise WDSBuildError("one pending input span produced multiple shards")

        entry = entries[0]
        fsync_file(shard_temporary)
        write_completed_shard_checkpoint(
            checkpoint_temporary,
            build_id=build_id,
            ordinal_start=ordinal_start,
            ordinal_end=ordinal_end,
            entry=entry,
            records=rows,
        )
        fsync_file(checkpoint_temporary)
        shard_temporary.rename(shard_path)
        fsync_directory(shard_path.parent)
        checkpoint_temporary.rename(checkpoint_path)
        fsync_directory(checkpoint_path.parent)
        committed = True

        for _, record_path in pending:
            shutil.rmtree(record_path, ignore_errors=True)
        return CompletedShardCheckpoint(
            checkpoint_path,
            entry,
            ordinal_start,
            ordinal_end,
        )

    finally:
        if not committed:
            shard_temporary.unlink(missing_ok=True)
            checkpoint_temporary.unlink(missing_ok=True)
            if checkpoint_path.exists():
                committed = True
            elif shard_path.exists():
                shard_path.unlink()


def _project_record(
    record: ProcessedRecord,
    shard_writer: TarShardWriter,
) -> WDSRecord:
    """Write one sample to TAR and return its canonical metadata row."""

    sample_key = sample_key_for(record.record_id)
    sample = Sample.from_processed(record)
    media, locations = shard_writer.write(record, sample, sample_key)
    return WDSRecord.from_processed(
        record,
        sample_key=sample_key,
        media=media,
        locations=locations,
    )


def write_completed_shard_checkpoint(
    path: Path,
    *,
    build_id: str,
    ordinal_start: int,
    ordinal_end: int,
    entry: ShardManifestEntry,
    records: Sequence[WDSRecord],
) -> None:
    """Write one Parquet commit marker containing a shard's canonical rows."""

    metadata = canonical_json_bytes(
        {
            "format": "wds-shard-checkpoint/v2",
            "build_id": build_id,
            "ordinal_start": ordinal_start,
            "ordinal_end": ordinal_end,
            "shard": entry.to_dict(),
        }
    )
    with RecordParquetWriter(
        path,
        schema_metadata={_CHECKPOINT_METADATA_KEY: metadata},
    ) as writer:
        for record in records:
            writer.write(record)
        writer.finish()


def read_completed_shard_checkpoint(
    path: Path,
    *,
    root: Path,
    build_id: str,
) -> CompletedShardCheckpoint:
    """Validate one completed shard checkpoint and its committed TAR bytes."""

    try:
        require_recovery_file(
            path,
            context="completed shard checkpoint",
        )
        parquet = pq.ParquetFile(path)
        schema_metadata = parquet.schema_arrow.metadata or {}
        metadata_bytes = schema_metadata.get(_CHECKPOINT_METADATA_KEY)
        if metadata_bytes is None:
            raise ValueError("checkpoint metadata is missing")
        value = json.loads(metadata_bytes)
        if not isinstance(value, dict):
            raise ValueError("checkpoint metadata must be an object")
        if set(value) != {
            "format",
            "build_id",
            "ordinal_start",
            "ordinal_end",
            "shard",
        }:
            raise ValueError("checkpoint metadata has invalid fields")
        if value["format"] != "wds-shard-checkpoint/v2":
            raise ValueError("unsupported shard checkpoint format")
        if value["build_id"] != build_id:
            raise ValueError("shard checkpoint build identity mismatch")

        entry_value = value["shard"]
        if not isinstance(entry_value, dict):
            raise ValueError("shard checkpoint entry must be an object")
        entry = ShardManifestEntry.from_dict(entry_value)

        ordinal_start = value["ordinal_start"]
        ordinal_end = value["ordinal_end"]
        if type(ordinal_start) is not int or type(ordinal_end) is not int:
            raise TypeError("shard checkpoint ordinals must be integers")
        if ordinal_start < 0 or ordinal_end < ordinal_start:
            raise ValueError("shard checkpoint ordinal range is invalid")
        if ordinal_end - ordinal_start + 1 != entry.record_count:
            raise ValueError("shard checkpoint ordinal count mismatch")

        shard_path = root / entry.shard
        require_recovery_file(
            shard_path,
            context="completed shard TAR",
        )
        validate_self_contained_shard(root, entry, path)
        return CompletedShardCheckpoint(
            path,
            entry,
            ordinal_start,
            ordinal_end,
        )
    except Exception as error:
        raise WDSBuildError(f"invalid completed shard checkpoint: {path}") from error


def iter_completed_rows(path: Path) -> Iterator[Mapping[str, object]]:
    """Stream Arrow-compatible WDS rows from a completed shard checkpoint."""

    require_recovery_file(path, context="completed shard checkpoint")
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=_ROW_GROUP_SIZE):
        yield from batch.to_pylist()
