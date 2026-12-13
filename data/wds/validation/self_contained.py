"""Strict self-contained TAR, records, and shard-manifest validation."""

from __future__ import annotations

import hashlib
import tarfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from data.utils.digest import Sha256Reader
from data.wds.artifact import Artifact
from data.wds.records import RECORDS_SCHEMA, WDSRecord, wds_record_from_row
from data.wds.shard_manifest import (
    ShardManifestEntry,
    read_shard_manifest,
)
from data.utils.fs import validate_physical_tree
from data.utils.json import canonical_json_bytes


_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_RECORD_VALIDATION_BATCH_SIZE = 1


def validate_self_contained_content(
    root: Path,
    *,
    strict: bool,
    allow_recovery_artifacts: bool = False,
) -> Mapping[str, Artifact]:
    """Validate a self-contained WDS content tree and compute its artifacts."""

    shard_entries = _read_dataset_control(
        root,
        allow_recovery_artifacts=allow_recovery_artifacts,
    )
    if strict:
        record_count = _validate_shards_and_records(root, shard_entries)
    else:
        record_count = _validate_fast_records(root)
        _validate_fast_shards(root, shard_entries)
        manifest_record_count = sum(entry.record_count for entry in shard_entries)
        if manifest_record_count != record_count:
            raise ValueError(
                "records.parquet row count does not match shard-manifest.jsonl"
            )
    return {
        "records": Artifact.from_path(
            root / "records.parquet",
            count=record_count,
        ),
        "shards": Artifact.from_path(
            root / "shard-manifest.jsonl",
            count=len(shard_entries),
        ),
    }


def _validate_content_tree(
    root: Path,
    *,
    allow_recovery_artifacts: bool,
) -> None:
    """Validate required and allowed self-contained dataset artifacts."""

    validate_physical_tree(root, context="self-contained dataset")
    required_files = {"dataset.json", "records.parquet", "shard-manifest.jsonl"}
    for name in required_files:
        if not (root / name).is_file():
            raise ValueError(f"missing dataset artifact: {name}")
    if not (root / "shards").is_dir():
        raise ValueError("missing shards directory")

    allowed = required_files | {"shards", ".nv-meta", "_SUCCESS"}
    if allow_recovery_artifacts:
        allowed |= {"dataset.incomplete.json", "records"}
    unexpected = sorted(
        path.name for path in root.iterdir() if path.name not in allowed
    )
    if unexpected:
        raise ValueError(f"unexpected dataset artifacts: {unexpected}")


def _read_dataset_control(
    root: Path,
    *,
    allow_recovery_artifacts: bool,
) -> tuple[ShardManifestEntry, ...]:
    """Read the shard manifest and require its exact physical shard set."""

    if not root.is_dir():
        raise ValueError(f"dataset root does not exist: {root}")
    _validate_content_tree(
        root,
        allow_recovery_artifacts=allow_recovery_artifacts,
    )
    shard_entries = read_shard_manifest(root / "shard-manifest.jsonl")
    shard_paths = tuple((root / "shards").iterdir())
    if allow_recovery_artifacts:
        unexpected_recovery = sorted(
            path.name
            for path in shard_paths
            if path.suffix != ".tar"
            and not (
                path.is_file()
                and path.name.startswith("shard-")
                and path.name.endswith(".complete.parquet")
            )
        )
        if unexpected_recovery:
            raise ValueError(
                f"unexpected recovery shard artifacts: {unexpected_recovery}"
            )
        shard_paths = tuple(path for path in shard_paths if path.suffix == ".tar")

    actual_shards = sorted(path.relative_to(root).as_posix() for path in shard_paths)
    expected_shards = [entry.shard for entry in shard_entries]
    if actual_shards != expected_shards:
        raise ValueError("shard directory does not match shard-manifest.jsonl")
    return shard_entries


def _validate_fast_records(root: Path) -> int:
    """Validate the records Parquet footer and return its row count."""

    with (root / "records.parquet").open("rb") as file:
        parquet = pq.ParquetFile(file)
        if parquet.schema_arrow != RECORDS_SCHEMA:
            raise ValueError("records.parquet does not use the canonical schema")
        return parquet.metadata.num_rows


def _validate_fast_shards(
    root: Path,
    shard_entries: tuple[ShardManifestEntry, ...],
) -> None:
    """Validate shard presence and sizes without reading payload bytes."""

    for entry in shard_entries:
        shard = root / entry.shard
        if not shard.is_file():
            raise ValueError(f"missing shard: {entry.shard}")
        if shard.stat().st_size != entry.byte_size:
            raise ValueError(f"shard byte size mismatch: {entry.shard}")


def _iter_record_rows(
    path: Path,
    *,
    allow_schema_metadata: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream canonical records.parquet rows in bounded Arrow batches."""

    with path.open("rb") as file:
        parquet = pq.ParquetFile(file)
        schema = parquet.schema_arrow
        if allow_schema_metadata:
            schema = schema.remove_metadata()
        if schema != RECORDS_SCHEMA:
            raise ValueError("records.parquet does not use the canonical schema")
        # Generated trajectories can carry large provider transcripts in one
        # Parquet row group. Keep strict validation bounded instead of
        # materializing thousands of those rows at once.
        for batch in parquet.iter_batches(batch_size=_RECORD_VALIDATION_BATCH_SIZE):
            yield from batch.to_pylist()


def _read_member_bytes(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
) -> bytes:
    """Read one complete TAR member or reject a truncated payload."""

    extracted = tar.extractfile(member)
    if extracted is None:
        raise ValueError(f"cannot read TAR member: {member.name}")
    data = extracted.read()
    if len(data) != member.size:
        raise ValueError(f"short read from TAR member: {member.name}")
    return data


def _hash_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    """Hash one TAR member while the sequential reader consumes it."""

    extracted = tar.extractfile(member)
    if extracted is None:
        raise ValueError(f"cannot read TAR member: {member.name}")
    digest = hashlib.sha256()
    byte_count = 0
    while chunk := extracted.read(_HASH_CHUNK_BYTES):
        digest.update(chunk)
        byte_count += len(chunk)
    if byte_count != member.size:
        raise ValueError(f"short read from TAR member: {member.name}")
    return digest.hexdigest()


def _validate_tar_metadata(member: tarfile.TarInfo) -> None:
    """Require deterministic metadata for one regular TAR member."""

    if member.mtime != 0 or member.uid != 0 or member.gid != 0:
        raise ValueError(f"non-canonical TAR ownership metadata: {member.name}")
    if member.uname or member.gname or member.mode != 0o644:
        raise ValueError(f"non-canonical TAR name or mode metadata: {member.name}")
    if not member.isfile():
        raise ValueError(f"WDS member is not a regular file: {member.name}")


def _validate_record(
    record: WDSRecord,
    shard_entry: ShardManifestEntry,
    tar: tarfile.TarFile,
    members: Iterator[tarfile.TarInfo],
) -> None:
    """Cross-check one Parquet record against its TAR sample and locators."""

    record_id = record.record_id
    sample_key = record.sample_key

    json_member_name = f"{sample_key}.json"
    json_info = _next_member(members, json_member_name, shard_entry.shard)
    expected_record = {
        "record_id": record_id,
        "media": [
            {"media_id": media.media_id, "member": media.member}
            for media in record.media
        ],
        "items": [item.to_dict() for item in record.items],
    }
    if _read_member_bytes(tar, json_info) != canonical_json_bytes(expected_record):
        raise ValueError(
            f"key JSON is not canonical or does not match records.parquet: {record_id}"
        )

    for media_item, location in zip(
        record.media,
        record.locations,
        strict=True,
    ):
        if location.dataset_id is not None or location.revision is not None:
            raise ValueError(
                f"self-contained locator has external identity: {record_id}"
            )
        if location.shard != shard_entry.shard:
            raise ValueError(f"record locator points to the wrong shard: {record_id}")

        actual_member_name = f"{sample_key}.{media_item.member}"
        if location.member != actual_member_name:
            raise ValueError(f"non-canonical media member locator for {record_id}")
        tar_info = _next_member(members, actual_member_name, shard_entry.shard)
        if tar_info.offset_data != location.offset:
            raise ValueError(f"media offset mismatch for {actual_member_name}")
        if tar_info.size != location.size:
            raise ValueError(f"media size mismatch for {actual_member_name}")
        actual_sha256 = _hash_member(tar, tar_info)
        if actual_sha256 != media_item.sha256:
            raise ValueError(f"media SHA-256 mismatch for {actual_member_name}")


def _next_member(
    members: Iterator[tarfile.TarInfo],
    expected_name: str,
    shard_name: str,
) -> tarfile.TarInfo:
    """Consume the next canonical member in exact sample order."""

    try:
        member = next(members)
    except StopIteration as error:
        raise ValueError(f"missing TAR member: {expected_name}") from error
    _validate_tar_metadata(member)
    if member.name != expected_name:
        raise ValueError(f"TAR members are not contiguous and canonical: {shard_name}")
    return member


def _validate_shard(
    root: Path,
    shard_entry: ShardManifestEntry,
    rows: Iterator[dict[str, Any]],
    previous_key: tuple[str, str, str] | None,
) -> tuple[int, tuple[str, str, str] | None]:
    """Validate one shard in one forward pass over its physical bytes."""

    shard_path = root / shard_entry.shard
    if not shard_path.is_file():
        raise ValueError(f"missing shard: {shard_entry.shard}")
    if shard_path.stat().st_size != shard_entry.byte_size:
        raise ValueError(f"shard byte size mismatch: {shard_entry.shard}")

    record_count = 0
    first_record_id: str | None = None
    last_record_id: str | None = None
    with shard_path.open("rb") as file:
        hashing_reader = Sha256Reader(file)
        with tarfile.open(
            fileobj=hashing_reader,  # type: ignore[arg-type]
            mode="r|",
        ) as tar:
            members = iter(tar)
            for _ in range(shard_entry.record_count):
                try:
                    row = next(rows)
                except StopIteration as error:
                    raise ValueError(
                        "records.parquet has fewer rows than shards"
                    ) from error
                record = wds_record_from_row(row)
                ordering_key = (
                    record.subset,
                    record.split,
                    record.record_id.rsplit("/", 1)[-1],
                )
                if previous_key is not None and ordering_key <= previous_key:
                    raise ValueError("records.parquet is not in strict canonical order")
                previous_key = ordering_key

                first_record_id = first_record_id or record.record_id
                last_record_id = record.record_id
                _validate_record(record, shard_entry, tar, members)
                record_count += 1

            try:
                extra_member = next(members)
            except StopIteration:
                extra_member = None
            if extra_member is not None:
                raise ValueError(
                    f"TAR members are not contiguous and canonical: {shard_entry.shard}"
                )

        while hashing_reader.read(_HASH_CHUNK_BYTES):
            pass

    if hashing_reader.byte_count != shard_entry.byte_size:
        raise ValueError(f"shard byte size mismatch: {shard_entry.shard}")
    if hashing_reader.sha256 != shard_entry.sha256:
        raise ValueError(f"shard SHA-256 mismatch: {shard_entry.shard}")
    if first_record_id != shard_entry.first_record_id:
        raise ValueError(f"first_record_id mismatch: {shard_entry.shard}")
    if last_record_id != shard_entry.last_record_id:
        raise ValueError(f"last_record_id mismatch: {shard_entry.shard}")
    return record_count, previous_key


def validate_self_contained_shard(
    root: Path,
    entry: ShardManifestEntry,
    records_path: Path,
) -> None:
    """Audit one recovered shard checkpoint in one sequential TAR pass."""

    rows = _iter_record_rows(records_path, allow_schema_metadata=True)
    _validate_shard(root, entry, rows, None)
    try:
        next(rows)
    except StopIteration:
        return
    raise ValueError("shard checkpoint has more rows than its TAR")


def _validate_shards_and_records(
    root: Path,
    shard_entries: tuple[ShardManifestEntry, ...],
) -> int:
    """Validate all shard bytes, member order, and persisted records."""

    rows = _iter_record_rows(root / "records.parquet")
    previous_key: tuple[str, str, str] | None = None
    record_count = 0

    for expected_index, shard_entry in enumerate(shard_entries):
        expected_shard = f"shards/shard-{expected_index:06d}.tar"
        if shard_entry.shard != expected_shard:
            raise ValueError("shard manifest is not in canonical contiguous order")
        shard_count, previous_key = _validate_shard(
            root,
            shard_entry,
            rows,
            previous_key,
        )
        record_count += shard_count

    try:
        next(rows)
    except StopIteration:
        return record_count
    raise ValueError("records.parquet has more rows than shards")
