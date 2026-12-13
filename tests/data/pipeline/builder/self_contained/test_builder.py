"""Deterministic self-contained WDS builder contracts."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest

import data.pipeline.builder.wds as wds_builder
from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.wds.records import RECORDS_SCHEMA
from data.wds.sample import sample_key_for
from data.wds.shard_manifest import read_shard_manifest
from data.wds.spec import WDSBuildSpec
from data.wds.success_marker import SuccessMarker
from data.wds.validation.dataset import validate_published_dataset

type WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


async def _return_records(
    records: tuple[ProcessedRecord, ...],
) -> tuple[ProcessedRecord, ...]:
    """Return one transformed batch."""

    return records


def _files(root: Path) -> dict[str, bytes]:
    """Read every published artifact by canonical relative path."""

    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_builds_deterministic_self_contained_wds(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Produce identical revisions and bytes from the same ordered records."""

    first = build_self_contained_wds(
        processed_records,
        wds_spec,
        tmp_path / "output-a",
        False,
    )
    second = build_self_contained_wds(
        processed_records,
        wds_spec,
        tmp_path / "output-b",
        False,
    )

    assert first.revision == second.revision
    assert first.root == tmp_path / "output-a"
    assert first.root.name != first.revision
    assert _files(first.root) == _files(second.root)
    assert validate_published_dataset(first.root).revision == first.revision
    assert set(_files(first.root)) == {
        "_SUCCESS",
        "dataset.json",
        "records.parquet",
            "shard-manifest.jsonl",
            "shards/shard-000000.tar",
            "shards/shard-000001.tar",
            "shards/shard-000002.tar",
    }


def test_media_locations_resolve_to_written_payloads(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Bind every persisted media locator to its exact TAR payload bytes."""

    rows = pq.read_table(self_contained_dataset.root / "records.parquet").to_pylist()
    expected_payloads = {
        "default/train/000001": b"small-media",
        "default/train/000002": b"x" * 6000,
        "default/train/000003": b"path-backed-media",
    }

    for row in rows:
        if row["record_id"] not in expected_payloads:
            assert row["media"] == []
            assert row["locations"] == []
            continue
        media = row["media"][0]
        location = row["locations"][0]
        with (self_contained_dataset.root / location["shard"]).open("rb") as file:
            file.seek(location["offset"])
            actual = file.read(location["size"])
        assert actual == expected_payloads[row["record_id"]]
        assert hashlib.sha256(actual).hexdigest() == media["sha256"]
        assert row["sample_key"] == sample_key_for(row["record_id"])


def test_build_session_rolls_shards_at_record_boundaries(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Keep shard layout independent of transform invocation batch size."""

    spec = replace(wds_spec, dataset_id="grouped", target_bytes=1)
    output_root = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    asyncio.run(
        opened.process_batch(
            processed_records[:2],
            _return_records,
        )
    )
    published = opened.finish()

    entries = read_shard_manifest(published.root / "shard-manifest.jsonl")
    assert len(entries) == 2
    assert all(entry.record_count == 1 for entry in entries)
    assert pq.read_table(published.root / "records.parquet").num_rows == 2


def test_build_session_publishes_canonical_empty_dataset(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Publish an empty source without creating an empty TAR shard."""

    output_root = tmp_path / "output"
    builder = SelfContainedWDSBuilder()
    opened = builder.prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    published = opened.finish()

    parquet = pq.ParquetFile(published.root / "records.parquet")
    marker = SuccessMarker.read(published.root / "_SUCCESS")
    assert parquet.schema_arrow == RECORDS_SCHEMA
    assert parquet.metadata.num_rows == 0
    assert read_shard_manifest(published.root / "shard-manifest.jsonl") == ()
    assert (published.root / "shard-manifest.jsonl").read_bytes() == b""
    assert list((published.root / "shards").iterdir()) == []
    assert marker.artifacts["records.parquet"].count == 0
    assert marker.artifacts["shard-manifest.jsonl"].count == 0
    assert validate_published_dataset(published.root).revision == published.revision
    assert (
        validate_published_dataset(published.root, strict=True).revision
        == published.revision
    )
    assert builder.prepare(wds_spec, output_root) == published


def test_returns_an_existing_successful_revision_without_rebuilding(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Return a matching successful revision without consuming input again."""

    def records() -> Iterator[ProcessedRecord]:
        """Fail if an existing publication requests transformed records."""

        raise AssertionError("existing publication must not consume records")
        yield

    rebuilt = build_self_contained_wds(
        records(),
        wds_spec,
        self_contained_dataset.root,
        False,
    )

    assert rebuilt == self_contained_dataset
    assert validate_published_dataset(rebuilt.root).revision == rebuilt.revision


def test_force_rebuild_deletes_and_replaces_matching_publication(
    self_contained_dataset: PublishedDataset,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recompute source records after deleting validated complete output."""

    generated_metadata = self_contained_dataset.root / ".nv-meta"
    generated_metadata.mkdir()
    (generated_metadata / "sentinel").write_text("old\n", encoding="utf-8")
    consumed = False
    strict_validation_calls = 0

    def count_validation(root: Path, *, strict: bool = False) -> object:
        """Count the single complete pre-deletion audit."""

        nonlocal strict_validation_calls
        assert strict
        strict_validation_calls += 1
        return validate_published_dataset(root, strict=strict)

    monkeypatch.setattr(
        wds_builder,
        "validate_published_dataset",
        count_validation,
    )

    def records() -> Iterator[ProcessedRecord]:
        """Expose whether force bypasses the matching publication."""

        nonlocal consumed
        consumed = True
        yield from processed_records

    rebuilt = build_self_contained_wds(
        records(),
        wds_spec,
        self_contained_dataset.root,
        True,
    )

    assert consumed
    assert strict_validation_calls == 1
    assert rebuilt.revision == self_contained_dataset.revision
    assert not (rebuilt.root / ".nv-meta").exists()
    assert validate_published_dataset(rebuilt.root, strict=True).revision == (
        rebuilt.revision
    )


def test_force_rebuild_leaves_other_output_untouched(
    tmp_path: Path,
    self_contained_dataset: PublishedDataset,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Limit destructive replacement to the explicitly selected final root."""

    changed = replace(
        processed_records[0],
        metadata={"source_row": 999},
    )
    conflicting = build_self_contained_wds(
        (changed, *processed_records[1:]),
        wds_spec,
        tmp_path / "conflicting-output",
        False,
    )
    rebuilt = build_self_contained_wds(
        processed_records,
        wds_spec,
        self_contained_dataset.root,
        True,
    )

    assert rebuilt.revision == self_contained_dataset.revision
    assert conflicting.root.is_dir()
    assert validate_published_dataset(conflicting.root).revision == conflicting.revision


def test_force_refuses_to_delete_invalid_matching_publication(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Keep a complete root when strict pre-deletion validation fails."""

    shard = self_contained_dataset.root / "shards/shard-000000.tar"
    content = bytearray(shard.read_bytes())
    content[1024] ^= 0xFF
    shard.write_bytes(content)

    with pytest.raises(WDSBuildError, match="invalid matching publication"):
        SelfContainedWDSBuilder().prepare(
            wds_spec,
            self_contained_dataset.root,
            force_build_from_scratch=True,
        )

    assert self_contained_dataset.root.is_dir()
