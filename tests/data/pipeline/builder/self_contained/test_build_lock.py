"""Exclusive self-contained WDS build-session locking contracts."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.lock import BuildLock, BuildLockError
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.record import ProcessedRecord
from data.wds.spec import WDSBuildSpec


def test_builder_holds_lock_for_complete_session_lifetime(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Protect staging preparation, processing, and eventual publication."""

    output_root = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    try:
        with pytest.raises(BuildLockError, match="already active"):
            SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    finally:
        opened.close()

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(resumed, DatasetBuildSession)
    resumed.close()


def test_output_lock_serializes_different_build_specs(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Serialize every build targeting one final path, not only one build ID."""

    output = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(opened, DatasetBuildSession)
    different = replace(wds_spec, target_bytes=wds_spec.target_bytes + 1)
    try:
        with pytest.raises(BuildLockError, match="already active"):
            SelfContainedWDSBuilder().prepare(different, output)
    finally:
        opened.close()


def test_empty_finish_publishes_and_releases_build_lock(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Publish an empty session and release its build lock."""

    output_root = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    published = opened.finish()

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert resumed == published


def test_process_failure_releases_build_lock(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Release the session when transform-backed record production raises."""

    async def fail(
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Simulate a transform failure before a record checkpoint commits."""

        assert len(records) == 1
        raise RuntimeError("transform failed")

    output_root = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    with pytest.raises(RuntimeError, match="transform failed"):
        asyncio.run(
            opened.process_batch(
                processed_records[:1],
                fail,
            )
        )

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(resumed, DatasetBuildSession)
    resumed.close()


def test_existing_publication_lookup_respects_active_build_lock(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not return a publication while its build lifecycle is locked."""

    builder = SelfContainedWDSBuilder()
    lock = BuildLock.acquire(
        self_contained_dataset.root.parent
        / f".{self_contained_dataset.root.name}.build.lock"
    )
    try:
        with pytest.raises(BuildLockError, match="already active"):
            builder.prepare(
                wds_spec,
                self_contained_dataset.root,
            )
    finally:
        lock.close()

    assert (
        builder.prepare(
            wds_spec,
            self_contained_dataset.root,
        )
        == self_contained_dataset
    )


def test_existing_publication_returns_before_staging_validation(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid touching abandoned recovery state when publication already wins."""

    staging = (
        self_contained_dataset.root.parent
        / f".{self_contained_dataset.root.name}.incomplete-abandoned"
    )
    staging.mkdir()
    builder = SelfContainedWDSBuilder()

    def reject_staging_validation(path: Path) -> None:
        """Fail if publication reuse examines irrelevant staging state."""

        raise AssertionError(f"unexpected staging validation: {path}")

    monkeypatch.setattr(builder, "_validate_staging", reject_staging_validation)

    assert (
        builder.prepare(
            wds_spec,
            self_contained_dataset.root,
        )
        == self_contained_dataset
    )
