"""Shared fixtures for canonical Project WDS pipeline tests."""

import asyncio
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source.input import HfSnapshotInput
from data.wds.spec import WDSBuildSpec


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"
_HF_REVISION = "89abcdef0123456789abcdef0123456789abcdef"
_TEST_BATCH_SIZE = 2

type WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


def pytest_configure(config: pytest.Config) -> None:
    """Collect mirrored duplicate test basenames without package markers."""

    config.option.importmode = "importlib"


def _build_self_contained_wds_records(
    records: Iterable[ProcessedRecord],
    spec: WDSBuildSpec,
    output: Path,
    force_build_from_scratch: bool = False,
) -> PublishedDataset:
    """Drive a self-contained builder session from transformed test records."""

    output.parent.mkdir(parents=True, exist_ok=True)
    prepared = SelfContainedWDSBuilder().prepare(
        spec,
        output,
        force_build_from_scratch=force_build_from_scratch,
    )
    if isinstance(prepared, PublishedDataset):
        return prepared
    if not isinstance(prepared, DatasetBuildSession):
        raise TypeError("self-contained builder returned an invalid prepared state")

    iterator = iter(records)

    async def consume() -> PublishedDataset:
        while True:
            batch = tuple(
                record
                for _, record in zip(
                    range(_TEST_BATCH_SIZE),
                    iterator,
                    strict=False,
                )
            )
            if not batch:
                break
            await prepared.process_batch(
                batch,
                _return_batch,
            )
        return prepared.finish()

    try:
        return asyncio.run(consume())
    finally:
        close = getattr(iterator, "close", None)
        try:
            if callable(close):
                close()
        finally:
            prepared.close()


@pytest.fixture
def build_self_contained_wds() -> WDSBuildDriver:
    """Return a test-only driver for transformed self-contained records."""

    return _build_self_contained_wds_records


@pytest.fixture
def processed_records(tmp_path: Path) -> tuple[ProcessedRecord, ...]:
    """Create ordered records covering text, bytes, oversized, and path media."""

    path_payload = tmp_path / "payload.bin"
    path_payload.write_bytes(b"path-backed-media")

    def record(
        record_id: str,
        text: str,
        payload: bytes | Path | None,
    ) -> ProcessedRecord:
        """Create one canonical record with optional media."""

        if payload is None:
            media: tuple[MediaInput, ...] = ()
            items = (RecordItem(type="text", role="user", text=text),)
        else:
            media = (
                MediaInput(
                    media_id="m0",
                    extension="jpg",
                    mime_type="image/jpeg",
                    payload=payload,
                    width=16,
                    height=16,
                ),
            )
            items = (
                RecordItem(
                    type="image",
                    role="user",
                    media_id="m0",
                    media_role="understanding",
                ),
                RecordItem(type="text", role="user", text=text),
            )

        return ProcessedRecord(
            subset="default",
            split="train",
            id=record_id,
            media=media,
            items=items,
            metadata={"source_row": int(record_id)},
        )

    return (
        record("000000", "text only", None),
        record("000001", "bytes", b"small-media"),
        record("000002", "oversized", b"x" * 6000),
        record("000003", "path", path_payload),
    )


@pytest.fixture
def wds_spec() -> WDSBuildSpec:
    """Create one deterministic self-contained WDS build specification."""

    return WDSBuildSpec(
        dataset_id="synthetic",
        inputs=(
            HfSnapshotInput(
                repo_id="owner/synthetic",
                revision=_HF_REVISION,
                mappings=(
                    {
                        "selector": {"split": "train"},
                        "subset": "default",
                        "split": "train",
                    },
                ),
            ),
        ),
        code_revision=_CODE_REVISION,
        target_bytes=5000,
    )


async def _return_batch(
    records: tuple[ProcessedRecord, ...],
) -> tuple[ProcessedRecord, ...]:
    """Return one already transformed test batch."""

    return records


@pytest.fixture
def self_contained_dataset(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> PublishedDataset:
    """Publish the shared records as one validated WDS revision."""

    return build_self_contained_wds(
        processed_records,
        wds_spec,
        tmp_path / "synthetic",
        False,
    )
