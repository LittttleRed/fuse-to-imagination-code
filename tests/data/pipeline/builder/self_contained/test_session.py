"""Self-contained WDS build-session ordering and resume contracts."""

import asyncio
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

import data.pipeline.builder.self_contained.session as session_module
from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord, RecordItem
from data.wds.spec import WDSBuildSpec


type WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


def _output_root(tmp_path: Path) -> Path:
    """Return one absent final publication root."""

    output_root = tmp_path / "output"
    return output_root


def _staging(output: Path) -> Path:
    """Return the only matching sibling staging root."""

    return next(output.parent.glob(f".{output.name}.incomplete-*"))


async def _return_records(
    records: tuple[ProcessedRecord, ...],
) -> tuple[ProcessedRecord, ...]:
    """Return one transformed batch."""

    return records


def _process_batch(
    session: DatasetBuildSession[ProcessedRecord],
    records: tuple[ProcessedRecord, ...],
) -> None:
    """Synchronously drive one async session batch in a focused unit test."""

    asyncio.run(
        session.process_batch(
            records,
            _return_records,
        )
    )


def test_resume_rejects_traversal_shorter_than_committed_source_prefix(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not publish when resumed traversal stops inside a committed prefix."""

    spec = replace(wds_spec, dataset_id="short-resume", target_bytes=1)
    opened = SelfContainedWDSBuilder().prepare(spec, _output_root(tmp_path))
    assert isinstance(opened, DatasetBuildSession)
    _process_batch(opened, processed_records[:2])
    _process_batch(opened, processed_records[2:4])
    opened.close()

    resumed = SelfContainedWDSBuilder().prepare(spec, _output_root(tmp_path))
    assert isinstance(resumed, DatasetBuildSession)
    with pytest.raises(WDSBuildError, match="ended before the committed source prefix"):
        resumed.finish()


def test_partial_record_checkpoint_is_reused_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Reuse durable records while batch-transforming only missing records."""

    output = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(opened, DatasetBuildSession)
    original_write = session_module.write_record_checkpoint
    writes = 0

    def interrupt_second_record(
        *args: object,
        **kwargs: object,
    ) -> ProcessedRecord:
        """Simulate process loss after one record directory is durable."""

        nonlocal writes
        writes += 1
        if writes == 2:
            raise RuntimeError("interrupted while checkpointing batch outputs")
        return original_write(*args, **kwargs)

    monkeypatch.setattr(
        session_module,
        "write_record_checkpoint",
        interrupt_second_record,
    )
    with pytest.raises(RuntimeError, match="checkpointing batch outputs"):
        _process_batch(opened, processed_records[:2])

    records_root = _staging(output) / "records"
    assert len(list(records_root.glob("*.record"))) == 1

    monkeypatch.setattr(
        session_module,
        "write_record_checkpoint",
        original_write,
    )
    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(resumed, DatasetBuildSession)
    produced_batches: list[tuple[ProcessedRecord, ...]] = []

    async def produce_missing(
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Expose that the first durable record is not regenerated."""

        produced_batches.append(records)
        return records

    asyncio.run(
        resumed.process_batch(
            processed_records[:2],
            produce_missing,
        )
    )
    published = resumed.finish()

    assert produced_batches == [processed_records[1:2]]
    assert published.root == output
    assert not list(output.parent.glob(f".{output.name}.incomplete-*"))


def test_record_stream_refills_before_the_slowest_record_finishes(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Pull the next source record whenever one in-flight slot becomes free."""

    async def exercise() -> list[tuple[str, str]]:
        output = _output_root(tmp_path)
        events: list[tuple[str, str]] = []
        opened = SelfContainedWDSBuilder(
            record_checkpointed=lambda record: events.append(("checkpoint", record.id))
        ).prepare(wds_spec, output)
        assert isinstance(opened, DatasetBuildSession)
        release_first = asyncio.Event()

        async def transform(record: ProcessedRecord) -> ProcessedRecord:
            events.append(("start", record.id))
            if record.id == processed_records[0].id:
                await release_first.wait()
            elif record.id == processed_records[2].id:
                release_first.set()
            await asyncio.sleep(0)
            events.append(("finish", record.id))
            return record

        await opened.process_record_stream(
            (
                processed_records[:2],
                processed_records[2:4],
            ),
            transform,
            max_in_flight=2,
        )
        opened.finish()
        return events

    events = asyncio.run(exercise())

    assert events.index(("start", processed_records[2].id)) < events.index(
        ("finish", processed_records[0].id)
    )
    assert events.index(("checkpoint", processed_records[1].id)) < events.index(
        ("finish", processed_records[0].id)
    )


def test_record_stream_reuses_fresh_checkpoint_record_without_disk_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not hash and parse media again immediately after checkpoint creation."""

    reads: list[Path] = []
    original_read = session_module.read_record_checkpoint

    def tracked_read(path: Path, **kwargs: object) -> ProcessedRecord:
        reads.append(path)
        return original_read(path, **kwargs)

    monkeypatch.setattr(session_module, "read_record_checkpoint", tracked_read)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, _output_root(tmp_path))
    assert isinstance(opened, DatasetBuildSession)

    async def transform(record: ProcessedRecord) -> ProcessedRecord:
        return record

    asyncio.run(
        opened.process_record_stream(
            (processed_records[:3],),
            transform,
            max_in_flight=2,
        )
    )

    assert reads == []
    opened.finish()


def test_record_checkpoint_callback_runs_after_durable_freezing(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Notify lifecycle consumers once checkpoint media can stand alone."""

    output = _output_root(tmp_path)
    checkpointed: list[tuple[str, bool]] = []

    def record_checkpointed(record: ProcessedRecord) -> None:
        """Observe that the current record directory is already durable."""

        records_root = _staging(output) / "records"
        checkpointed.append((record.id, bool(tuple(records_root.glob("*.record")))))

    opened = SelfContainedWDSBuilder(record_checkpointed=record_checkpointed).prepare(
        wds_spec, output
    )
    assert isinstance(opened, DatasetBuildSession)

    _process_batch(opened, processed_records[:2])
    opened.finish()

    assert checkpointed == [
        (processed_records[0].id, True),
        (processed_records[1].id, True),
    ]


def test_record_stream_reuses_out_of_order_checkpoint_after_failure(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Resume completed later records without repeating their transform cost."""

    output = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(opened, DatasetBuildSession)
    blocked = asyncio.Event()

    async def interrupted_transform(record: ProcessedRecord) -> ProcessedRecord:
        if record.id == processed_records[0].id:
            await blocked.wait()
        if record.id == processed_records[2].id:
            raise RuntimeError("synthetic record failure")
        return record

    with pytest.raises(RuntimeError, match="synthetic record failure"):
        asyncio.run(
            opened.process_record_stream(
                (processed_records[:2], processed_records[2:4]),
                interrupted_transform,
                max_in_flight=2,
            )
        )

    assert len(list((_staging(output) / "records").glob("*.record"))) == 1

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(resumed, DatasetBuildSession)
    regenerated: list[str] = []

    async def resume_transform(record: ProcessedRecord) -> ProcessedRecord:
        regenerated.append(record.id)
        return record

    asyncio.run(
        resumed.process_record_stream(
            (processed_records[:2], processed_records[2:4]),
            resume_transform,
            max_in_flight=2,
        )
    )
    resumed.finish()

    assert processed_records[1].id not in regenerated
    assert regenerated == [
        processed_records[0].id,
        processed_records[2].id,
        processed_records[3].id,
    ]


def test_rejects_non_increasing_records_and_preserves_staging(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Close the input iterator and preserve resumable staging after failure."""

    iterator_closed = False

    def records() -> Iterator[ProcessedRecord]:
        """Yield intentionally misordered records and expose generator closure."""

        nonlocal iterator_closed
        try:
            for record_id in ("000001", "000000"):
                yield ProcessedRecord(
                    subset="default",
                    split="train",
                    id=record_id,
                    media=(),
                    items=(RecordItem(type="text", role="user", text=record_id),),
                    metadata={},
                )
        finally:
            iterator_closed = True

    with pytest.raises(WDSBuildError, match="strictly increasing"):
        build_self_contained_wds(
            records(),
            wds_spec,
            _output_root(tmp_path),
            False,
        )

    incomplete = _staging(_output_root(tmp_path))
    assert iterator_closed
    assert (incomplete / "dataset.incomplete.json").is_file()
    with pytest.raises(WDSBuildError, match="source traversal did not consume"):
        build_self_contained_wds((), wds_spec, _output_root(tmp_path), False)
