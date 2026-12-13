"""Resumable session for deterministic self-contained WDS building."""

from __future__ import annotations

import asyncio
import shutil
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator
from pathlib import Path

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.incomplete import IncompleteDatasetManifest
from data.pipeline.builder.lock import BuildLock
from data.pipeline.builder.self_contained.checkpoint.record import (
    read_record_checkpoint,
    record_checkpoint_path,
    write_record_checkpoint,
)
from data.pipeline.builder.self_contained.checkpoint.shard import (
    CompletedShardCheckpoint,
    commit_completed_shard,
)
from data.pipeline.builder.self_contained.finalization import (
    finalize_staging,
)
from data.pipeline.builder.self_contained.recovery import (
    recovery_path_kind,
)
from data.pipeline.builder.writers import record_tar_footprint
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.utils.async_cpu import run_io_bound, run_source_io_bound
from data.utils.fs import fsync_directory


class SelfContainedWDSBuildSession(DatasetBuildSession[ProcessedRecord]):
    """Own the record-to-shard checkpoint lifecycle for one incomplete build."""

    def __init__(
        self,
        *,
        output: Path,
        staging: Path,
        manifest: IncompleteDatasetManifest,
        checkpoints: tuple[CompletedShardCheckpoint, ...],
        build_lock: BuildLock,
        record_checkpointed: Callable[[ProcessedRecord], None] | None = None,
    ) -> None:
        """Bind durable recovery state and initialize the pending shard span."""

        self._output = output
        self._staging = staging
        self._manifest = manifest
        self._checkpoints = list(checkpoints)
        self._pending: list[tuple[int, Path]] = []
        self._pending_footprint = 0
        self._next_source_ordinal = 0
        self._last_output_key = _last_completed_output_key(checkpoints)
        self._committed_prefix_end = _completed_prefix_end(checkpoints)
        self._build_lock = build_lock
        self._record_checkpointed = record_checkpointed
        self._notified_checkpoint_ordinals: set[int] = set()
        self._closed = False

    @property
    def supports_record_stream(self) -> bool:
        """Allow record-local transforms to complete and checkpoint out of order."""

        return True

    @property
    def reads_source_on_dedicated_io_thread(self) -> bool:
        """Keep the source iterator on the worker used by rolling reads."""

        return True

    async def process_record_stream(
        self,
        batches: Iterable[tuple[ProcessedRecord, ...]],
        transform_record: Callable[
            [ProcessedRecord],
            Awaitable[ProcessedRecord],
        ],
        *,
        max_in_flight: int,
    ) -> None:
        """Continuously refill record work while draining output in source order."""

        if self._closed:
            raise RuntimeError("cannot process records after closing the build session")
        if type(max_in_flight) is not int or max_in_flight <= 0:
            raise ValueError("max_in_flight must be a positive integer")
        try:
            await self._process_record_stream(
                batches,
                transform_record,
                max_in_flight=max_in_flight,
            )
        except BaseException:
            self.close()
            raise

    async def _process_record_stream(
        self,
        batches: Iterable[tuple[ProcessedRecord, ...]],
        transform_record: Callable[
            [ProcessedRecord],
            Awaitable[ProcessedRecord],
        ],
        *,
        max_in_flight: int,
    ) -> None:
        """Checkpoint completions immediately and publish only contiguous ordinals."""

        source_batches = iter(batches)
        source_buffer: deque[ProcessedRecord] = deque()
        records_root = self._staging / "records"
        active: dict[asyncio.Task[ProcessedRecord], tuple[int, Path]] = {}
        ready_records: dict[int, ProcessedRecord] = {}
        next_output_ordinal = self._next_source_ordinal
        source_exhausted = False

        try:
            while active or not source_exhausted:
                while len(active) < max_in_flight and not source_exhausted:
                    if not source_buffer:
                        source_batch = await run_source_io_bound(
                            _next_nonempty_batch,
                            source_batches,
                            task_name="wds.read_source_batch",
                        )
                        if source_batch is None:
                            source_exhausted = True
                            break
                        source_buffer.extend(source_batch)
                    record = source_buffer.popleft()
                    ordinal = self._next_source_ordinal
                    self._next_source_ordinal += 1
                    record_path = record_checkpoint_path(records_root, ordinal)
                    if (
                        self._committed_prefix_end is not None
                        and ordinal <= self._committed_prefix_end
                    ):
                        removed = self._remove_record_checkpoint(record_path)
                        if removed:
                            fsync_directory(records_root)
                        if ordinal != next_output_ordinal:
                            raise RuntimeError(
                                "committed source prefix is not contiguous"
                            )
                        next_output_ordinal += 1
                        continue

                    checkpoint_kind = recovery_path_kind(
                        record_path,
                        context="record checkpoint",
                    )
                    if checkpoint_kind == "missing":
                        task = asyncio.create_task(transform_record(record))
                        active[task] = (ordinal, record_path)
                    elif checkpoint_kind != "directory":
                        raise WDSBuildError(
                            f"record checkpoint must be a real directory: {record_path}"
                        )
                    next_output_ordinal = await self._drain_available_records(
                        records_root,
                        next_output_ordinal,
                        ready_records,
                    )

                if not active:
                    continue
                completed, _ = await asyncio.wait(
                    tuple(active),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                failure: BaseException | None = None
                completed_records: list[tuple[int, Path, ProcessedRecord]] = []
                for task in sorted(completed, key=lambda item: active[item][0]):
                    ordinal, record_path = active.pop(task)
                    try:
                        record = task.result()
                    except BaseException as error:
                        if failure is None:
                            failure = error
                        continue
                    if not isinstance(record, ProcessedRecord):
                        if failure is None:
                            failure = TypeError(
                                "record transform must return a ProcessedRecord"
                            )
                        continue
                    completed_records.append((ordinal, record_path, record))
                checkpoint_results = await asyncio.gather(
                    *(
                        run_io_bound(
                            write_record_checkpoint,
                            record_path,
                            build_id=self._manifest.build_id,
                            ordinal=ordinal,
                            record=record,
                            task_name="wds.write_record_checkpoint",
                        )
                        for ordinal, record_path, record in completed_records
                    ),
                    return_exceptions=True,
                )
                for (ordinal, _, _), result in zip(
                    completed_records,
                    checkpoint_results,
                    strict=True,
                ):
                    if isinstance(result, BaseException):
                        if failure is None:
                            failure = result
                        continue
                    ready_records[ordinal] = result
                    await self._notify_record_checkpointed(ordinal, result)
                next_output_ordinal = await self._drain_available_records(
                    records_root,
                    next_output_ordinal,
                    ready_records,
                )
                if failure is not None:
                    raise failure
        finally:
            for task in active:
                task.cancel()
            if active:
                await asyncio.gather(*active, return_exceptions=True)

        if next_output_ordinal != self._next_source_ordinal:
            raise RuntimeError("record stream did not drain every source ordinal")

    async def _drain_available_records(
        self,
        records_root: Path,
        next_output_ordinal: int,
        ready_records: dict[int, ProcessedRecord],
    ) -> int:
        """Append contiguous durable checkpoints to canonical shard order."""

        while next_output_ordinal < self._next_source_ordinal:
            record_path = record_checkpoint_path(
                records_root,
                next_output_ordinal,
            )
            checkpoint_kind = recovery_path_kind(
                record_path,
                context="record checkpoint",
            )
            if checkpoint_kind == "missing":
                break
            if checkpoint_kind != "directory":
                raise WDSBuildError(
                    f"record checkpoint must be a real directory: {record_path}"
                )
            record = ready_records.pop(next_output_ordinal, None)
            if record is None:
                record = await run_io_bound(
                    read_record_checkpoint,
                    record_path,
                    build_id=self._manifest.build_id,
                    ordinal=next_output_ordinal,
                    task_name="wds.read_record_checkpoint",
                )
            await self._notify_record_checkpointed(next_output_ordinal, record)
            await self._append_pending_record(
                next_output_ordinal,
                record_path,
                record,
            )
            next_output_ordinal += 1
        return next_output_ordinal

    async def process_batch(
        self,
        records: tuple[ProcessedRecord, ...],
        transform: Callable[
            [tuple[ProcessedRecord, ...]],
            Awaitable[tuple[ProcessedRecord, ...]],
        ],
    ) -> None:
        """Restore records, transform missing ones, and checkpoint each result."""

        if self._closed:
            raise RuntimeError("cannot process records after closing the build session")
        try:
            await self._process_batch(records, transform)
        except BaseException:
            self.close()
            raise

    async def _process_batch(
        self,
        records: tuple[ProcessedRecord, ...],
        transform: Callable[
            [tuple[ProcessedRecord, ...]],
            Awaitable[tuple[ProcessedRecord, ...]],
        ],
    ) -> None:
        """Restore individual outputs and batch-transform only missing records."""

        if not records:
            raise WDSBuildError("a source batch must not be empty")
        ordinal_start = self._next_source_ordinal
        ordinals = tuple(range(ordinal_start, ordinal_start + len(records)))
        self._next_source_ordinal += len(records)

        records_root = self._staging / "records"
        record_paths = tuple(
            record_checkpoint_path(records_root, ordinal) for ordinal in ordinals
        )
        outputs: list[ProcessedRecord | None] = [None] * len(records)
        missing_positions: list[int] = []
        removed_committed = False
        for position, (ordinal, record_path) in enumerate(
            zip(ordinals, record_paths, strict=True)
        ):
            if (
                self._committed_prefix_end is not None
                and ordinal <= self._committed_prefix_end
            ):
                removed_committed |= self._remove_record_checkpoint(record_path)
                continue

            checkpoint_kind = recovery_path_kind(
                record_path,
                context="record checkpoint",
            )
            if checkpoint_kind == "directory":
                outputs[position] = await run_io_bound(
                    read_record_checkpoint,
                    record_path,
                    build_id=self._manifest.build_id,
                    ordinal=ordinal,
                    task_name="wds.read_record_checkpoint",
                )
            elif checkpoint_kind == "missing":
                missing_positions.append(position)
            else:
                raise WDSBuildError(
                    f"record checkpoint must be a real directory: {record_path}"
                )
        if removed_committed:
            fsync_directory(records_root)

        if missing_positions:
            positions = tuple(missing_positions)
            produced = await transform(
                tuple(records[position] for position in positions)
            )
            if len(produced) != len(positions):
                raise WDSBuildError(
                    "a transformed batch must return one ProcessedRecord "
                    "per input record"
                )
            checkpointed_records = await asyncio.gather(
                *(
                    run_io_bound(
                        write_record_checkpoint,
                        record_paths[position],
                        build_id=self._manifest.build_id,
                        ordinal=ordinals[position],
                        record=record,
                        task_name="wds.write_record_checkpoint",
                    )
                    for position, record in zip(positions, produced, strict=True)
                ),
                return_exceptions=True,
            )
            checkpoint_failure: BaseException | None = None
            for position, result in zip(
                positions,
                checkpointed_records,
                strict=True,
            ):
                if isinstance(result, BaseException):
                    if checkpoint_failure is None:
                        checkpoint_failure = result
                    continue
                outputs[position] = result
                await self._notify_record_checkpointed(ordinals[position], result)
            if checkpoint_failure is not None:
                raise checkpoint_failure

        for position, (ordinal, record_path) in enumerate(
            zip(ordinals, record_paths, strict=True)
        ):
            if (
                self._committed_prefix_end is not None
                and ordinal <= self._committed_prefix_end
            ):
                continue
            record = outputs[position]
            if record is None:
                raise RuntimeError("source record was neither restored nor transformed")
            await self._notify_record_checkpointed(ordinal, record)
            await self._append_pending_record(ordinal, record_path, record)

    async def _append_pending_record(
        self,
        ordinal: int,
        record_path: Path,
        record: ProcessedRecord,
    ) -> None:
        """Append one source-ordered checkpoint to the pending shard span."""

        self._validate_output_order(record)
        footprint = await run_io_bound(
            record_tar_footprint,
            record,
            task_name="wds.record_tar_footprint",
        )
        if (
            self._pending
            and self._pending_footprint + footprint > self._manifest.target_bytes
        ):
            await run_io_bound(
                self._seal_pending,
                task_name="wds.seal_completed_shard",
            )
        self._pending.append((ordinal, record_path))
        self._pending_footprint += footprint

    def finish(self) -> PublishedDataset:
        """Seal pending work, build canonical metadata, and publish atomically."""

        if self._closed:
            raise RuntimeError("build session is already closed")

        try:
            if (
                self._committed_prefix_end is not None
                and self._next_source_ordinal <= self._committed_prefix_end
            ):
                raise WDSBuildError(
                    "source traversal ended before the committed source prefix"
                )

            actual_records = set((self._staging / "records").glob("*.record"))
            expected_records = {path for _, path in self._pending}
            if actual_records != expected_records:
                raise WDSBuildError(
                    "source traversal did not consume every atomic record checkpoint"
                )

            self._seal_pending()
            published = finalize_staging(
                staging=self._staging,
                output=self._output,
                incomplete=self._manifest,
                checkpoints=tuple(self._checkpoints),
            )
            return published
        finally:
            self.close()

    def close(self) -> None:
        """Release the build lock without discarding resumable staging."""

        if self._closed:
            return
        self._closed = True
        self._build_lock.close()

    def _validate_output_order(
        self,
        record: ProcessedRecord,
    ) -> None:
        """Require strict canonical output order across source inputs."""

        if (
            self._last_output_key is not None
            and record.ordering_key <= self._last_output_key
        ):
            raise WDSBuildError(
                "output records must be in strictly increasing "
                "(subset, split, id) order: "
                f"previous={self._last_output_key!r}, "
                f"current={record.ordering_key!r}"
            )
        self._last_output_key = record.ordering_key

    async def _notify_record_checkpointed(
        self,
        ordinal: int,
        record: ProcessedRecord,
    ) -> None:
        """Run one session-idempotent side effect after durable record freezing."""

        if ordinal in self._notified_checkpoint_ordinals:
            return
        if self._record_checkpointed is not None:
            await run_io_bound(
                self._record_checkpointed,
                record,
                task_name="wds.record_checkpointed_callback",
            )
        self._notified_checkpoint_ordinals.add(ordinal)

    def _remove_record_checkpoint(self, record_path: Path) -> bool:
        """Remove one checkpoint already covered by a complete shard."""

        checkpoint_kind = recovery_path_kind(
            record_path,
            context="record checkpoint",
        )
        if checkpoint_kind == "missing":
            return False
        if checkpoint_kind != "directory":
            raise WDSBuildError(
                f"record checkpoint must be a real directory: {record_path}"
            )
        shutil.rmtree(record_path)
        return True

    def _seal_pending(self) -> None:
        """Commit the current non-empty input span as one immutable shard."""

        if not self._pending:
            return
        checkpoint = commit_completed_shard(
            staging=self._staging,
            build_id=self._manifest.build_id,
            target_bytes=self._manifest.target_bytes,
            shard_index=len(self._checkpoints),
            pending=self._pending,
            pending_footprint=self._pending_footprint,
        )
        self._checkpoints.append(checkpoint)
        self._committed_prefix_end = checkpoint.ordinal_end
        self._pending.clear()
        self._pending_footprint = 0


def _last_completed_output_key(
    checkpoints: tuple[CompletedShardCheckpoint, ...],
) -> tuple[str, str, str] | None:
    """Recover the last canonical output key from completed shard metadata."""

    if not checkpoints:
        return None
    parts = checkpoints[-1].entry.last_record_id.split("/", 2)
    if len(parts) != 3:
        raise WDSBuildError("completed shard has an invalid last_record_id")
    return parts[0], parts[1], parts[2]


def _completed_prefix_end(
    checkpoints: tuple[CompletedShardCheckpoint, ...],
) -> int | None:
    """Return the final committed source ordinal, if any."""

    if not checkpoints:
        return None
    return checkpoints[-1].ordinal_end


def _next_nonempty_batch(
    batches: Iterator[tuple[ProcessedRecord, ...]],
) -> tuple[ProcessedRecord, ...] | None:
    """Read one source batch without leaking StopIteration through a Future."""

    try:
        batch = next(batches)
    except StopIteration:
        return None
    if not batch:
        raise WDSBuildError("a source batch must not be empty")
    return batch
