"""Shared session and publication values for Project WDS building."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PublishedDataset:
    """Identity and local root of one successfully published dataset revision."""

    dataset_id: str
    revision: str
    root: Path


class DatasetBuildSession[RecordT](ABC):
    """Consume reader batches for one record-checkpointed resumable build.

    A session reuses durable record outputs and transforms only missing records.
    """

    @abstractmethod
    async def process_batch(
        self,
        records: tuple[RecordT, ...],
        transform: Callable[
            [tuple[RecordT, ...]],
            Awaitable[tuple[RecordT, ...]],
        ],
    ) -> None:
        """Restore records, transform missing ones, and checkpoint each result."""

    @property
    def supports_record_stream(self) -> bool:
        """Return whether this session can checkpoint out-of-order record work."""

        return False

    @property
    def reads_source_on_dedicated_io_thread(self) -> bool:
        """Return whether source iteration and cleanup require one I/O thread."""

        return False

    async def process_record_stream(
        self,
        batches: Iterable[tuple[RecordT, ...]],
        transform_record: Callable[[RecordT], Awaitable[RecordT]],
        *,
        max_in_flight: int,
    ) -> None:
        """Process a rolling record stream when the concrete session supports it."""

        del batches, transform_record, max_in_flight
        raise NotImplementedError(
            f"{type(self).__name__} does not support rolling record streams"
        )

    @abstractmethod
    def finish(self) -> PublishedDataset:
        """Finalize, validate, and atomically publish the completed build."""

    def close(self) -> None:
        """Release execution-only resources held by this session."""
