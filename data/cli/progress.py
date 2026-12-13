"""Structured progress and throughput reporting for one CLI publication run."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from data.pipeline.record import ProcessedRecord
from data.pipeline.rejection import PIPELINE_REJECTION_METADATA_KEY
from data.utils.provider_telemetry import emit_runtime_event


_DEFAULT_RECORD_INTERVAL: Final[int] = 100
_DEFAULT_TIME_INTERVAL_SECONDS: Final[float] = 60.0


class PipelineProgressReporter:
    """Report durable record progress and average publication throughput."""

    def __init__(
        self,
        *,
        recipe: str,
        dataset_id: str,
        output: Path,
        batch_size: int,
        max_in_flight: int | None = None,
        transforms: Sequence[str],
        record_interval: int = _DEFAULT_RECORD_INTERVAL,
        time_interval_seconds: float = _DEFAULT_TIME_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Bind immutable run labels and progress emission intervals."""

        if not recipe:
            raise ValueError("recipe must not be empty")
        if not dataset_id:
            raise ValueError("dataset_id must not be empty")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if max_in_flight is not None and (
            type(max_in_flight) is not int or max_in_flight <= 0
        ):
            raise ValueError("max_in_flight must be a positive integer when provided")
        if type(record_interval) is not int or record_interval <= 0:
            raise ValueError("record_interval must be a positive integer")
        if isinstance(time_interval_seconds, bool) or not isinstance(
            time_interval_seconds, int | float
        ):
            raise TypeError("time_interval_seconds must be a number")
        if not 0.0 < float(time_interval_seconds) < float("inf"):
            raise ValueError("time_interval_seconds must be positive")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._recipe = recipe
        self._dataset_id = dataset_id
        self._output = Path(output).expanduser().absolute()
        self._batch_size = batch_size
        self._max_in_flight = max_in_flight or batch_size
        self._transforms = tuple(transforms)
        self._record_interval = record_interval
        self._time_interval_seconds = float(time_interval_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._last_reported_at: float | None = None
        self._last_reported_records = 0
        self._records_checkpointed = 0
        self._records_rejected = 0
        self._finished = False

    def start(self) -> None:
        """Start the run clock and emit its execution configuration."""

        with self._lock:
            if self._started_at is not None:
                raise RuntimeError("pipeline progress reporter already started")
            started = self._clock()
            self._started_at = started
            self._last_reported_at = started
            emit_runtime_event(
                "pipeline_run_started",
                recipe=self._recipe,
                dataset_id=self._dataset_id,
                output=str(self._output),
                batch_size=self._batch_size,
                max_in_flight=self._max_in_flight,
                transforms=list(self._transforms),
                progress_record_interval=self._record_interval,
                progress_time_interval_seconds=self._time_interval_seconds,
            )

    def record_checkpointed(self, record: ProcessedRecord) -> None:
        """Count one durable record and periodically report current throughput."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        with self._lock:
            now = self._running_time()
            self._records_checkpointed += 1
            if PIPELINE_REJECTION_METADATA_KEY in record.metadata:
                self._records_rejected += 1
            should_report = (
                self._records_checkpointed == 1
                or self._records_checkpointed % self._record_interval == 0
                or now - self._last_report_time() >= self._time_interval_seconds
            )
            if should_report:
                self._emit_progress(now, record_id=record.record_id)

    def complete(self) -> None:
        """Emit the final successful run duration and production speed."""

        with self._lock:
            now = self._finish()
            emit_runtime_event(
                "pipeline_run_completed",
                **self._summary(now),
            )

    def fail(self, error: BaseException) -> None:
        """Emit partial progress when publication terminates with an error."""

        if not isinstance(error, BaseException):
            raise TypeError("error must be an exception")
        with self._lock:
            now = self._finish()
            emit_runtime_event(
                "pipeline_run_failed",
                **self._summary(now),
                error_type=type(error).__name__,
            )

    def _emit_progress(self, now: float, *, record_id: str) -> None:
        """Emit one periodic checkpoint and advance the interval baseline."""

        last_reported_at = self._last_report_time()
        interval_seconds = max(0.0, now - last_reported_at)
        interval_records = self._records_checkpointed - self._last_reported_records
        emit_runtime_event(
            "pipeline_progress",
            **self._summary(now),
            interval_records=interval_records,
            interval_seconds=round(interval_seconds, 6),
            interval_records_per_second=_rate(interval_records, interval_seconds),
            last_record_id=record_id,
        )
        self._last_reported_at = now
        self._last_reported_records = self._records_checkpointed

    def _summary(self, now: float) -> dict[str, object]:
        """Build common counters without exposing record or prompt contents."""

        assert self._started_at is not None
        elapsed = max(0.0, now - self._started_at)
        average_rate = _rate(self._records_checkpointed, elapsed)
        return {
            "recipe": self._recipe,
            "dataset_id": self._dataset_id,
            "output": str(self._output),
            "batch_size": self._batch_size,
            "max_in_flight": self._max_in_flight,
            "records_checkpointed_this_run": self._records_checkpointed,
            "records_rejected_this_run": self._records_rejected,
            "elapsed_seconds": round(elapsed, 6),
            "average_records_per_second": average_rate,
            "average_records_per_hour": round(
                _unrounded_rate(self._records_checkpointed, elapsed) * 3600.0,
                3,
            ),
        }

    def _running_time(self) -> float:
        """Return the current clock value after validating lifecycle state."""

        if self._started_at is None:
            raise RuntimeError("pipeline progress reporter has not started")
        if self._finished:
            raise RuntimeError("pipeline progress reporter is already finished")
        return self._clock()

    def _last_report_time(self) -> float:
        """Return the initialized interval baseline."""

        assert self._last_reported_at is not None
        return self._last_reported_at

    def _finish(self) -> float:
        """Close the reporter exactly once and return its final clock value."""

        now = self._running_time()
        self._finished = True
        return now


def _rate(count: int, seconds: float) -> float:
    """Return a finite rounded rate for one possibly instantaneous interval."""

    return round(_unrounded_rate(count, seconds), 6)


def _unrounded_rate(count: int, seconds: float) -> float:
    """Return a finite unrounded rate for internal unit conversion."""

    if seconds <= 0.0:
        return 0.0
    return count / seconds
