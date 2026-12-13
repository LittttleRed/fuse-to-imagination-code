"""Canonical record markers and run-level guards for provider outages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from threading import Lock
from typing import Final

from data.pipeline.record import ProcessedRecord
from data.utils.json import normalize_json
from data.utils.provider_failure import ProviderTransportExhaustedError
from data.utils.provider_telemetry import emit_runtime_event


PIPELINE_PROVIDER_FAILURE_METADATA_KEY: Final[str] = "pipeline_provider_failure"
PIPELINE_PROVIDER_FAILURE_SCHEMA: Final[str] = "pipeline/provider_failure/v1"
_MARKER_FIELDS: Final[frozenset[str]] = frozenset(
    {"schema_version", "status", "transform", "failure"}
)
_FAILURE_REQUIRED_FIELDS: Final[frozenset[str]] = frozenset(
    {"error_type", "provider", "operation", "attempts"}
)
_FAILURE_OPTIONAL_FIELDS: Final[frozenset[str]] = frozenset(
    {"http_status", "request_id"}
)


class ConsecutiveProviderTransportFailuresError(RuntimeError):
    """Stop one run after its consecutive failed-record threshold is reached."""

    def __init__(
        self,
        *,
        threshold: int,
        record_id: str,
        failure: Mapping[str, object],
    ) -> None:
        """Retain the terminal record and credential-free failure diagnostics."""

        provider = failure.get("provider")
        transform = failure.get("transform")
        super().__init__(
            "consecutive provider transport failure threshold reached "
            f"({threshold}/{threshold}); record={record_id}, "
            f"transform={transform}, provider={provider}"
        )
        self.threshold = threshold
        self.record_id = record_id
        self.failure = normalize_json(failure)


class ConsecutiveProviderTransportFailureGuard:
    """Count complete records with transport exhaustion and fail closed."""

    def __init__(self, threshold: int = 2) -> None:
        """Configure the number of consecutive failed records that stops a run."""

        if type(threshold) is not int or threshold < 1:
            raise ValueError("provider transport failure threshold must be positive")
        self.threshold = threshold
        self._consecutive_failures = 0
        self._lock = Lock()

    def observe(self, record: ProcessedRecord) -> None:
        """Observe one completed record and raise when the threshold is reached."""

        failure = record_provider_transport_failure(record)
        with self._lock:
            if failure is None:
                previous = self._consecutive_failures
                self._consecutive_failures = 0
                streak = 0
            else:
                previous = self._consecutive_failures
                self._consecutive_failures += 1
                streak = self._consecutive_failures

        if failure is None:
            if previous:
                emit_runtime_event(
                    "provider_transport_failure_streak_reset",
                    record_id=record.record_id,
                    previous_consecutive_failures=previous,
                    threshold=self.threshold,
                )
            return

        emit_runtime_event(
            "provider_transport_failed_record",
            record_id=record.record_id,
            consecutive_failures=streak,
            threshold=self.threshold,
            action="abort_run" if streak >= self.threshold else "preserve_record",
            **dict(failure),
        )
        if streak >= self.threshold:
            raise ConsecutiveProviderTransportFailuresError(
                threshold=self.threshold,
                record_id=record.record_id,
                failure=failure,
            )


def mark_provider_transport_failure(
    record: ProcessedRecord,
    *,
    transform: str,
    error: ProviderTransportExhaustedError,
) -> ProcessedRecord:
    """Attach the first transport exhaustion encountered by one record."""

    if not isinstance(transform, str) or not transform:
        raise ValueError("provider failure transform must not be empty")
    if not isinstance(error, ProviderTransportExhaustedError):
        raise TypeError("error must be ProviderTransportExhaustedError")

    return mark_provider_transport_failure_payload(
        record,
        transform=transform,
        failure=error.to_dict(),
    )


def mark_provider_transport_failure_payload(
    record: ProcessedRecord,
    *,
    transform: str,
    failure: Mapping[str, object],
) -> ProcessedRecord:
    """Attach validated transport diagnostics already captured in a result."""

    if not isinstance(transform, str) or not transform:
        raise ValueError("provider failure transform must not be empty")
    normalized_failure = normalize_json(failure)
    if not isinstance(normalized_failure, Mapping):
        raise TypeError("provider failure diagnostics must be a JSON object")
    _validate_transport_failure_diagnostics(normalized_failure)

    metadata = normalize_json(record.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")
    if PIPELINE_PROVIDER_FAILURE_METADATA_KEY in metadata:
        record_provider_transport_failure(record)
        return record

    next_metadata = dict(metadata)
    next_metadata[PIPELINE_PROVIDER_FAILURE_METADATA_KEY] = {
        "schema_version": PIPELINE_PROVIDER_FAILURE_SCHEMA,
        "status": "transport_exhausted",
        "transform": transform,
        "failure": dict(normalized_failure),
    }
    return replace(record, metadata=next_metadata)


def record_provider_transport_failure(
    record: ProcessedRecord,
) -> Mapping[str, object] | None:
    """Return one validated flattened transport-failure marker when present."""

    payload = record.metadata.get(PIPELINE_PROVIDER_FAILURE_METADATA_KEY)
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"{PIPELINE_PROVIDER_FAILURE_METADATA_KEY} must be a JSON object"
        )
    if set(payload) != _MARKER_FIELDS:
        raise ValueError(
            f"{PIPELINE_PROVIDER_FAILURE_METADATA_KEY} must contain exactly "
            f"{sorted(_MARKER_FIELDS)!r}"
        )
    if payload.get("schema_version") != PIPELINE_PROVIDER_FAILURE_SCHEMA:
        raise ValueError("unsupported pipeline provider failure schema")
    if payload.get("status") != "transport_exhausted":
        raise ValueError("pipeline provider failure status must be transport_exhausted")
    transform = payload.get("transform")
    if not isinstance(transform, str) or not transform:
        raise ValueError("pipeline provider failure transform must be non-empty")
    failure = payload.get("failure")
    if not isinstance(failure, Mapping):
        raise TypeError("pipeline provider failure diagnostics must be a JSON object")
    _validate_transport_failure_diagnostics(failure)
    return {"transform": transform, **dict(failure)}


def _validate_transport_failure_diagnostics(
    failure: Mapping[str, object],
) -> None:
    """Validate one credential-free retry-exhaustion payload."""

    fields = set(failure)
    if not _FAILURE_REQUIRED_FIELDS <= fields or not fields <= (
        _FAILURE_REQUIRED_FIELDS | _FAILURE_OPTIONAL_FIELDS
    ):
        raise ValueError("pipeline provider failure diagnostics have invalid fields")
    if failure.get("error_type") != "ProviderTransportExhaustedError":
        raise ValueError("pipeline provider failure has unsupported error_type")
    for field_name in ("provider", "operation"):
        value = failure.get(field_name)
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"pipeline provider failure {field_name} must be non-empty"
            )
    attempts = failure.get("attempts")
    if type(attempts) is not int or attempts < 1:
        raise ValueError("pipeline provider failure attempts must be positive")
