"""Tests for record-level provider failure markers and run-level circuit breaking."""

from __future__ import annotations

import pytest

from data.pipeline.provider_failure import (
    ConsecutiveProviderTransportFailureGuard,
    ConsecutiveProviderTransportFailuresError,
    mark_provider_transport_failure,
    record_provider_transport_failure,
)
from data.pipeline.record import ProcessedRecord, RecordItem
from data.utils.provider_failure import ProviderTransportExhaustedError


def _record(record_id: str) -> ProcessedRecord:
    """Create one minimal canonical record."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id=record_id,
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _failed_record(record_id: str) -> ProcessedRecord:
    """Create one record marked after exhausted network retries."""

    return mark_provider_transport_failure(
        _record(record_id),
        transform="plan_bev_trajectory",
        error=ProviderTransportExhaustedError(
            "provider unavailable",
            provider="planner-vlm",
            operation="chat.completions.create",
            attempts=3,
            http_status=502,
        ),
    )


def test_provider_failure_marker_is_portable_and_credential_free() -> None:
    """Persist the first record-local outage with only safe diagnostics."""

    failure = record_provider_transport_failure(_failed_record("first"))

    assert failure == {
        "transform": "plan_bev_trajectory",
        "error_type": "ProviderTransportExhaustedError",
        "provider": "planner-vlm",
        "operation": "chat.completions.create",
        "attempts": 3,
        "http_status": 502,
    }


def test_guard_aborts_on_second_consecutive_failed_record() -> None:
    """Preserve one failed record but stop before silently losing a whole batch."""

    guard = ConsecutiveProviderTransportFailureGuard(threshold=2)

    guard.observe(_failed_record("first"))
    with pytest.raises(
        ConsecutiveProviderTransportFailuresError,
        match="threshold reached.*record=default/train/second",
    ):
        guard.observe(_failed_record("second"))


def test_guard_resets_after_one_successful_record() -> None:
    """Count only adjacent completed records with transport exhaustion."""

    guard = ConsecutiveProviderTransportFailureGuard(threshold=2)

    guard.observe(_failed_record("first"))
    guard.observe(_record("success"))
    guard.observe(_failed_record("second"))
