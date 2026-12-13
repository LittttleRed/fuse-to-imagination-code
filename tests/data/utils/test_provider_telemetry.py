"""Tests for safe durable provider-call telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.utils.provider_telemetry import (
    emit_provider_event,
    provider_call_scope,
    runtime_event_console,
)


def test_provider_event_log_persists_scope_without_request_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append one complete JSONL event with record and stage attribution."""

    event_log = tmp_path / "provider-attempts.jsonl"
    monkeypatch.setenv("PROVIDER_EVENT_LOG", str(event_log))

    with provider_call_scope(record_id="sample-1", stage="plan_bev_trajectory"):
        emit_provider_event(
            "provider_transport_failed",
            provider="planner-vlm",
            logical_call_id="call-1",
            transport_attempt=2,
            retry_scheduled=True,
            optional_none=None,
        )

    payload = json.loads(event_log.read_text())
    assert payload["event"] == "provider_transport_failed"
    assert payload["record_id"] == "sample-1"
    assert payload["stage"] == "plan_bev_trajectory"
    assert payload["provider"] == "planner-vlm"
    assert payload["logical_call_id"] == "call-1"
    assert payload["transport_attempt"] == 2
    assert payload["retry_scheduled"] is True
    assert "optional_none" not in payload
    assert isinstance(payload["timestamp"], str)


def test_provider_event_log_requires_absolute_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject ambiguous event locations before writing audit data."""

    monkeypatch.setenv("PROVIDER_EVENT_LOG", "relative/events.jsonl")

    with pytest.raises(ValueError, match="must be an absolute path"):
        emit_provider_event("provider_execution_started", provider="vggt")


def test_runtime_event_console_emits_json_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Expose structured provider events to shell tee logs during CLI runs."""

    with runtime_event_console():
        emit_provider_event(
            "provider_execution_completed",
            provider="worldstereo",
            cuda_peak_reserved_gib=72.0,
        )

    payload = json.loads(capsys.readouterr().err)
    assert payload["event"] == "provider_execution_completed"
    assert payload["provider"] == "worldstereo"
    assert payload["cuda_peak_reserved_gib"] == 72.0
