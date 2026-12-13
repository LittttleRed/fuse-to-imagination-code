"""Tests for structured CLI publication progress telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.cli.progress import PipelineProgressReporter
from data.pipeline.record import ProcessedRecord, RecordItem
from data.pipeline.rejection import reject_record
from data.utils.provider_telemetry import runtime_event_console


def test_progress_reports_checkpoint_rate_and_rejections(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Emit periodic and terminal counters from durable record callbacks."""

    timestamps = iter((0.0, 10.0, 20.0, 30.0))
    reporter = PipelineProgressReporter(
        recipe="mindcube",
        dataset_id="mindcube_pipeline",
        output=tmp_path / "output",
        batch_size=8,
        max_in_flight=12,
        transforms=("prepare_vggt_evidence", "generate_target_view"),
        record_interval=2,
        time_interval_seconds=60.0,
        clock=lambda: next(timestamps),
    )
    accepted = _record("accepted")
    rejected = reject_record(
        _record("rejected"),
        transform="classify_static_scene_compatibility",
        reason="dynamic scene",
    )

    with runtime_event_console():
        reporter.start()
        reporter.record_checkpointed(accepted)
        reporter.record_checkpointed(rejected)
        reporter.complete()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [event["event"] for event in events] == [
        "pipeline_run_started",
        "pipeline_progress",
        "pipeline_progress",
        "pipeline_run_completed",
    ]
    assert events[-1]["records_checkpointed_this_run"] == 2
    assert events[-1]["records_rejected_this_run"] == 1
    assert events[-1]["elapsed_seconds"] == 30.0
    assert events[-1]["average_records_per_hour"] == 240.0
    assert events[0]["batch_size"] == 8
    assert events[0]["max_in_flight"] == 12
    assert events[-1]["max_in_flight"] == 12


def test_progress_reports_partial_counts_on_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Preserve useful throughput evidence when a publication aborts."""

    timestamps = iter((5.0, 7.0, 9.0))
    reporter = PipelineProgressReporter(
        recipe="mindcube",
        dataset_id="mindcube_pipeline",
        output=tmp_path / "output",
        batch_size=1,
        transforms=(),
        clock=lambda: next(timestamps),
    )

    with runtime_event_console():
        reporter.start()
        reporter.record_checkpointed(_record("sample"))
        reporter.fail(RuntimeError("details must not be logged"))

    stderr = capsys.readouterr().err
    events = [json.loads(line) for line in stderr.splitlines()]
    assert events[-1]["event"] == "pipeline_run_failed"
    assert events[-1]["error_type"] == "RuntimeError"
    assert events[-1]["records_checkpointed_this_run"] == 1
    assert "details must not be logged" not in stderr


def test_progress_defaults_max_in_flight_to_batch_size(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report the legacy execution limit when no override is configured."""

    reporter = PipelineProgressReporter(
        recipe="mindcube",
        dataset_id="mindcube_pipeline",
        output=tmp_path / "output",
        batch_size=8,
        transforms=(),
        clock=lambda: 1.0,
    )

    with runtime_event_console():
        reporter.start()
        reporter.complete()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert events[0]["max_in_flight"] == 8
    assert events[-1]["max_in_flight"] == 8


def _record(record_id: str) -> ProcessedRecord:
    """Build one minimal text-only record for progress tests."""

    return ProcessedRecord(
        subset="subset",
        split="train",
        id=record_id,
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )
