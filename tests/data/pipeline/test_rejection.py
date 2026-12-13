"""Tests for canonical record-level pipeline rejection metadata."""

from __future__ import annotations

from data.pipeline.record import ProcessedRecord, RecordItem
from data.pipeline.rejection import (
    PIPELINE_REJECTION_METADATA_KEY,
    PIPELINE_REJECTION_SCHEMA,
    reject_record,
    record_is_rejected,
)


def _record() -> ProcessedRecord:
    """Create one minimal active canonical record."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={"source": {"stable": True}},
    )


def test_reject_record_preserves_input_and_writes_exact_marker() -> None:
    """Create a new rejected record without mutating source provenance."""

    record = _record()

    rejected = reject_record(
        record,
        transform="task_gate",
        reason="incompatible_task",
    )

    assert rejected is not record
    assert record.metadata == {"source": {"stable": True}}
    assert rejected.metadata[PIPELINE_REJECTION_METADATA_KEY] == {
        "schema_version": PIPELINE_REJECTION_SCHEMA,
        "status": "rejected",
        "transform": "task_gate",
        "reason": "incompatible_task",
    }
    assert record_is_rejected(rejected)
    assert not record_is_rejected(record)
