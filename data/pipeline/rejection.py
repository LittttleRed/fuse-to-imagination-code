"""Canonical record-level rejection metadata for transform short-circuiting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from data.pipeline.record import ProcessedRecord
from data.utils.json import normalize_json


PIPELINE_REJECTION_METADATA_KEY = "pipeline_rejection"
PIPELINE_REJECTION_SCHEMA = "pipeline/record_rejection/v1"
_REJECTION_FIELDS = frozenset({"schema_version", "status", "transform", "reason"})


def reject_record(
    record: ProcessedRecord,
    *,
    transform: str,
    reason: str,
) -> ProcessedRecord:
    """Return a new record marked for preservation without later transforms."""

    if not transform:
        raise ValueError("rejection transform must not be empty")
    if not reason:
        raise ValueError("rejection reason must not be empty")

    metadata = normalize_json(record.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")
    if PIPELINE_REJECTION_METADATA_KEY in metadata:
        raise ValueError("record already contains pipeline rejection metadata")

    next_metadata = dict(metadata)
    next_metadata[PIPELINE_REJECTION_METADATA_KEY] = {
        "schema_version": PIPELINE_REJECTION_SCHEMA,
        "status": "rejected",
        "transform": transform,
        "reason": reason,
    }
    return replace(record, metadata=next_metadata)


def record_is_rejected(record: ProcessedRecord) -> bool:
    """Return whether a record carries one valid pipeline rejection marker."""

    payload = record.metadata.get(PIPELINE_REJECTION_METADATA_KEY)
    if payload is None:
        return False
    if not isinstance(payload, Mapping):
        raise TypeError(f"{PIPELINE_REJECTION_METADATA_KEY} must be a JSON object")
    if set(payload) != _REJECTION_FIELDS:
        raise ValueError(
            f"{PIPELINE_REJECTION_METADATA_KEY} must contain exactly "
            f"{sorted(_REJECTION_FIELDS)!r}"
        )
    if payload.get("schema_version") != PIPELINE_REJECTION_SCHEMA:
        raise ValueError("unsupported pipeline rejection schema")
    if payload.get("status") != "rejected":
        raise ValueError("pipeline rejection status must be 'rejected'")
    for field in ("transform", "reason"):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"pipeline rejection {field} must be non-empty")
    return True
