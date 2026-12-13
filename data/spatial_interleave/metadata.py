"""Metadata accessors shared by spatial-interleave transforms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import (
    DERIVED_METADATA_KEY,
    SPATIAL_INTERLEAVE_METADATA_KEY,
)
from data.utils.json import normalize_json


def with_derived_payload(
    record: ProcessedRecord,
    key: str,
    payload: Mapping[str, object],
) -> ProcessedRecord:
    """Return one record with an added spatial-interleave derived payload."""

    if not isinstance(payload, Mapping):
        raise TypeError(f"{key} payload must be a JSON object")

    record_metadata = normalize_json(record.metadata)
    if not isinstance(record_metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")

    spatial = _spatial_metadata(record)
    derived = spatial.get(DERIVED_METADATA_KEY, {})
    if not isinstance(derived, Mapping):
        raise TypeError(f"{DERIVED_METADATA_KEY} must be a JSON object")

    next_derived = dict(derived)
    next_derived[key] = normalize_json(payload)
    spatial[DERIVED_METADATA_KEY] = next_derived

    next_metadata = dict(record_metadata)
    next_metadata[SPATIAL_INTERLEAVE_METADATA_KEY] = spatial
    return replace(record, metadata=next_metadata)


def derived_payload(
    record: ProcessedRecord,
    key: str,
) -> Mapping[str, object]:
    """Read one derived spatial-interleave payload from a record."""

    spatial = _spatial_metadata(record)
    derived = spatial.get(DERIVED_METADATA_KEY)
    if not isinstance(derived, Mapping) or key not in derived:
        raise ValueError(f"record is missing derived payload: {key}")
    payload = derived[key]
    if not isinstance(payload, Mapping):
        raise TypeError(f"{key} payload must be a JSON object")
    return payload


def _spatial_metadata(record: ProcessedRecord) -> dict[str, object]:
    """Return a mutable normalized copy of spatial-interleave metadata."""

    metadata = normalize_json(record.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")
    payload = metadata.get(SPATIAL_INTERLEAVE_METADATA_KEY)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"record metadata requires {SPATIAL_INTERLEAVE_METADATA_KEY!r}"
        )
    return dict(payload)
