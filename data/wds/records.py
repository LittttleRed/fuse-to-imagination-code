"""Canonical records.parquet schema and persisted WDS row models."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import pyarrow as pa

from data.pipeline.record import ProcessedRecord, RecordItem
from data.utils.digest import validate_sha256_digest
from data.utils.json import canonical_json_text
from data.utils.path import validate_path_segment
from data.utils.schema.dataclass import (
    ArrowInt32,
    ArrowInt64,
    dataclass_arrow_schema,
)
from data.wds.sample import sample_key_for


_MEDIA_MEMBER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"media\.([0-9]{3})\.([a-z0-9]{1,16})"
)
_LOCATION_MEMBER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[0-9a-f]{64}\.media\.[0-9]{3}\.[a-z0-9]{1,16}"
)
_SHARD_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"shards/shard-[0-9]{6}\.tar"
)


def _validate_optional_dimension(value: object, name: str) -> None:
    """Require a positive integer when one persisted dimension is present."""

    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{name} must be a positive integer when provided")


@dataclass(frozen=True)
class Media:
    """Persisted media metadata for one records.parquet row."""

    media_id: str
    member: str
    mime_type: str
    sha256: str
    byte_size: ArrowInt64
    width: ArrowInt32 | None
    height: ArrowInt32 | None

    def __post_init__(self) -> None:
        """Validate persisted media identity and physical metadata."""

        if not self.media_id:
            raise ValueError("media_id must not be empty")
        if _MEDIA_MEMBER_PATTERN.fullmatch(self.member) is None:
            raise ValueError("media member does not follow media.NNN.ext")
        if not self.mime_type:
            raise ValueError("media mime_type must not be empty")
        validate_sha256_digest(self.sha256, "media sha256")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ValueError("media byte_size must be a non-negative integer")
        _validate_optional_dimension(self.width, "media width")
        _validate_optional_dimension(self.height, "media height")

    def to_dict(self) -> dict[str, object]:
        """Return the Arrow-compatible media representation."""

        return {
            "media_id": self.media_id,
            "member": self.member,
            "mime_type": self.mime_type,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class MediaLocation:
    """Physical location of one media payload in a published WDS dataset."""

    media_id: str
    dataset_id: str | None
    revision: str | None
    shard: str
    member: str
    offset: ArrowInt64
    size: ArrowInt64

    def __post_init__(self) -> None:
        """Validate one portable media locator independent of storage backend."""

        if not self.media_id:
            raise ValueError("location media_id must not be empty")
        if (self.dataset_id is None) != (self.revision is None):
            raise ValueError(
                "location dataset_id and revision must both be set or both be null"
            )
        if self.dataset_id is not None:
            validate_path_segment(self.dataset_id, "location dataset_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "location revision")
        if _SHARD_PATTERN.fullmatch(self.shard) is None:
            raise ValueError("location shard does not follow the canonical layout")
        if _LOCATION_MEMBER_PATTERN.fullmatch(self.member) is None:
            raise ValueError("location member is not a canonical WDS media member")
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("location offset must be a non-negative integer")
        if type(self.size) is not int or self.size < 0:
            raise ValueError("location size must be a non-negative integer")

    def to_dict(self) -> dict[str, object]:
        """Return the Arrow-compatible physical locator representation."""

        return {
            "media_id": self.media_id,
            "dataset_id": self.dataset_id,
            "revision": self.revision,
            "shard": self.shard,
            "member": self.member,
            "offset": self.offset,
            "size": self.size,
        }


@dataclass(frozen=True)
class WDSRecord:
    """One canonical records.parquet row derived from a ProcessedRecord."""

    record_id: str
    subset: str
    split: str
    sample_key: str
    media: tuple[Media, ...]
    items: tuple[RecordItem, ...]
    metadata_json: str
    locations: tuple[MediaLocation, ...]

    def __post_init__(self) -> None:
        """Validate persisted logical identity and cross-field relationships."""

        self._validate()

    def _validate(self) -> None:
        """Validate this row without applying storage-specific constraints."""

        validate_path_segment(self.subset, "record subset")
        validate_path_segment(self.split, "record split")
        record_parts = self.record_id.split("/")
        if len(record_parts) != 3:
            raise ValueError(
                "record_id must contain canonical subset/split/id segments"
            )
        item_id = record_parts[2]
        validate_path_segment(item_id, "record id")
        if self.record_id != f"{self.subset}/{self.split}/{item_id}":
            raise ValueError(f"record identity fields disagree: {self.record_id}")
        if self.sample_key != sample_key_for(self.record_id):
            raise ValueError(f"non-canonical sample_key for {self.record_id}")

        if not self.items:
            raise ValueError(f"record items must not be empty: {self.record_id}")
        if len(self.media) != len(self.locations):
            raise ValueError(f"media/location count mismatch for {self.record_id}")

        media_ids = [media.media_id for media in self.media]
        if len(media_ids) != len(set(media_ids)):
            raise ValueError(f"duplicate media_id in record: {self.record_id}")
        available_media = set(media_ids)
        for item in self.items:
            if item.media_id is not None and item.media_id not in available_media:
                raise ValueError(
                    f"item references unknown media_id in {self.record_id}: "
                    f"{item.media_id}"
                )

        for index, (media, location) in enumerate(
            zip(self.media, self.locations, strict=True)
        ):
            extension = media.member.rsplit(".", 1)[-1]
            expected_media_member = f"media.{index:03d}.{extension}"
            if media.member != expected_media_member:
                raise ValueError(
                    f"media members are not in canonical order: {self.record_id}"
                )
            if location.media_id != media.media_id:
                raise ValueError(
                    f"media/location identity mismatch for {self.record_id}"
                )
            if location.size != media.byte_size:
                raise ValueError(
                    f"media/location size mismatch for {self.record_id}"
                )

        try:
            metadata = json.loads(self.metadata_json)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"metadata_json is invalid for {self.record_id}"
            ) from error
        if not isinstance(metadata, dict):
            raise ValueError(
                f"metadata_json must contain an object: {self.record_id}"
            )
        if self.metadata_json != canonical_json_text(metadata):
            raise ValueError(f"metadata_json is not canonical: {self.record_id}")

    @classmethod
    def from_processed(
        cls,
        record: ProcessedRecord,
        *,
        sample_key: str,
        media: tuple[Media, ...],
        locations: tuple[MediaLocation, ...],
    ) -> WDSRecord:
        """Combine transformed content and materialization results into one row."""

        return cls(
            record_id=record.record_id,
            subset=record.subset,
            split=record.split,
            sample_key=sample_key,
            media=media,
            items=record.items,
            metadata_json=canonical_json_text(record.metadata),
            locations=locations,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete Arrow-compatible records.parquet row."""

        return {
            "record_id": self.record_id,
            "subset": self.subset,
            "split": self.split,
            "sample_key": self.sample_key,
            "media": [media.to_dict() for media in self.media],
            "items": [item.to_dict() for item in self.items],
            "metadata_json": self.metadata_json,
            "locations": [location.to_dict() for location in self.locations],
        }


def wds_record_from_row(row: Mapping[str, Any]) -> WDSRecord:
    """Construct and validate one WDSRecord from an Arrow-compatible row."""

    return WDSRecord(
        record_id=row["record_id"],
        subset=row["subset"],
        split=row["split"],
        sample_key=row["sample_key"],
        media=tuple(
            Media(
                media_id=item["media_id"],
                member=item["member"],
                mime_type=item["mime_type"],
                sha256=item["sha256"],
                byte_size=item["byte_size"],
                width=item["width"],
                height=item["height"],
            )
            for item in row["media"]
        ),
        items=tuple(
            RecordItem(
                type=item["type"],
                role=item["role"],
                text=item["text"],
                media_id=item["media_id"],
                media_role=item["media_role"],
            )
            for item in row["items"]
        ),
        metadata_json=row["metadata_json"],
        locations=tuple(
            MediaLocation(
                media_id=item["media_id"],
                dataset_id=item["dataset_id"],
                revision=item["revision"],
                shard=item["shard"],
                member=item["member"],
                offset=item["offset"],
                size=item["size"],
            )
            for item in row["locations"]
        ),
    )


RECORDS_SCHEMA: Final[pa.Schema] = dataclass_arrow_schema(WDSRecord)
