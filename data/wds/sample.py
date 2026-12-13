"""Logical WDS key-JSON sample schema and member naming helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from data.pipeline.record import ProcessedRecord, RecordItem
from data.utils.json import canonical_json_bytes


@dataclass(frozen=True)
class MediaRef:
    """Logical reference from sample JSON to one same-key TAR member."""

    media_id: str
    member: str

    def to_dict(self) -> dict[str, str]:
        """Return the key-JSON media reference representation."""

        return {"media_id": self.media_id, "member": self.member}


@dataclass(frozen=True)
class Sample:
    """Payload-free logical sample serialized as the WDS key JSON."""

    record_id: str
    media: tuple[MediaRef, ...]
    items: tuple[RecordItem, ...]

    @classmethod
    def from_processed(cls, record: ProcessedRecord) -> Sample:
        """Project a transformed record into its payload-free logical sample."""

        media = tuple(
            MediaRef(
                media_id=item.media_id,
                member=f"media.{index:03d}.{item.extension}",
            )
            for index, item in enumerate(record.media)
        )
        return cls(record_id=record.record_id, media=media, items=record.items)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical key-JSON sample representation."""

        return {
            "record_id": self.record_id,
            "media": [media.to_dict() for media in self.media],
            "items": [item.to_dict() for item in self.items],
        }

    def to_json_bytes(self) -> bytes:
        """Serialize this sample as canonical newline-terminated JSON bytes."""

        return canonical_json_bytes(self.to_dict())


def sample_key_for(record_id: str) -> str:
    """Derive the deterministic WDS sample key for a record identity."""

    return hashlib.sha256(record_id.encode("utf-8")).hexdigest()


def tar_member_name(sample_key: str, logical_member: str) -> str:
    """Bind a logical sample member to its common WDS key."""

    return f"{sample_key}.{logical_member}"
