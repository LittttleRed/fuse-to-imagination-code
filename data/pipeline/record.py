"""Canonical build-time record contract shared by readers and transforms."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from data.utils.path import validate_path_segment


MediaRole = Literal["understanding", "generation", "edit"]

_EXTENSION_PATTERN: re.Pattern[str] = re.compile(r"[a-z0-9]{1,16}")
_MEDIA_ROLES: frozenset[str] = frozenset({"understanding", "generation", "edit"})


@dataclass(frozen=True)
class MediaInput:
    """One media payload attached to a canonical pipeline record."""

    media_id: str
    extension: str
    mime_type: str
    payload: Path | bytes = field(repr=False)
    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        """Validate the media identity, payload, and optional dimensions."""

        if not self.media_id:
            raise ValueError("media_id must not be empty")
        if _EXTENSION_PATTERN.fullmatch(self.extension) is None:
            raise ValueError(
                "extension must contain 1-16 lowercase ASCII letters or digits"
            )
        if not self.mime_type:
            raise ValueError("mime_type must not be empty")
        if not isinstance(self.payload, Path | bytes):
            raise TypeError("media payload must be a pathlib.Path or bytes")
        if self.width is not None and self.width <= 0:
            raise ValueError("width must be positive when provided")
        if self.height is not None and self.height <= 0:
            raise ValueError("height must be positive when provided")


@dataclass(frozen=True)
class RecordItem:
    """One ordered logical item in a processed sample."""

    type: str
    role: str
    text: str | None = None
    media_id: str | None = None
    media_role: MediaRole | None = None

    def __post_init__(self) -> None:
        """Validate the text or media item shape."""

        if not self.type:
            raise ValueError("item type must not be empty")
        if not self.role:
            raise ValueError("item role must not be empty")
        if self.media_role is not None and self.media_role not in _MEDIA_ROLES:
            raise ValueError(f"unsupported media_role: {self.media_role}")
        if self.type == "text":
            if self.text is None:
                raise ValueError("text items require text")
            if self.media_id is not None or self.media_role is not None:
                raise ValueError("text items must not reference media")
        else:
            if self.text is not None:
                raise ValueError("media items must not contain text")
            if self.media_id is None or self.media_role is None:
                raise ValueError("media items require media_id and media_role")

    def to_dict(self) -> dict[str, object]:
        """Return the compact logical item representation."""

        value: dict[str, object] = {"type": self.type, "role": self.role}
        if self.text is not None:
            value["text"] = self.text
        if self.media_id is not None:
            value["media_id"] = self.media_id
        if self.media_role is not None:
            value["media_role"] = self.media_role
        return value


@dataclass(frozen=True)
class ProcessedRecord:
    """One complete canonical sample passed through the build pipeline."""

    subset: str
    split: str
    id: str
    media: tuple[MediaInput, ...]
    items: tuple[RecordItem, ...]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate record identity and internal media references."""

        validate_path_segment(self.subset, "subset")
        validate_path_segment(self.split, "split")
        validate_path_segment(self.id, "id")
        if not self.items:
            raise ValueError("a processed record must contain at least one item")

        media_ids = [media.media_id for media in self.media]
        if len(media_ids) != len(set(media_ids)):
            raise ValueError("media_id values must be unique within a record")

        available_media = set(media_ids)
        for item in self.items:
            if item.media_id is not None and item.media_id not in available_media:
                raise ValueError(f"item references unknown media_id: {item.media_id}")

    @property
    def record_id(self) -> str:
        """Return the globally stable subset/split/id identity."""

        return f"{self.subset}/{self.split}/{self.id}"

    @property
    def ordering_key(self) -> tuple[str, str, str]:
        """Return the canonical record ordering key."""

        return self.subset, self.split, self.id
