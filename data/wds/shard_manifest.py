"""Self-contained WDS shard-manifest wire contract."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from data.utils.digest import validate_sha256_digest
from data.wds.wire import require_integer, require_string
from data.utils.json import canonical_json_bytes
from data.utils.schema.dataclass import dataclass_field_names


@dataclass(frozen=True)
class ShardManifestEntry:
    """Identity, size, count, and record boundaries for one TAR shard."""

    shard: str
    sha256: str
    byte_size: int
    record_count: int
    first_record_id: str
    last_record_id: str

    def __post_init__(self) -> None:
        """Validate the canonical shard path and positive content metadata."""

        if re.fullmatch(r"shards/shard-[0-9]{6}\.tar", self.shard) is None:
            raise ValueError("shard path does not follow the canonical layout")
        validate_sha256_digest(self.sha256, "shard sha256")
        if self.byte_size <= 0:
            raise ValueError("shard byte_size must be positive")
        if self.record_count <= 0:
            raise ValueError("shard record_count must be positive")
        if not self.first_record_id or not self.last_record_id:
            raise ValueError("shard record boundaries must not be empty")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical shard-manifest entry representation."""

        return {
            "shard": self.shard,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "record_count": self.record_count,
            "first_record_id": self.first_record_id,
            "last_record_id": self.last_record_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> ShardManifestEntry:
        """Construct and validate an entry from a parsed JSON object."""

        return cls(
            shard=require_string(value.get("shard"), "shard manifest shard"),
            sha256=require_string(value.get("sha256"), "shard manifest sha256"),
            byte_size=require_integer(
                value.get("byte_size"),
                "shard manifest byte_size",
            ),
            record_count=require_integer(
                value.get("record_count"),
                "shard manifest record_count",
            ),
            first_record_id=require_string(
                value.get("first_record_id"),
                "shard manifest first_record_id",
            ),
            last_record_id=require_string(
                value.get("last_record_id"),
                "shard manifest last_record_id",
            ),
        )


def write_shard_manifest(
    path: Path,
    entries: tuple[ShardManifestEntry, ...],
) -> tuple[str, int]:
    """Write the shard manifest and return its SHA-256 and byte count."""

    digest = hashlib.sha256()
    byte_count = 0
    with path.open("wb") as file:
        for entry in entries:
            value = canonical_json_bytes(entry.to_dict())
            file.write(value)
            digest.update(value)
            byte_count += len(value)
    return digest.hexdigest(), byte_count


def read_shard_manifest(path: Path) -> tuple[ShardManifestEntry, ...]:
    """Strictly parse a shard-manifest JSON Lines file."""

    entries: list[ShardManifestEntry] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"shard manifest line {line_number} must be a JSON object"
                )
            expected_keys = dataclass_field_names(ShardManifestEntry)
            if set(value) != expected_keys:
                raise ValueError(
                    f"shard manifest line {line_number} has unexpected or missing fields"
                )
            entries.append(ShardManifestEntry.from_dict(value))

    return tuple(entries)
