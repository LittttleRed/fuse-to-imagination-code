"""Immutable artifact identities used by Project WDS contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data.utils.digest import file_sha256, validate_sha256_digest


@dataclass(frozen=True)
class Artifact:
    """Physical artifact identity with an optional logical item count."""

    sha256: str
    byte_size: int
    count: int | None = None

    def __post_init__(self) -> None:
        """Validate the digest, byte size, and optional non-negative count."""

        validate_sha256_digest(self.sha256, "artifact sha256")
        if self.byte_size < 0:
            raise ValueError("artifact byte_size must not be negative")
        if self.count is not None:
            if type(self.count) is not int:
                raise TypeError("artifact count must be an integer when provided")
            if self.count < 0:
                raise ValueError(
                    "artifact count must not be negative when provided"
                )

    @classmethod
    def from_path(cls, path: Path, *, count: int | None = None) -> Artifact:
        """Compute an artifact identity from a local file and optional count."""

        return cls(
            sha256=file_sha256(path),
            byte_size=path.stat().st_size,
            count=count,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the canonical artifact representation including a null count."""

        return {
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "count": self.count,
        }
