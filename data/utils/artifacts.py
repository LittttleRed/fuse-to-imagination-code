"""Portable artifact references used by data transforms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from data.utils.digest import validate_sha256_digest
from data.utils.json import freeze_json, normalize_json


@dataclass(frozen=True)
class ArtifactRef:
    """Reference one sidecar artifact without embedding its payload in metadata."""

    artifact_id: str
    artifact_type: str
    uri: str
    sha256: str
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate stable artifact identity and freeze metadata."""

        if not self.artifact_id:
            raise ValueError("artifact_id must not be empty")
        if not self.artifact_type:
            raise ValueError("artifact_type must not be empty")
        if not self.uri:
            raise ValueError("uri must not be empty")
        validate_sha256_digest(self.sha256, "sha256")
        metadata = freeze_json(self.metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("artifact metadata must be a JSON object")
        object.__setattr__(self, "metadata", metadata)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "uri": self.uri,
            "sha256": self.sha256,
            "metadata": normalize_json(self.metadata),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> ArtifactRef:
        """Parse and validate one artifact reference JSON object."""

        metadata = payload.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise TypeError("artifact metadata must be a JSON object")
        return cls(
            artifact_id=_required_string(payload, "artifact_id"),
            artifact_type=_required_string(payload, "artifact_type"),
            uri=_required_string(payload, "uri"),
            sha256=_required_string(payload, "sha256"),
            metadata=metadata,
        )


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string field."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"artifact reference requires non-empty {key}")
    return value
