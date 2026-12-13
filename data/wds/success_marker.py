"""Storage-aware _SUCCESS publication receipt wire contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from data.utils.digest import validate_sha256_digest
from data.wds.artifact import Artifact
from data.wds.wire import require_integer, require_string
from data.utils.json import canonical_json_bytes
from data.utils.schema.dataclass import dataclass_field_names


@dataclass(frozen=True)
class SuccessMarker:
    """Receipt binding a published revision to its validated artifacts."""

    revision: str
    artifacts: Mapping[str, Artifact]

    def __post_init__(self) -> None:
        """Validate revision and format-independent receipt invariants."""

        validate_sha256_digest(self.revision, "success revision")
        if not self.artifacts or "dataset.json" not in self.artifacts:
            raise ValueError("success artifacts must include dataset.json")
        if any(not name for name in self.artifacts):
            raise ValueError("success artifact names must not be empty")
        if self.artifacts["dataset.json"].count is not None:
            raise ValueError("dataset.json artifact count must be null")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical _SUCCESS representation."""

        return {
            "revision": self.revision,
            "artifacts": {
                name: artifact.to_dict() for name, artifact in self.artifacts.items()
            },
        }

    def write(self, path: Path) -> None:
        """Write the canonical _SUCCESS receipt."""

        path.write_bytes(canonical_json_bytes(self.to_dict()))

    @classmethod
    def read(cls, path: Path) -> SuccessMarker:
        """Strictly parse and validate a _SUCCESS receipt."""

        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("_SUCCESS must contain one JSON object")
        if set(value) != dataclass_field_names(cls):
            raise ValueError("_SUCCESS has unexpected or missing fields")
        artifacts_value = value.get("artifacts")
        if not isinstance(artifacts_value, dict):
            raise ValueError("_SUCCESS artifacts must be an object")
        artifacts: dict[str, Artifact] = {}
        for name, artifact in artifacts_value.items():
            if not isinstance(name, str) or not isinstance(artifact, dict):
                raise ValueError("invalid _SUCCESS artifact entry")
            if set(artifact) != dataclass_field_names(Artifact):
                raise ValueError("_SUCCESS artifact has unexpected or missing fields")
            count = artifact.get("count")
            if count is not None and type(count) is not int:
                raise ValueError("_SUCCESS artifact count must be an integer or null")
            artifacts[name] = Artifact(
                sha256=require_string(
                    artifact.get("sha256"),
                    "_SUCCESS artifact sha256",
                ),
                byte_size=require_integer(
                    artifact.get("byte_size"),
                    "_SUCCESS artifact byte_size",
                ),
                count=count,
            )
        return cls(
            revision=require_string(value.get("revision"), "_SUCCESS revision"),
            artifacts=artifacts,
        )
