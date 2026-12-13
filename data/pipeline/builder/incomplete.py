"""Execution-only WDS build identity and incomplete manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from data.wds.artifact import Artifact
from data.pipeline.source.input import SourceInput
from data.wds.manifest import (
    DatasetManifest,
    WDSStorage,
    parse_manifest_build_spec,
    parse_storage,
)
from data.wds.revision import compute_revision
from data.wds.spec import WDSBuildSpec
from data.wds.wire import require_string
from data.utils.json import canonical_json_bytes


def compute_build_id(spec: WDSBuildSpec, *, storage: WDSStorage) -> str:
    """Hash storage, immutable inputs, and build configuration for recovery."""

    parse_storage(storage)
    payload = canonical_json_bytes(
        {
            "format": "wds-build/v1",
            "storage": storage,
            "dataset_id": spec.dataset_id,
            "inputs": spec.inputs_dict(),
            "build": spec.build_dict(),
        }
    )
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class IncompleteDatasetManifest:
    """Recoverable identity for one unfinished deterministic WDS build."""

    storage: WDSStorage
    dataset_id: str
    build_id: str
    inputs: tuple[SourceInput, ...]
    code_revision: str
    target_bytes: int
    transforms: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate the build identity against storage and embedded spec."""

        expected = compute_build_id(self.to_build_spec(), storage=self.storage)
        if self.build_id != expected:
            raise ValueError(
                "incomplete dataset build_id does not match its build spec"
            )

    @classmethod
    def from_spec(
        cls,
        spec: WDSBuildSpec,
        *,
        storage: WDSStorage,
    ) -> IncompleteDatasetManifest:
        """Create one recoverable manifest from an immutable build spec."""

        return cls(
            storage=storage,
            dataset_id=spec.dataset_id,
            build_id=compute_build_id(spec, storage=storage),
            inputs=spec.inputs,
            code_revision=spec.code_revision,
            target_bytes=spec.target_bytes,
            transforms=spec.transforms,
        )

    def to_build_spec(self) -> WDSBuildSpec:
        """Recover the immutable build spec represented by this manifest."""

        return WDSBuildSpec(
            dataset_id=self.dataset_id,
            inputs=self.inputs,
            code_revision=self.code_revision,
            target_bytes=self.target_bytes,
            transforms=self.transforms,
        )

    def complete(
        self,
        *,
        content: Mapping[str, Artifact],
    ) -> DatasetManifest:
        """Bind storage-specific content artifacts into a published manifest."""

        spec = self.to_build_spec()
        revision = compute_revision(
            spec,
            content,
            storage=self.storage,
        )
        return DatasetManifest.from_spec(spec, revision, storage=self.storage)

    def to_dict(self) -> dict[str, object]:
        """Return the canonical recoverable-manifest representation."""

        spec = self.to_build_spec()
        return {
            "format": "wds-build/v1",
            "storage": self.storage,
            "state": "incomplete",
            "dataset_id": self.dataset_id,
            "build_id": self.build_id,
            "inputs": spec.inputs_dict(),
            "build": spec.build_dict(),
        }

    def write(self, path: Path) -> None:
        """Write canonical incomplete-manifest bytes to a target path."""

        path.write_bytes(canonical_json_bytes(self.to_dict()))

    @classmethod
    def read(cls, path: Path) -> IncompleteDatasetManifest:
        """Strictly parse and validate one incomplete dataset manifest."""

        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("dataset.incomplete.json must contain one JSON object")
        expected_keys = {
            "format",
            "storage",
            "state",
            "dataset_id",
            "build_id",
            "inputs",
            "build",
        }
        if set(value) != expected_keys:
            raise ValueError("dataset.incomplete.json has unexpected or missing fields")
        if value["format"] != "wds-build/v1":
            raise ValueError("unsupported incomplete dataset format")
        if value["state"] != "incomplete":
            raise ValueError("incomplete dataset manifest has invalid state")

        storage = parse_storage(value["storage"])
        spec = parse_manifest_build_spec(value, context="incomplete dataset")
        return cls(
            storage=storage,
            dataset_id=spec.dataset_id,
            build_id=require_string(
                value["build_id"],
                "incomplete dataset build_id",
            ),
            inputs=spec.inputs,
            code_revision=spec.code_revision,
            target_bytes=spec.target_bytes,
            transforms=spec.transforms,
        )
