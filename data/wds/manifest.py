"""Published storage-aware Project WDS dataset manifest contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, cast

from data.pipeline.source.input import (
    SourceInput,
    source_input_from_dict,
)
from data.wds.spec import WDSBuildSpec
from data.wds.wire import require_integer, require_string
from data.utils.digest import validate_sha256_digest
from data.utils.json import canonical_json_bytes


WDSStorage: TypeAlias = Literal["self_contained", "virtual"]
_STORAGE_IDENTITIES = frozenset({"self_contained", "virtual"})


def parse_storage(value: object) -> WDSStorage:
    """Parse a supported or reserved Project WDS storage identity."""

    if not isinstance(value, str) or value not in _STORAGE_IDENTITIES:
        raise ValueError(f"unsupported WDS storage identity: {value!r}")
    return cast(WDSStorage, value)


@dataclass(frozen=True)
class DatasetManifest:
    """Published dataset identity and immutable storage-aware provenance."""

    storage: WDSStorage
    dataset_id: str
    revision: str
    inputs: tuple[SourceInput, ...]
    code_revision: str
    target_bytes: int
    transforms: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate storage, revision, and embedded build provenance."""

        parse_storage(self.storage)
        validate_sha256_digest(self.revision, "dataset revision")
        _ = self.to_build_spec()

    @classmethod
    def from_spec(
        cls,
        spec: WDSBuildSpec,
        revision: str,
        *,
        storage: WDSStorage,
    ) -> DatasetManifest:
        """Create a published manifest from a build specification."""

        return cls(
            storage=storage,
            dataset_id=spec.dataset_id,
            revision=revision,
            inputs=spec.inputs,
            code_revision=spec.code_revision,
            target_bytes=spec.target_bytes,
            transforms=spec.transforms,
        )

    def to_build_spec(self) -> WDSBuildSpec:
        """Recover the build input represented by this published manifest."""

        return WDSBuildSpec(
            dataset_id=self.dataset_id,
            inputs=self.inputs,
            code_revision=self.code_revision,
            target_bytes=self.target_bytes,
            transforms=self.transforms,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the canonical dataset.json representation."""

        spec = self.to_build_spec()
        return {
            "format": "wds/v1",
            "storage": self.storage,
            "dataset_id": self.dataset_id,
            "revision": self.revision,
            "inputs": spec.inputs_dict(),
            "build": spec.build_dict(),
        }

    def write(self, path: Path) -> None:
        """Write canonical dataset.json bytes to a target path."""

        path.write_bytes(canonical_json_bytes(self.to_dict()))

    @classmethod
    def read(cls, path: Path) -> DatasetManifest:
        """Strictly parse and validate a dataset.json file."""

        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("dataset.json must contain one JSON object")
        expected_keys = {
            "format",
            "storage",
            "dataset_id",
            "revision",
            "inputs",
            "build",
        }
        if set(value) != expected_keys:
            raise ValueError("dataset.json has unexpected or missing fields")
        if value["format"] != "wds/v1":
            raise ValueError("unsupported dataset format")

        spec = parse_manifest_build_spec(value, context="dataset")
        return cls(
            storage=parse_storage(value["storage"]),
            dataset_id=spec.dataset_id,
            revision=require_string(value["revision"], "dataset revision"),
            inputs=spec.inputs,
            code_revision=spec.code_revision,
            target_bytes=spec.target_bytes,
            transforms=spec.transforms,
        )


def parse_manifest_build_spec(
    value: Mapping[str, object],
    *,
    context: str,
) -> WDSBuildSpec:
    """Parse the immutable build specification embedded in a WDS manifest."""

    inputs_value = value["inputs"]
    if not isinstance(inputs_value, list):
        raise ValueError(f"{context} inputs must be a list")
    inputs: list[SourceInput] = []
    for item in inputs_value:
        if not isinstance(item, dict):
            raise ValueError(f"each {context} input must be an object")
        inputs.append(source_input_from_dict(item))

    build = value["build"]
    if not isinstance(build, Mapping):
        raise ValueError(f"{context} build must be an object")
    required_build_keys = {"code_revision", "target_bytes"}
    allowed_build_keys = required_build_keys | {"transforms"}
    if not required_build_keys.issubset(build) or not set(build).issubset(
        allowed_build_keys
    ):
        raise ValueError(f"{context} build has unexpected or missing fields")

    transforms_value = build.get("transforms", [])
    if not isinstance(transforms_value, list):
        raise ValueError(f"{context} build transforms must be a list")
    transforms: list[Mapping[str, object]] = []
    for transform in transforms_value:
        if not isinstance(transform, dict):
            raise ValueError(f"each {context} build transform must be an object")
        transforms.append(transform)

    return WDSBuildSpec(
        dataset_id=require_string(value["dataset_id"], f"{context} dataset_id"),
        inputs=tuple(inputs),
        code_revision=require_string(
            build["code_revision"],
            f"{context} build code_revision",
        ),
        target_bytes=require_integer(
            build["target_bytes"],
            f"{context} build target_bytes",
        ),
        transforms=tuple(transforms),
    )
