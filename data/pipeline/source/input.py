"""Declarative immutable source input values and wire parsing."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

from data.utils.digest import validate_sha256_digest
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment
from data.utils.schema.dataclass import (
    dataclass_field_names,
    required_dataclass_field_names,
)


_COMMIT_SHA_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")


def _require_string(value: object, name: str) -> str:
    """Return one string wire value without coercing another JSON type."""

    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


@dataclass(frozen=True)
class HfSnapshotInput:
    """One immutable Hugging Face snapshot and its build-facing mappings."""

    repo_id: str
    revision: str
    mappings: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate repository identity, revision, and portable mappings."""

        repo_parts = self.repo_id.split("/") if isinstance(self.repo_id, str) else ()
        if len(repo_parts) != 2 or any(not part for part in repo_parts):
            raise ValueError("repo_id must use the owner/repository form")
        if _COMMIT_SHA_PATTERN.fullmatch(self.revision) is None:
            raise ValueError("HF revision must be a 40-character lowercase commit SHA")
        frozen_mappings: list[Mapping[str, object]] = []
        for mapping in self.mappings:
            if not isinstance(mapping, Mapping):
                raise TypeError("each HF input mapping must be a JSON object")
            frozen = freeze_json(mapping)
            if not isinstance(frozen, Mapping):
                raise TypeError("each HF input mapping must be a JSON object")
            frozen_mappings.append(frozen)
        object.__setattr__(self, "mappings", tuple(frozen_mappings))

    def to_dict(self) -> dict[str, object]:
        """Return the canonical wire representation of this source input."""

        value: dict[str, object] = {
            "type": "hf_snapshot",
            "repo_id": self.repo_id,
            "revision": self.revision,
        }
        if self.mappings:
            value["mappings"] = [normalize_json(mapping) for mapping in self.mappings]
        return value


@dataclass(frozen=True)
class WDSInput:
    """One immutable published WDS dataset used as a build input."""

    dataset_id: str
    revision: str

    def __post_init__(self) -> None:
        """Validate the dataset identity and content revision."""

        validate_path_segment(self.dataset_id, "input dataset_id")
        validate_sha256_digest(self.revision, "WDS input revision")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical wire representation of this source input."""

        return {
            "type": "wds",
            "dataset_id": self.dataset_id,
            "revision": self.revision,
        }


@dataclass(frozen=True)
class LocalJsonlInput:
    """One immutable local JSONL source materialization used as build input."""

    source_id: str
    revision: str
    mappings: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate the portable local source identity and mappings."""

        validate_path_segment(self.source_id, "local JSONL source_id")
        validate_sha256_digest(self.revision, "local JSONL revision")
        frozen_mappings: list[Mapping[str, object]] = []
        for mapping in self.mappings:
            if not isinstance(mapping, Mapping):
                raise TypeError("each local JSONL input mapping must be a JSON object")
            frozen = freeze_json(mapping)
            if not isinstance(frozen, Mapping):
                raise TypeError("each local JSONL input mapping must be a JSON object")
            frozen_mappings.append(frozen)
        object.__setattr__(self, "mappings", tuple(frozen_mappings))

    def to_dict(self) -> dict[str, object]:
        """Return the canonical wire representation of this source input."""

        value: dict[str, object] = {
            "type": "local_jsonl",
            "source_id": self.source_id,
            "revision": self.revision,
        }
        if self.mappings:
            value["mappings"] = [normalize_json(mapping) for mapping in self.mappings]
        return value


@dataclass(frozen=True)
class LocalParquetInput:
    """One immutable local Parquet source and its build-facing mappings."""

    source_id: str
    revision: str
    mappings: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate the portable identity and deeply freeze mappings."""

        validate_path_segment(self.source_id, "source_id")
        validate_sha256_digest(self.revision, "revision")
        frozen_mappings: list[Mapping[str, object]] = []
        for mapping in self.mappings:
            if not isinstance(mapping, Mapping):
                raise TypeError(
                    "each local Parquet input mapping must be a JSON object"
                )
            frozen = freeze_json(mapping)
            if not isinstance(frozen, Mapping):
                raise TypeError(
                    "each local Parquet input mapping must be a JSON object"
                )
            frozen_mappings.append(frozen)
        object.__setattr__(self, "mappings", tuple(frozen_mappings))

    def to_dict(self) -> dict[str, object]:
        """Return the canonical wire representation of this source input."""

        value: dict[str, object] = {
            "type": "local_parquet",
            "source_id": self.source_id,
            "revision": self.revision,
        }
        if self.mappings:
            value["mappings"] = [normalize_json(mapping) for mapping in self.mappings]
        return value


SourceInput: TypeAlias = (
    HfSnapshotInput | WDSInput | LocalJsonlInput | LocalParquetInput
)


def source_input_from_dict(value: Mapping[str, object]) -> SourceInput:
    """Strictly parse and validate one serialized source input."""

    input_type = value.get("type")
    if input_type == "hf_snapshot":
        allowed_keys = {"type"} | dataclass_field_names(HfSnapshotInput)
        required_keys = {"type"} | required_dataclass_field_names(HfSnapshotInput)
        if not required_keys.issubset(value) or not set(value).issubset(allowed_keys):
            raise ValueError("HF input has unexpected or missing fields")
        mappings_value = value.get("mappings", [])
        if not isinstance(mappings_value, list):
            raise ValueError("HF input mappings must be a list")
        mappings: list[Mapping[str, object]] = []
        for mapping in mappings_value:
            if not isinstance(mapping, dict):
                raise ValueError("each HF input mapping must be an object")
            mappings.append(mapping)
        return HfSnapshotInput(
            repo_id=_require_string(value.get("repo_id"), "HF input repo_id"),
            revision=_require_string(value.get("revision"), "HF input revision"),
            mappings=tuple(mappings),
        )
    if input_type == "local_jsonl":
        allowed_keys = {"type"} | dataclass_field_names(LocalJsonlInput)
        required_keys = {"type"} | required_dataclass_field_names(LocalJsonlInput)
        if not required_keys.issubset(value) or not set(value).issubset(allowed_keys):
            raise ValueError("local JSONL input has unexpected or missing fields")
        mappings_value = value.get("mappings", [])
        if not isinstance(mappings_value, list):
            raise ValueError("local JSONL input mappings must be a list")
        mappings: list[Mapping[str, object]] = []
        for mapping in mappings_value:
            if not isinstance(mapping, dict):
                raise ValueError("each local JSONL input mapping must be an object")
            mappings.append(mapping)
        return LocalJsonlInput(
            source_id=_require_string(
                value.get("source_id"),
                "local JSONL input source_id",
            ),
            revision=_require_string(
                value.get("revision"),
                "local JSONL input revision",
            ),
            mappings=tuple(mappings),
        )
    if input_type == "local_parquet":
        allowed_keys = {"type"} | dataclass_field_names(LocalParquetInput)
        required_keys = {"type"} | required_dataclass_field_names(LocalParquetInput)
        if not required_keys.issubset(value) or not set(value).issubset(allowed_keys):
            raise ValueError("local Parquet input has unexpected or missing fields")
        mappings_value = value.get("mappings", [])
        if not isinstance(mappings_value, list):
            raise ValueError("local Parquet input mappings must be a list")
        mappings: list[Mapping[str, object]] = []
        for mapping in mappings_value:
            if not isinstance(mapping, dict):
                raise ValueError("each local Parquet input mapping must be an object")
            mappings.append(mapping)
        return LocalParquetInput(
            source_id=_require_string(
                value.get("source_id"),
                "local Parquet input source_id",
            ),
            revision=_require_string(
                value.get("revision"),
                "local Parquet input revision",
            ),
            mappings=tuple(mappings),
        )
    if input_type == "wds":
        expected_keys = {"type"} | dataclass_field_names(WDSInput)
        if set(value) != expected_keys:
            raise ValueError("WDS input has unexpected or missing fields")
        return WDSInput(
            dataset_id=_require_string(
                value.get("dataset_id"),
                "WDS input dataset_id",
            ),
            revision=_require_string(value.get("revision"), "WDS input revision"),
        )
    raise ValueError(f"unsupported source input type: {input_type!r}")
