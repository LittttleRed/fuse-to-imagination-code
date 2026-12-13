"""Deterministic WDS build specifications."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from data.pipeline.source.input import SourceInput
from data.utils.git import validate_code_revision
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


@dataclass(frozen=True)
class WDSBuildSpec:
    """Immutable provenance and shard target for one WDS materialization."""

    dataset_id: str
    inputs: tuple[SourceInput, ...]
    code_revision: str
    target_bytes: int
    transforms: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate dataset identity, source inputs, code revision, and shard target."""

        validate_path_segment(self.dataset_id, "dataset_id")
        validate_code_revision(self.code_revision)

        inputs = tuple(self.inputs)
        if not inputs:
            raise ValueError("at least one immutable source input is required")
        object.__setattr__(self, "inputs", inputs)

        if self.target_bytes <= 0:
            raise ValueError("target_bytes must be positive")
        frozen_transforms: list[Mapping[str, object]] = []
        for transform in self.transforms:
            if not isinstance(transform, Mapping):
                raise TypeError("transform build metadata must be a JSON object")
            frozen = freeze_json(transform)
            if not isinstance(frozen, Mapping):
                raise TypeError("transform build metadata must be a JSON object")
            name = frozen.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("transform build metadata requires a name")
            frozen_transforms.append(frozen)
        object.__setattr__(self, "transforms", tuple(frozen_transforms))

    def inputs_dict(self) -> list[dict[str, object]]:
        """Return canonical serialized input declarations."""

        return [source_input.to_dict() for source_input in self.inputs]

    def build_dict(self) -> dict[str, object]:
        """Return canonical build metadata excluding dataset inputs."""

        value: dict[str, object] = {
            "code_revision": self.code_revision,
            "target_bytes": self.target_bytes,
        }
        if self.transforms:
            value["transforms"] = [
                normalize_json(transform) for transform in self.transforms
            ]
        return value
