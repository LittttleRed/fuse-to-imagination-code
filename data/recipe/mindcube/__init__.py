"""Prepared MindCube full-corpus selection and spatial transform binding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.recipe import spatial_interleave_reasoning
from data.recipe.mindcube.constants import (
    DEFAULT_MINDCUBE_SOURCE,
    MINDCUBE_DATASET_ID,
)
from data.recipe.mindcube.reader import MindCubeReader
from data.recipe.mindcube.source import MindCubeSource
from data.recipe.mindcube.spec import build_spec


__all__ = [
    "build_spec",
    "create_reader",
    "create_source",
    "create_source_from_path",
    "create_transform_resolver",
    "resolve_transform",
    "transform_names",
]


dataset_id = MINDCUBE_DATASET_ID


class _MindCubeTransformResolver:
    """Delegate the shared spatial chain within one runtime resource scope."""

    def __init__(self) -> None:
        """Create one spatial resolver shared by the full invocation."""

        self._delegate = spatial_interleave_reasoning.create_transform_resolver()

    def resolve_transform(
        self,
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Resolve one supported spatial transform."""

        if name not in transform_names():
            raise ValueError(f"unknown MindCube transform: {name}")
        return self._delegate.resolve_transform(name, config)


def create_transform_resolver() -> _MindCubeTransformResolver:
    """Create one resource-sharing transform resolver."""

    return _MindCubeTransformResolver()


def create_source() -> MindCubeSource:
    """Bind the prepared MindCube source in the project data cache."""

    return MindCubeSource.from_path(DEFAULT_MINDCUBE_SOURCE)


def create_source_from_path(source: Path) -> MindCubeSource:
    """Bind an explicit prepared MindCube repository or data root."""

    return MindCubeSource.from_path(source)


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to a prepared MindCube source."""

    if not isinstance(source, MindCubeSource):
        raise TypeError("MindCube recipe requires MindCubeSource")
    return MindCubeReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Expose the complete shared spatial-interleave transform chain."""

    return spatial_interleave_reasoning.transform_names()


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one standalone MindCube spatial transform."""

    if name not in transform_names():
        raise ValueError(f"unknown MindCube transform: {name}")
    return spatial_interleave_reasoning.resolve_transform(name, config)
