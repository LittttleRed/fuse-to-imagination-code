"""SpatialLadder source recipe and shared spatial transform binding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.recipe import spatial_interleave_reasoning
from data.recipe.spatialladder.constants import (
    DEFAULT_SPATIALLADDER_SOURCE,
    SPATIALLADDER_DATASET_ID,
)
from data.recipe.spatialladder.reader import SpatialLadderReader
from data.recipe.spatialladder.source import SpatialLadderSource
from data.recipe.spatialladder.spec import build_spec as build_spec


__all__ = [
    "build_spec",
    "create_reader",
    "create_source",
    "create_source_from_path",
    "create_transform_resolver",
    "resolve_transform",
    "transform_names",
]


dataset_id = SPATIALLADDER_DATASET_ID


class _SpatialLadderTransformResolver:
    """Delegate the shared spatial chain within one runtime resource scope."""

    def __init__(self) -> None:
        """Create one shared spatial transform resolver."""

        self._delegate = spatial_interleave_reasoning.create_transform_resolver()

    def resolve_transform(
        self,
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Resolve one supported spatial transform."""

        if name not in transform_names():
            raise ValueError(f"unknown SpatialLadder transform: {name}")
        return self._delegate.resolve_transform(name, config)


def create_transform_resolver() -> _SpatialLadderTransformResolver:
    """Create one resource-sharing transform resolver."""

    return _SpatialLadderTransformResolver()


def create_source() -> SpatialLadderSource:
    """Bind the prepared SpatialLadder source in the project cache."""

    return SpatialLadderSource.from_path(DEFAULT_SPATIALLADDER_SOURCE)


def create_source_from_path(source: Path) -> SpatialLadderSource:
    """Bind an explicit SpatialLadder root or processed selection."""

    return SpatialLadderSource.from_path(source)


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to one prepared source."""

    if not isinstance(source, SpatialLadderSource):
        raise TypeError("SpatialLadder recipe requires SpatialLadderSource")
    return SpatialLadderReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Expose the complete shared spatial-interleave transform chain."""

    return spatial_interleave_reasoning.transform_names()


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one standalone SpatialLadder spatial transform."""

    if name not in transform_names():
        raise ValueError(f"unknown SpatialLadder transform: {name}")
    return spatial_interleave_reasoning.resolve_transform(name, config)
