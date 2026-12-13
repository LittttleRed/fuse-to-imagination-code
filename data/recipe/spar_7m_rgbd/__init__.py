"""Prepared SPAR selections and shared spatial transform binding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.recipe import spatial_interleave_reasoning
from data.recipe.spar_7m_rgbd.constants import DEFAULT_SPAR_SOURCE, SPAR_DATASET_ID
from data.recipe.spar_7m_rgbd.reader import SPARReader
from data.recipe.spar_7m_rgbd.source import SPARSource
from data.recipe.spar_7m_rgbd.spec import build_spec


__all__ = [
    "build_spec",
    "create_reader",
    "create_source",
    "create_source_from_path",
    "create_transform_resolver",
    "resolve_transform",
    "transform_names",
]


dataset_id = SPAR_DATASET_ID


class _SPARTransformResolver:
    """Delegate the shared spatial chain within one runtime resource scope."""

    def __init__(self) -> None:
        """Create one shared spatial transform resolver."""

        self._delegate = spatial_interleave_reasoning.create_transform_resolver()

    def resolve_transform(
        self,
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Resolve one supported SPAR transform."""

        if name not in transform_names():
            raise ValueError(f"unknown SPAR transform: {name}")
        return self._delegate.resolve_transform(name, config)


def create_transform_resolver() -> _SPARTransformResolver:
    """Create one resource-sharing transform resolver."""

    return _SPARTransformResolver()


def create_source() -> SPARSource:
    """Bind the prepared SPAR source in the project cache."""

    return SPARSource.from_path(DEFAULT_SPAR_SOURCE)


def create_source_from_path(source: Path) -> SPARSource:
    """Bind an explicit SPAR root, selection index, or manifest."""

    return SPARSource.from_path(source)


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to a prepared SPAR selection."""

    if not isinstance(source, SPARSource):
        raise TypeError("SPAR recipe requires SPARSource")
    return SPARReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Expose the complete shared spatial-interleave transform chain."""

    return spatial_interleave_reasoning.transform_names()


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one standalone SPAR spatial transform."""

    return create_transform_resolver().resolve_transform(name, config)
