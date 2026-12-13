"""Prepared MV-STRIDE selections and spatial transform binding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.recipe import spatial_interleave_reasoning
from data.recipe.mv_stride.constants import (
    DEFAULT_MV_STRIDE_SOURCE,
    MV_STRIDE_DATASET_ID,
)
from data.recipe.mv_stride.reader import MVStrideReader
from data.recipe.mv_stride.source import MVStrideSource
from data.recipe.mv_stride.spec import build_spec


__all__ = [
    "build_spec",
    "create_reader",
    "create_source",
    "create_source_from_path",
    "create_transform_resolver",
    "resolve_transform",
    "transform_names",
]


dataset_id = MV_STRIDE_DATASET_ID


class _MVStrideTransformResolver:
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
            raise ValueError(f"unknown MV-STRIDE transform: {name}")
        return self._delegate.resolve_transform(name, config)


def create_transform_resolver() -> _MVStrideTransformResolver:
    """Create one resource-sharing transform resolver."""

    return _MVStrideTransformResolver()


def create_source() -> MVStrideSource:
    """Bind the prepared MV-STRIDE source in the project cache."""

    return MVStrideSource.from_path(DEFAULT_MV_STRIDE_SOURCE)


def create_source_from_path(source: Path) -> MVStrideSource:
    """Bind an explicit prepared MV-STRIDE root."""

    return MVStrideSource.from_path(source)


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to one prepared source."""

    if not isinstance(source, MVStrideSource):
        raise TypeError("MV-STRIDE recipe requires MVStrideSource")
    return MVStrideReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Expose the complete shared spatial-interleave transform chain."""

    return spatial_interleave_reasoning.transform_names()


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one standalone MV-STRIDE spatial transform."""

    if name not in transform_names():
        raise ValueError(f"unknown MV-STRIDE transform: {name}")
    return spatial_interleave_reasoning.resolve_transform(name, config)
