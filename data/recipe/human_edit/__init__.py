"""Pinned HumanEdit source recipe and canonical reader binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.human_edit.reader import HumanEditHFSnapshotReader
from data.recipe.human_edit.spec import (
    HUMAN_EDIT_DATASET_ID,
    HUMAN_EDIT_REPO_ID,
    HUMAN_EDIT_REVISION,
    build_spec,
)


__all__ = ["build_spec", "create_reader", "create_source"]


dataset_id = HUMAN_EDIT_DATASET_ID


_TRANSFORMS: Final[
    dict[str, Callable[[Mapping[str, object]], Transform]]
] = {}


def create_source() -> HfSnapshotSource:
    """Create the immutable HumanEdit Hugging Face source."""

    return HfSnapshotSource(
        repo_id=HUMAN_EDIT_REPO_ID,
        revision=HUMAN_EDIT_REVISION,
    )


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical HumanEdit reader bound to a snapshot source."""

    if not isinstance(source, HfSnapshotSource):
        raise TypeError("HumanEdit recipe requires an HfSnapshotSource")
    return HumanEditHFSnapshotReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Return registered HumanEdit transform names in canonical order."""

    return tuple(sorted(_TRANSFORMS))


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one configured HumanEdit transform."""

    factory = _TRANSFORMS.get(name)
    if factory is None:
        raise ValueError(f"unknown HumanEdit transform: {name}")
    return factory(config)
