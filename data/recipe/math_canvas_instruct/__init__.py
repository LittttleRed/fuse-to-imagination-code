"""Pinned MathCanvas-Instruct source recipe and canonical reader binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.math_canvas_instruct.reader import (
    MathCanvasInstructHFSnapshotReader,
)
from data.recipe.math_canvas_instruct.spec import (
    MATH_CANVAS_INSTRUCT_DATASET_ID,
    MATH_CANVAS_INSTRUCT_REPO_ID,
    MATH_CANVAS_INSTRUCT_REVISION,
    build_spec,
)


__all__ = ["build_spec", "create_reader", "create_source"]


dataset_id = MATH_CANVAS_INSTRUCT_DATASET_ID


_TRANSFORMS: Final[
    dict[str, Callable[[Mapping[str, object]], Transform]]
] = {}


def create_source() -> HfSnapshotSource:
    """Create the immutable MathCanvas-Instruct Hugging Face source."""

    return HfSnapshotSource(
        repo_id=MATH_CANVAS_INSTRUCT_REPO_ID,
        revision=MATH_CANVAS_INSTRUCT_REVISION,
    )


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to a snapshot source."""

    if not isinstance(source, HfSnapshotSource):
        raise TypeError(
            "MathCanvas-Instruct recipe requires an HfSnapshotSource"
        )
    return MathCanvasInstructHFSnapshotReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Return registered transform names in canonical order."""

    return tuple(sorted(_TRANSFORMS))


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one configured MathCanvas-Instruct transform."""

    factory = _TRANSFORMS.get(name)
    if factory is None:
        raise ValueError(f"unknown MathCanvas-Instruct transform: {name}")
    return factory(config)
