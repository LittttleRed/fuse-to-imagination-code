"""Spatial interleave reasoning recipe identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.spatial_interleave_reasoning.source import (
    SpatialInterleaveJsonlSource,
)
from data.wds.spec import WDSBuildSpec


SPATIAL_INTERLEAVE_REASONING_DATASET_ID = "spatial_interleave_reasoning"


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = SPATIAL_INTERLEAVE_REASONING_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one spatial interleave materialization."""

    if isinstance(source, SpatialInterleaveJsonlSource):
        if source.revision is None:
            raise ValueError(
                "spatial_interleave_reasoning builds require an explicit --source"
            )
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(
                    {
                        "format": "spatial_interleave_jsonl/v1",
                        "records": source.records_name,
                        "subset": "record.subset or default",
                        "split": "record.split or train",
                    },
                ),
            ),
        )
    elif isinstance(source, WDSSource):
        inputs = (
            WDSInput(
                dataset_id=source.dataset_id,
                revision=source.revision,
            ),
        )
    else:
        raise TypeError(
            f"unsupported spatial interleave source: {type(source).__name__}"
        )

    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
