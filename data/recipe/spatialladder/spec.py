"""SpatialLadder selection identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.spatialladder.constants import (
    SPATIALLADDER_DATASET_ID,
    SPATIALLADDER_RAW_FILE,
)
from data.recipe.spatialladder.source import SpatialLadderSource
from data.wds.spec import WDSBuildSpec


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = SPATIALLADDER_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one SpatialLadder materialization."""

    if isinstance(source, SpatialLadderSource):
        if source.revision is None:
            raise ValueError("SpatialLadder builds require a prepared bound source")
        selection_format, question_types = source.selection_policy()
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(
                    {
                        "format": selection_format,
                        "source_file": SPATIALLADDER_RAW_FILE,
                        "selection_index": source.selection_file,
                        "manifest": source.manifest_file,
                        "subset": "spatialladder",
                        "split": "train",
                        "data_type": "multi_view",
                        "image_count": 8,
                        "question_types": list(question_types),
                    },
                ),
            ),
        )
    elif isinstance(source, WDSSource):
        inputs = (WDSInput(dataset_id=source.dataset_id, revision=source.revision),)
    else:
        raise TypeError(f"unsupported SpatialLadder source: {type(source).__name__}")
    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
