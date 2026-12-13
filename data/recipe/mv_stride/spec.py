"""MV-STRIDE selection identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.mv_stride.constants import (
    MV_STRIDE_DATASET_ID,
    MV_STRIDE_FORMAT,
    MV_STRIDE_LEVELS,
    MV_STRIDE_MAX_IMAGES,
    MV_STRIDE_MIN_IMAGES,
)
from data.recipe.mv_stride.source import MVStrideSource
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT, published_manifest_file
from data.wds.spec import WDSBuildSpec


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = MV_STRIDE_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one MV-STRIDE materialization."""

    if isinstance(source, MVStrideSource):
        if source.revision is None:
            raise ValueError("MV-STRIDE builds require a prepared bound source")
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(
                    {
                        "format": (
                            PUBLISHED_INDEX_FORMAT
                            if source.manifest_file == published_manifest_file("MV-STRIDE")
                            else MV_STRIDE_FORMAT
                        ),
                        "selection_index": source.selection_file,
                        "manifest": source.manifest_file,
                        "source_manifest": source.source_manifest_file,
                        "subset": "mv_stride",
                        "split": "train",
                        "accepted_levels": list(MV_STRIDE_LEVELS),
                        "image_count_range": [
                            MV_STRIDE_MIN_IMAGES,
                            MV_STRIDE_MAX_IMAGES,
                        ],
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
        raise TypeError(f"unsupported MV-STRIDE source: {type(source).__name__}")
    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
