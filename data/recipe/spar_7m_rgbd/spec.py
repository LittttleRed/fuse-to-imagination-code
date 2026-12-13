"""SPAR-7M-RGBD selection identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.spar_7m_rgbd.constants import SPAR_DATASET_ID
from data.recipe.spar_7m_rgbd.source import SPARSource
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT, published_manifest_file
from data.wds.spec import WDSBuildSpec


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = SPAR_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one SPAR materialization."""

    if isinstance(source, SPARSource):
        if source.revision is None:
            raise ValueError("SPAR builds require a prepared bound source")
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(
                    {
                        "format": (
                            PUBLISHED_INDEX_FORMAT
                            if source.manifest_file
                            == published_manifest_file("SPAR-7M-RGBD")
                            else "spar_7m_rgbd/selected_train/v1"
                        ),
                        "manifest": source.manifest_file,
                        "selection_index": source.selection_file,
                        "bbox_rendering": "in_memory_normalized_xyxy_official_route/v2",
                        "subset": "spar_7m_rgbd",
                        "split": "train",
                    },
                ),
            ),
        )
    elif isinstance(source, WDSSource):
        inputs = (WDSInput(dataset_id=source.dataset_id, revision=source.revision),)
    else:
        raise TypeError(f"unsupported SPAR source: {type(source).__name__}")
    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
