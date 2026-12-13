"""CA-VQA local selection identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.ca_vqa.constants import (
    CA_VQA_DATASET_ID,
    CA_VQA_FORMAT,
    CA_VQA_TASKS,
)
from data.recipe.ca_vqa.source import CAVQASource
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT, published_manifest_file
from data.wds.spec import WDSBuildSpec


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = CA_VQA_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one local CA-VQA materialization."""

    if isinstance(source, CAVQASource):
        if source.revision is None:
            raise ValueError("CA-VQA builds require a prepared bound source")
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(
                    {
                        "format": (
                            PUBLISHED_INDEX_FORMAT
                            if source.manifest_file == published_manifest_file("CA-VQA")
                            else CA_VQA_FORMAT
                        ),
                        "selection_index": source.selection_file,
                        "manifest": source.manifest_file,
                        "subset": "ca_vqa",
                        "split": "train",
                        "tasks": list(CA_VQA_TASKS),
                        "image_count_range": [2, 5],
                    },
                ),
            ),
        )
    elif isinstance(source, WDSSource):
        inputs = (WDSInput(dataset_id=source.dataset_id, revision=source.revision),)
    else:
        raise TypeError(f"unsupported CA-VQA source: {type(source).__name__}")
    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
