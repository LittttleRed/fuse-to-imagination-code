"""MindCube full-corpus selection identity and WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import LocalJsonlInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.recipe.mindcube.constants import (
    MINDCUBE_DATASET_ID,
    MINDCUBE_EXCLUDED_FILE,
    MINDCUBE_EXCLUDED_SCENE_TYPES,
    MINDCUBE_FORMAT,
    MINDCUBE_INCLUDED_SCENE_TYPES,
    MINDCUBE_RAW_FILE,
    MINDCUBE_TINYBENCH_FILE,
)
from data.recipe.mindcube.source import MindCubeSource
from data.recipe.published_index import PUBLISHED_INDEX_FORMAT, published_manifest_file
from data.wds.spec import WDSBuildSpec


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = MINDCUBE_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable provenance for one MindCube selection materialization."""

    if isinstance(source, MindCubeSource):
        if source.revision is None:
            raise ValueError("MindCube builds require a prepared bound source")
        published = source.manifest_file == published_manifest_file("MindCube")
        mapping: dict[str, object] = {
            "format": PUBLISHED_INDEX_FORMAT if published else MINDCUBE_FORMAT,
            "source_file": MINDCUBE_RAW_FILE,
            "benchmark_exclusion_file": MINDCUBE_TINYBENCH_FILE,
            "selection_index": source.selection_file,
            "manifest": source.manifest_file,
            "subset": "mindcube",
            "split": "train",
            "included_scene_types": list(MINDCUBE_INCLUDED_SCENE_TYPES),
            "excluded_scene_types": list(MINDCUBE_EXCLUDED_SCENE_TYPES),
        }
        if not published:
            mapping["excluded_index"] = MINDCUBE_EXCLUDED_FILE
        inputs = (
            LocalJsonlInput(
                source_id=source.source_id,
                revision=source.revision,
                mappings=(mapping,),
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
        raise TypeError(f"unsupported MindCube source: {type(source).__name__}")

    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
