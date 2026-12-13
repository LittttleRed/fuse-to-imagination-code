"""Pinned HumanEdit source identity and deterministic WDS build metadata."""

from __future__ import annotations

from collections.abc import Sequence

from data.pipeline import Transform
from data.pipeline.source import Source
from data.pipeline.source.input import (
    HfSnapshotInput,
    WDSInput,
)
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.pipeline.source.wds import WDSSource
from data.wds.spec import WDSBuildSpec


HUMAN_EDIT_DATASET_ID: str = "human_edit"
HUMAN_EDIT_REPO_ID: str = "BryanW/HumanEdit"
HUMAN_EDIT_REVISION: str = "dbc60b9ba3c17adf59e1effd8a9d92bdf2f14041"


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = HUMAN_EDIT_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable HumanEdit provenance for one transform sequence."""

    if isinstance(source, HfSnapshotSource):
        inputs = (
            HfSnapshotInput(
                repo_id=source.repo_id,
                revision=source.revision,
                mappings=(
                    {
                        "selector": {"config": "default", "split": "train"},
                        "subset": "default",
                        "split": "train",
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
        raise TypeError(f"unsupported HumanEdit source: {type(source).__name__}")

    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
