"""Pinned MathCanvas-Instruct identity and deterministic WDS build metadata."""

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


MATH_CANVAS_INSTRUCT_DATASET_ID: str = "math_canvas_instruct"
MATH_CANVAS_INSTRUCT_REPO_ID: str = "shiwk24/MathCanvas-Instruct"
MATH_CANVAS_INSTRUCT_REVISION: str = (
    "fa759293ced51819bbfca63c09cb834b20ddb140"
)

MATH_CANVAS_CONFIGS: tuple[tuple[str, str], ...] = (
    ("Algebra", "algebra"),
    ("Analytic_Geometry", "analytic_geometry"),
    ("Calculus_and_Vector", "calculus_and_vector"),
    ("Plane_Geometry", "plane_geometry"),
    ("Solid_Geometry", "solid_geometry"),
    ("Statistics", "statistics"),
    ("Transformational_Geometry", "transformational_geometry"),
    ("Trigonometry", "trigonometry"),
)


def build_spec(
    source: Source,
    transforms: Sequence[Transform],
    *,
    dataset_id: str = MATH_CANVAS_INSTRUCT_DATASET_ID,
    code_revision: str,
    target_bytes: int,
) -> WDSBuildSpec:
    """Build immutable MathCanvas-Instruct provenance for one transform chain."""

    if isinstance(source, HfSnapshotSource):
        inputs = (
            HfSnapshotInput(
                repo_id=source.repo_id,
                revision=source.revision,
                mappings=tuple(
                    {
                        "selector": {"config": config, "split": "train"},
                        "subset": subset,
                        "split": "train",
                    }
                    for config, subset in MATH_CANVAS_CONFIGS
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
            f"unsupported MathCanvas-Instruct source: {type(source).__name__}"
        )

    return WDSBuildSpec(
        dataset_id=dataset_id,
        inputs=inputs,
        code_revision=code_revision,
        target_bytes=target_bytes,
        transforms=tuple(transform.build_config() for transform in transforms),
    )
