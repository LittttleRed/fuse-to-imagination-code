"""MathCanvas-Instruct source and WDS build specification contracts."""

from data.recipe import math_canvas_instruct
from data.recipe.math_canvas_instruct.spec import (
    MATH_CANVAS_CONFIGS,
    MATH_CANVAS_INSTRUCT_DATASET_ID,
    MATH_CANVAS_INSTRUCT_REPO_ID,
    MATH_CANVAS_INSTRUCT_REVISION,
    build_spec,
)


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_math_canvas_source_reader_and_base_spec_are_pinned() -> None:
    """Bind all source partitions and canonical subsets to one base build."""

    source = math_canvas_instruct.create_source()
    reader = math_canvas_instruct.create_reader(source, batch_size=16)
    spec = build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    assert source.repo_id == MATH_CANVAS_INSTRUCT_REPO_ID
    assert source.revision == MATH_CANVAS_INSTRUCT_REVISION
    assert reader.source is source
    assert spec.dataset_id == MATH_CANVAS_INSTRUCT_DATASET_ID
    assert spec.inputs_dict() == [
        {
            "type": "hf_snapshot",
            "repo_id": MATH_CANVAS_INSTRUCT_REPO_ID,
            "revision": MATH_CANVAS_INSTRUCT_REVISION,
            "mappings": [
                {
                    "selector": {"config": config, "split": "train"},
                    "subset": subset,
                    "split": "train",
                }
                for config, subset in MATH_CANVAS_CONFIGS
            ],
        }
    ]
    assert spec.build_dict() == {
        "code_revision": _CODE_REVISION,
        "target_bytes": 1024,
    }
