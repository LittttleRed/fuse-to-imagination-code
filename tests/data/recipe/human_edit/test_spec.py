"""HumanEdit source and WDS build specification contracts."""

from data.recipe import human_edit
from data.recipe.human_edit.spec import (
    HUMAN_EDIT_DATASET_ID,
    HUMAN_EDIT_REPO_ID,
    HUMAN_EDIT_REVISION,
    build_spec,
)


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_human_edit_source_reader_and_base_spec_are_pinned() -> None:
    """Bind canonical reader input and zero-transform WDS provenance."""

    source = human_edit.create_source()
    reader = human_edit.create_reader(source, batch_size=16)
    spec = build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    assert source.repo_id == HUMAN_EDIT_REPO_ID
    assert source.revision == HUMAN_EDIT_REVISION
    assert reader.source is source
    assert spec.dataset_id == HUMAN_EDIT_DATASET_ID
    assert spec.inputs_dict() == [
        {
            "type": "hf_snapshot",
            "repo_id": HUMAN_EDIT_REPO_ID,
            "revision": HUMAN_EDIT_REVISION,
            "mappings": [
                {
                    "selector": {"config": "default", "split": "train"},
                    "subset": "default",
                    "split": "train",
                }
            ],
        }
    ]
    assert spec.build_dict() == {
        "code_revision": _CODE_REVISION,
        "target_bytes": 1024,
    }
