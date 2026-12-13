"""WDS build specification and content revision contracts."""

from typing import Any, cast

import pytest

from data.wds.artifact import Artifact
from data.pipeline.source.input import HfSnapshotInput
from data.wds.revision import compute_revision
from data.wds.spec import WDSBuildSpec


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"
_HF_REVISION = "89abcdef0123456789abcdef0123456789abcdef"


def _build_spec() -> WDSBuildSpec:
    """Create one valid build spec for boundary validation tests."""

    return WDSBuildSpec(
        dataset_id="synthetic",
        inputs=(
            HfSnapshotInput(
                repo_id="owner/synthetic",
                revision=_HF_REVISION,
            ),
        ),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )


def test_build_spec_rejects_non_positive_target_bytes() -> None:
    """Keep shard rollover configuration positive without a policy wrapper."""

    spec = _build_spec()
    with pytest.raises(ValueError, match="target_bytes must be positive"):
        WDSBuildSpec(
            dataset_id=spec.dataset_id,
            inputs=spec.inputs,
            code_revision=spec.code_revision,
            target_bytes=0,
        )


@pytest.mark.parametrize(
    "code_revision",
    [
        _CODE_REVISION,
        f"{_CODE_REVISION}+dirty.{'a' * 64}",
    ],
)
def test_build_spec_accepts_clean_or_dirty_code_revision(
    code_revision: str,
) -> None:
    """Preserve the exact clean or dirty Git provenance marker."""

    spec = _build_spec()
    configured = WDSBuildSpec(
        dataset_id=spec.dataset_id,
        inputs=spec.inputs,
        code_revision=code_revision,
        target_bytes=spec.target_bytes,
    )

    assert configured.code_revision == code_revision
    assert configured.build_dict()["code_revision"] == code_revision


@pytest.mark.parametrize(
    "code_revision",
    [
        "01234567",
        f"{_CODE_REVISION}+dirty",
        f"{_CODE_REVISION}+modified",
        f"{_CODE_REVISION}+dirty.01234567",
        f"{_CODE_REVISION}+dirty.{'A' * 64}",
    ],
)
def test_build_spec_rejects_invalid_code_revision(code_revision: str) -> None:
    """Reject code identities outside the clean-or-dirty wire contract."""

    spec = _build_spec()
    with pytest.raises(ValueError, match="optionally suffixed with \\+dirty"):
        WDSBuildSpec(
            dataset_id=spec.dataset_id,
            inputs=spec.inputs,
            code_revision=code_revision,
            target_bytes=spec.target_bytes,
        )


def test_revision_requires_counted_record_and_shard_artifacts() -> None:
    """Reject optional-count artifacts at the revision boundary."""

    uncounted = Artifact(sha256="0" * 64, byte_size=1)
    counted = Artifact(sha256="1" * 64, byte_size=1, count=1)
    spec = _build_spec()

    with pytest.raises(ValueError, match="records artifact requires a count"):
        compute_revision(
            spec,
            {"records": uncounted, "shards": counted},
            storage="self_contained",
        )
    with pytest.raises(ValueError, match="shards artifact requires a count"):
        compute_revision(
            spec,
            {"records": counted, "shards": uncounted},
            storage="self_contained",
        )


def test_artifact_count_accepts_zero_and_rejects_negative() -> None:
    """Treat count as a cardinality while rejecting invalid negatives."""

    assert Artifact(sha256="0" * 64, byte_size=0, count=0).count == 0
    with pytest.raises(ValueError, match="must not be negative"):
        Artifact(sha256="0" * 64, byte_size=0, count=-1)


def test_revision_identity_includes_storage_backend() -> None:
    """Keep sibling WDS backends in distinct content revision namespaces."""

    spec = _build_spec()
    content = {
        "records": Artifact(sha256="0" * 64, byte_size=1, count=1),
        "shards": Artifact(sha256="1" * 64, byte_size=1, count=1),
    }
    self_contained_revision = compute_revision(
        spec,
        content,
        storage="self_contained",
    )

    assert (
        self_contained_revision
        == "5c5ad81c9e6fe8f952a4a6b5894657c5480faecd29a5a04d351f499ae61d8e38"
    )
    assert self_contained_revision != compute_revision(
        spec,
        content,
        storage="virtual",
    )


def test_build_spec_deeply_freezes_transform_metadata() -> None:
    """Keep build identity detached from mutable caller-owned configuration."""

    transform = {
        "name": "process",
        "options": {"steps": ["decode", "map"]},
    }
    spec = WDSBuildSpec(
        dataset_id="synthetic",
        inputs=(
            HfSnapshotInput(
                repo_id="owner/synthetic",
                revision=_HF_REVISION,
            ),
        ),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
        transforms=(transform,),
    )
    expected = spec.build_dict()

    transform["name"] = "changed"
    transform["options"]["steps"].append("filter")

    assert spec.build_dict() == expected
    frozen_transform = cast(Any, spec.transforms[0])
    with pytest.raises(TypeError):
        frozen_transform["options"]["steps"] = ("changed",)
