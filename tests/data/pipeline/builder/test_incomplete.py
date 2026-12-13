"""Project WDS incomplete build manifest contracts."""

import json
from pathlib import Path

import pytest

from data.pipeline.builder.incomplete import (
    IncompleteDatasetManifest,
    compute_build_id,
)
from data.wds.artifact import Artifact
from data.wds.spec import WDSBuildSpec


def test_incomplete_manifest_round_trips_and_completes(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Bind recovery identity to the spec and transition purely to completion."""

    path = tmp_path / "dataset.incomplete.json"
    incomplete = IncompleteDatasetManifest.from_spec(
        wds_spec,
        storage="self_contained",
    )
    incomplete.write(path)

    restored = IncompleteDatasetManifest.read(path)
    records = Artifact("a" * 64, 123, 4)
    shards = Artifact("b" * 64, 456, 3)
    completed = restored.complete(content={"records": records, "shards": shards})

    assert restored == incomplete
    assert restored.build_id == compute_build_id(
        wds_spec,
        storage="self_contained",
    )
    assert restored.to_build_spec() == wds_spec
    assert completed.to_build_spec() == wds_spec
    assert len(completed.revision) == 64


def test_incomplete_build_identity_includes_storage_backend(
    wds_spec: WDSBuildSpec,
) -> None:
    """Prevent sibling WDS backends from sharing incomplete staging identity."""

    assert compute_build_id(
        wds_spec,
        storage="self_contained",
    ) != compute_build_id(
        wds_spec,
        storage="virtual",
    )


def test_incomplete_manifest_rejects_non_string_build_id(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not stringify invalid recovery identities."""

    path = tmp_path / "dataset.incomplete.json"
    IncompleteDatasetManifest.from_spec(
        wds_spec,
        storage="self_contained",
    ).write(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["build_id"] = 123
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="build_id must be a string"):
        IncompleteDatasetManifest.read(path)
