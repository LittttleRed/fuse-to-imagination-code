"""Tests for explicit WDS recovery across implementation-only changes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from data.cli.resume import resolve_forced_resume_spec
from data.pipeline.builder.incomplete import (
    IncompleteDatasetManifest,
    compute_build_id,
)
from data.wds.manifest import DatasetManifest
from data.wds.spec import WDSBuildSpec


_OLD_REVISION = "1" * 40
_CURRENT_REVISION = "2" * 40


def test_force_resume_reuses_implementation_compatible_staging(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Select an incomplete build when its implementation identity is older."""

    old = replace(
        wds_spec,
        code_revision=_OLD_REVISION,
        transforms=(
            {
                "name": "generate",
                "provider": {"prompt_sha256": "old"},
                "config": {"schema_version": "v1"},
            },
        ),
    )
    current = replace(
        wds_spec,
        code_revision=_CURRENT_REVISION,
        transforms=(
            {
                "name": "generate",
                "provider": {"prompt_sha256": "new"},
                "config": {"schema_version": "v2"},
            },
        ),
    )
    output = tmp_path / "output-wds"
    build_id = compute_build_id(old, storage="self_contained")
    staging = tmp_path / f".output-wds.incomplete-{build_id}"
    staging.mkdir()
    IncompleteDatasetManifest.from_spec(old, storage="self_contained").write(
        staging / "dataset.incomplete.json"
    )

    selected, event = resolve_forced_resume_spec(
        current,
        output,
        storage="self_contained",
    )

    assert selected == old
    assert event == {
        "event": "wds_forced_resume",
        "state": "incomplete",
        "location": str(staging),
        "build_id": build_id,
        "manifest_code_revision": _OLD_REVISION,
        "runtime_code_revision": _CURRENT_REVISION,
        "ignored_identity_fields": [
            "code_revision",
            "transform_implementation_metadata",
        ],
    }


def test_force_resume_reuses_implementation_compatible_publication(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Treat a completed compatible source build as already published."""

    old = replace(wds_spec, code_revision=_OLD_REVISION)
    current = replace(wds_spec, code_revision=_CURRENT_REVISION)
    output = tmp_path / "output-wds"
    output.mkdir()
    DatasetManifest.from_spec(
        old,
        "a" * 64,
        storage="self_contained",
    ).write(output / "dataset.json")

    selected, event = resolve_forced_resume_spec(
        current,
        output,
        storage="self_contained",
    )

    assert selected == old
    assert event is not None
    assert event["state"] == "published"
    assert event["runtime_code_revision"] == _CURRENT_REVISION


def test_force_resume_rejects_external_parameter_changes(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Refuse to reuse checkpoints when an external output parameter changed."""

    old = replace(wds_spec, code_revision=_OLD_REVISION)
    current = replace(
        wds_spec,
        code_revision=_CURRENT_REVISION,
        target_bytes=wds_spec.target_bytes + 1,
    )
    output = tmp_path / "output-wds"
    build_id = compute_build_id(old, storage="self_contained")
    staging = tmp_path / f".output-wds.incomplete-{build_id}"
    staging.mkdir()
    IncompleteDatasetManifest.from_spec(old, storage="self_contained").write(
        staging / "dataset.incomplete.json"
    )

    with pytest.raises(ValueError, match="output parameters differ"):
        resolve_forced_resume_spec(
            current,
            output,
            storage="self_contained",
        )


def test_force_resume_rejects_transform_name_changes(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Keep the selected transform sequence as a force-resume parameter."""

    old = replace(
        wds_spec,
        code_revision=_OLD_REVISION,
        transforms=({"name": "prepare"}, {"name": "generate"}),
    )
    current = replace(
        wds_spec,
        code_revision=_CURRENT_REVISION,
        transforms=({"name": "generate"}, {"name": "prepare"}),
    )
    output = tmp_path / "output-wds"
    build_id = compute_build_id(old, storage="self_contained")
    staging = tmp_path / f".output-wds.incomplete-{build_id}"
    staging.mkdir()
    IncompleteDatasetManifest.from_spec(old, storage="self_contained").write(
        staging / "dataset.incomplete.json"
    )

    with pytest.raises(ValueError, match="output parameters differ"):
        resolve_forced_resume_spec(
            current,
            output,
            storage="self_contained",
        )


def test_force_resume_starts_normally_without_prior_state(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Keep the current identity when no previous build exists."""

    selected, event = resolve_forced_resume_spec(
        wds_spec,
        tmp_path / "output-wds",
        storage="self_contained",
    )

    assert selected == wds_spec
    assert event is None
