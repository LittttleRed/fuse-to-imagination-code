"""Final-root Project WDS publication discovery contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import data.pipeline.builder.wds as wds_builder
import data.utils.fs as fs_utils
from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.error import WDSBuildError
from data.wds.error import WDSValidationError
from data.wds.spec import WDSBuildSpec


class _InspectableSelfContainedWDSBuilder(SelfContainedWDSBuilder):
    """Expose final-root publication discovery without opening a session."""

    def find_published(
        self,
        spec: WDSBuildSpec,
        output: Path,
    ) -> PublishedDataset | None:
        """Return the publication occupying one output path, if present."""

        return self._find_published(spec, output)


def test_prepare_requires_existing_output_parent(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Keep recursive parent creation outside the direct builder contract."""

    output = tmp_path / "missing-parent" / "dataset"
    with pytest.raises(WDSBuildError, match="output parent must be an existing"):
        SelfContainedWDSBuilder().prepare(wds_spec, output)

    assert not output.parent.exists()


def test_prepare_rejects_filesystem_root_as_output(
    wds_spec: WDSBuildSpec,
) -> None:
    """Require a named final dataset directory for direct builder calls."""

    with pytest.raises(WDSBuildError, match="must name one final dataset"):
        SelfContainedWDSBuilder().prepare(wds_spec, Path("/"))


@pytest.mark.parametrize("output_kind", ["file", "symlink"])
def test_prepare_rejects_non_directory_output(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    output_kind: str,
) -> None:
    """Require the final dataset path to be absent or a real directory."""

    output = tmp_path / "dataset"
    if output_kind == "file":
        output.write_bytes(b"not a directory")
    else:
        external = tmp_path / "external"
        external.mkdir()
        output.symlink_to(external, target_is_directory=True)

    with pytest.raises(WDSBuildError, match="output must"):
        SelfContainedWDSBuilder().prepare(wds_spec, output)


def test_prepare_durably_creates_only_sibling_staging(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the final root absent until its atomic publication rename."""

    output = tmp_path / "dataset"
    synchronized: list[Path] = []
    monkeypatch.setattr(fs_utils, "fsync_directory", synchronized.append)

    opened = SelfContainedWDSBuilder().prepare(wds_spec, output)
    assert isinstance(opened, DatasetBuildSession)
    opened.close()

    assert not output.exists()
    assert synchronized == [tmp_path.resolve()]
    assert len(list(tmp_path.glob(".dataset.incomplete-*"))) == 1


def test_hidden_import_does_not_occupy_final_output(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not expose a validated import before its final sibling rename."""

    output = self_contained_dataset.root
    hidden = output.with_name(f".import-{self_contained_dataset.revision}")
    output.rename(hidden)

    found = _InspectableSelfContainedWDSBuilder().find_published(
        wds_spec,
        output,
    )

    assert found is None
    assert hidden.is_dir()


def test_returns_publication_from_revisionless_final_root(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Read internal identity from the manifest instead of the directory name."""

    found = _InspectableSelfContainedWDSBuilder().find_published(
        wds_spec,
        self_contained_dataset.root,
    )

    assert found == self_contained_dataset
    assert found.root.name != found.revision


def test_rejects_output_occupied_by_different_build(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Never overwrite a valid publication with a different build identity."""

    different = replace(wds_spec, target_bytes=wds_spec.target_bytes + 1)

    with pytest.raises(WDSBuildError, match="occupied by a different"):
        SelfContainedWDSBuilder().prepare(
            different,
            self_contained_dataset.root,
        )


def test_occupied_output_does_not_strictly_scan_unrelated_content(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a manifest-level identity mismatch before reading its TAR bytes."""

    different = replace(wds_spec, target_bytes=wds_spec.target_bytes + 1)

    def reject_content_validation(*args: object, **kwargs: object) -> object:
        """Fail if an unrelated publication reaches content validation."""

        raise AssertionError("unrelated output content must not be scanned")

    monkeypatch.setattr(
        wds_builder,
        "validate_published_dataset",
        reject_content_validation,
    )

    with pytest.raises(WDSBuildError, match="occupied by a different"):
        SelfContainedWDSBuilder().prepare(
            different,
            self_contained_dataset.root,
            force_build_from_scratch=True,
        )


def test_rejects_invalid_publication_at_output(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not treat an invalid occupied root as recoverable staging."""

    (self_contained_dataset.root / "dataset.json").write_text(
        "{",
        encoding="utf-8",
    )

    with pytest.raises(WDSValidationError):
        SelfContainedWDSBuilder().prepare(
            wds_spec,
            self_contained_dataset.root,
        )
