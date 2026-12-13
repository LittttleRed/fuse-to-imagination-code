"""Format-independent atomic dataset publication contracts."""

from pathlib import Path

import pytest

from data.pipeline.builder.publication import (
    atomic_publish_staging,
    remove_sibling_directory_trees,
)


def test_atomic_publication_fsyncs_output_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make the final sibling rename durable in its parent directory."""

    output = tmp_path / "dataset"
    staging = tmp_path / ".dataset.incomplete-build"
    staging.mkdir()
    synced: list[Path] = []
    monkeypatch.setattr(
        "data.pipeline.builder.publication.fsync_directory",
        synced.append,
    )

    final_root = atomic_publish_staging(staging, output)

    assert final_root == output
    assert final_root.is_dir()
    assert synced == [tmp_path]


def test_remove_sibling_directory_trees_fsyncs_common_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Share durable physical deletion after caller-owned validation."""

    parent = tmp_path / "dataset"
    first = parent / "first"
    second = parent / "second"
    first.mkdir(parents=True)
    second.mkdir()
    (first / "content").write_text("first\n", encoding="utf-8")
    (second / "content").write_text("second\n", encoding="utf-8")
    synced: list[Path] = []
    monkeypatch.setattr(
        "data.pipeline.builder.publication.fsync_directory",
        synced.append,
    )

    remove_sibling_directory_trees((first, second))

    assert not first.exists()
    assert not second.exists()
    assert synced == [parent]


def test_remove_directory_trees_rejects_different_parents(
    tmp_path: Path,
) -> None:
    """Reject a deletion batch without one durable parent boundary."""

    first = tmp_path / "first/root"
    second = tmp_path / "second/root"
    first.mkdir(parents=True)
    second.mkdir(parents=True)

    with pytest.raises(ValueError, match="share one parent"):
        remove_sibling_directory_trees((first, second))

    assert first.is_dir()
    assert second.is_dir()
