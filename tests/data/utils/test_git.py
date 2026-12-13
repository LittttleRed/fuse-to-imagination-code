"""Tests for Git build-revision discovery."""

from pathlib import Path
import warnings

import pytest

import data.utils.git as git_utils


_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _mock_git(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    revision: str = _REVISION,
    status: str = "",
    tracked: str = "",
    untracked: str = "",
) -> None:
    """Install deterministic Git root, revision, and status responses."""

    def run_git(directory: Path, *arguments: str) -> str:
        """Return synthetic output for one expected Git query."""

        if arguments == ("rev-parse", "--show-toplevel"):
            return str(root)
        if arguments == ("rev-parse", "HEAD"):
            return revision
        if arguments == ("status", "--short", "--untracked-files=all"):
            return status
        if arguments == ("ls-files", "--cached", "-z"):
            return tracked
        if arguments == (
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        ):
            return untracked
        raise AssertionError((directory, arguments))

    monkeypatch.setattr(git_utils, "_run_git", run_git)


@pytest.mark.parametrize("status", ["", "?? data_deprecated/legacy.py"])
def test_git_revision_returns_head_without_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    """Accept clean state and the intentionally untracked deprecated tree."""

    _mock_git(monkeypatch, tmp_path, status=status)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert git_utils.git_revision(tmp_path) == _REVISION


def test_git_revision_marks_and_warns_for_dirty_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind dirty provenance to the final non-ignored worktree snapshot."""

    path = tmp_path / "pipeline.py"
    path.write_text("first\n", encoding="utf-8")
    _mock_git(
        monkeypatch,
        tmp_path,
        status=" M data/pipeline/orchestrator.py",
        tracked="pipeline.py\0",
    )

    with pytest.warns(RuntimeWarning, match="dirty Git worktree"):
        first = git_utils.git_revision(tmp_path)

    path.write_text("second\n", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="dirty Git worktree"):
        second = git_utils.git_revision(tmp_path)

    assert first.startswith(f"{_REVISION}+dirty.")
    assert len(first) == 40 + len("+dirty.") + 64
    assert second != first


def test_git_revision_includes_untracked_non_ignored_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Include untracked build code without treating ignored artifacts as inputs."""

    path = tmp_path / "new_transform.py"
    path.write_text("transform = 1\n", encoding="utf-8")
    _mock_git(
        monkeypatch,
        tmp_path,
        status="?? new_transform.py",
        untracked="new_transform.py\0",
    )

    with pytest.warns(RuntimeWarning, match="dirty Git worktree"):
        revision = git_utils.git_revision(tmp_path)

    assert revision.startswith(f"{_REVISION}+dirty.")


def test_git_revision_requires_full_commit_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject abbreviated or otherwise invalid Git revisions."""

    _mock_git(monkeypatch, tmp_path, revision="01234567")

    with pytest.raises(RuntimeError, match="full lowercase commit SHA"):
        git_utils.git_revision(tmp_path)


def test_git_revision_requires_project_root_directory(tmp_path: Path) -> None:
    """Reject a file path instead of interpreting its parent as the project."""

    file = tmp_path / "pipeline.py"
    file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a directory"):
        git_utils.git_revision(file)


def test_git_revision_requires_repository_top_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a nested directory when the contract requires the project root."""

    nested = tmp_path / "data"
    nested.mkdir()
    monkeypatch.setattr(
        git_utils,
        "_run_git",
        lambda directory, *arguments: str(tmp_path),
    )

    with pytest.raises(ValueError, match="not the Git project root"):
        git_utils.git_revision(nested)
