"""Git revision discovery for reproducible dataset build provenance."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import warnings
from pathlib import Path
from typing import Final

from data.utils.digest import file_sha256, framed_sha256


_COMMIT_SHA_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")
_CODE_REVISION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[0-9a-f]{40}(?:\+dirty\.[0-9a-f]{64})?"
)


def validate_code_revision(value: object) -> None:
    """Require a full Git commit with an optional dirty-worktree digest."""

    if not isinstance(value, str) or _CODE_REVISION_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "code_revision must be a 40-character lowercase commit SHA "
            "optionally suffixed with +dirty.<64-character lowercase SHA-256>"
        )


def git_revision(project_root: Path) -> str:
    """Return HEAD plus an exact non-ignored worktree digest when dirty."""

    root = project_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Git project root must be a directory: {root}")
    actual_root = Path(_run_git(root, "rev-parse", "--show-toplevel")).resolve()
    if actual_root != root:
        raise ValueError(f"path is not the Git project root: {root}")

    revision = _run_git(root, "rev-parse", "HEAD")
    if _COMMIT_SHA_PATTERN.fullmatch(revision) is None:
        raise RuntimeError(f"Git HEAD is not a full lowercase commit SHA: {revision!r}")

    status = _run_git(root, "status", "--short", "--untracked-files=all")
    dirty = tuple(
        line
        for line in status.splitlines()
        if line and not line.startswith("?? data_deprecated/")
    )
    if dirty:
        worktree_digest = _worktree_digest(root)
        warnings.warn(
            "dataset build uses a dirty Git worktree; code_revision includes "
            "a digest of tracked and untracked non-ignored files",
            RuntimeWarning,
            stacklevel=2,
        )
        revision += f"+dirty.{worktree_digest}"
    return revision


def _worktree_digest(root: Path) -> str:
    """Hash the final tracked and untracked non-ignored worktree snapshot."""

    tracked = _git_paths(root, "ls-files", "--cached", "-z")
    untracked = tuple(
        path
        for path in _git_paths(
            root,
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        )
        if not path.startswith("data_deprecated/")
    )
    fields: list[bytes] = []
    for relative in sorted(set((*tracked, *untracked))):
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise RuntimeError(f"Git returned an unsafe worktree path: {relative!r}")
        path = root / relative_path
        fields.append(relative.encode("utf-8"))
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            fields.append(b"D")
            continue
        if stat.S_ISLNK(metadata.st_mode):
            fields.extend((b"L", os.fsencode(os.readlink(path))))
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"unsupported Git worktree entry: {relative}")
        fields.extend(
            (
                b"F",
                b"X" if metadata.st_mode & stat.S_IXUSR else b"-",
                metadata.st_size.to_bytes(8, "big"),
                bytes.fromhex(file_sha256(path)),
            )
        )
    return framed_sha256(fields)


def _git_paths(root: Path, *arguments: str) -> tuple[str, ...]:
    """Return NUL-delimited relative paths from one Git query."""

    return tuple(path for path in _run_git(root, *arguments).split("\0") if path)


def _run_git(directory: Path, *arguments: str) -> str:
    """Run one read-only Git command and return stripped standard output."""

    try:
        result = subprocess.run(
            ("git", "-C", str(directory), *arguments),
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Git executable is not available") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.strip() or str(error)
        raise RuntimeError(f"Git command failed: {message}") from error
    return result.stdout.strip()
