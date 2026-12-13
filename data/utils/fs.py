"""Durable local filesystem operations shared by data pipelines."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path


_COPY_CHUNK_BYTES = 8 * 1024 * 1024


def copy_payload(payload: Path | bytes, target: Path) -> tuple[str, int]:
    """Durably copy a payload and return its SHA-256 and byte count."""

    digest = hashlib.sha256()
    byte_count = 0
    with target.open("wb") as output:
        if isinstance(payload, bytes):
            output.write(payload)
            digest.update(payload)
            byte_count = len(payload)
        else:
            with payload.expanduser().resolve().open("rb") as source:
                while chunk := source.read(_COPY_CHUNK_BYTES):
                    output.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)
        output.flush()
        os.fsync(output.fileno())
    return digest.hexdigest(), byte_count


def write_bytes(path: Path, value: bytes) -> None:
    """Write and durably flush bytes to a regular file."""

    with path.open("wb") as file:
        file.write(value)
        file.flush()
        os.fsync(file.fileno())


def fsync_file(path: Path) -> None:
    """Flush a closed regular file's content to its filesystem."""

    with path.open("rb") as file:
        os.fsync(file.fileno())


def fsync_directory(path: Path) -> None:
    """Flush directory-entry changes on the containing filesystem."""

    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_mkdir(path: Path, *, exist_ok: bool = False) -> None:
    """Create one directory and durably flush its parent entry."""

    try:
        path.mkdir()
    except FileExistsError:
        if not exist_ok:
            raise
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError(f"existing path must be a real directory: {path}")
    fsync_directory(path.parent)


def durable_mkdir_parents(path: Path) -> Path:
    """Create a directory chain while durably flushing every new parent entry."""

    absolute = Path(os.path.abspath(path.expanduser()))
    if absolute.exists():
        resolved = absolute.resolve(strict=True)
        if not resolved.is_dir():
            raise ValueError(f"path must be a directory: {path}")
        return resolved

    missing: list[str] = []
    ancestor = absolute
    while not ancestor.exists():
        if ancestor.is_symlink():
            raise ValueError(f"path must not contain a broken symlink: {ancestor}")
        missing.append(ancestor.name)
        if ancestor == ancestor.parent:
            raise ValueError(f"path has no existing directory ancestor: {path}")
        ancestor = ancestor.parent

    resolved = ancestor.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"path parent must be a directory: {ancestor}")
    for name in reversed(missing):
        resolved /= name
        durable_mkdir(resolved, exist_ok=True)
    return resolved


def validate_physical_tree(root: Path, *, context: str) -> None:
    """Require a real directory tree containing only directories and regular files."""

    try:
        root_mode = root.lstat().st_mode
    except FileNotFoundError as error:
        raise ValueError(f"{context} root does not exist: {root}") from error
    if stat.S_ISLNK(root_mode):
        raise ValueError(f"{context} root must not be a symlink: {root}")
    if not stat.S_ISDIR(root_mode):
        raise ValueError(f"{context} root must be a real directory: {root}")

    symlinks: list[str] = []
    special: list[str] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(root).as_posix()
                if entry.is_symlink():
                    symlinks.append(relative)
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif not entry.is_file(follow_symlinks=False):
                    special.append(relative)

    if symlinks:
        raise ValueError(f"{context} contains symlink artifacts: {sorted(symlinks)}")
    if special:
        raise ValueError(
            f"{context} contains non-regular artifacts: {sorted(special)}"
        )
