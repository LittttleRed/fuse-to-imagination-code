"""Atomic local publication helpers for Project WDS builders."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

from data.pipeline.error import DatasetPublicationError
from data.utils.fs import fsync_directory


def remove_sibling_directory_trees(paths: Sequence[Path]) -> None:
    """Remove validated sibling trees and durably flush their common parent."""

    roots = tuple(paths)
    if not roots:
        return
    parent = roots[0].parent
    if any(root.parent != parent for root in roots):
        raise ValueError("removed directory trees must share one parent")
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"removed path must be a real directory: {root}")

    removed = False
    try:
        for root in roots:
            shutil.rmtree(root)
            removed = True
    finally:
        if removed:
            fsync_directory(parent)


def atomic_publish_staging(
    staging: Path,
    output: Path,
) -> Path:
    """Atomically rename a validated staging sibling into its final root."""

    if output.exists() or output.is_symlink():
        raise DatasetPublicationError(
            f"dataset output is already published: {output}"
        )
    try:
        staging.rename(output)
    except OSError as error:
        raise DatasetPublicationError(
            f"failed to publish dataset with an atomic sibling rename: {error}"
        ) from error
    fsync_directory(output.parent)
    return output
