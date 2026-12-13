"""On-demand physical checks for self-contained recovery paths."""

import stat
from pathlib import Path
from typing import Literal

from data.pipeline.error import WDSBuildError


type RecoveryPathKind = Literal["missing", "file", "directory"]


def validate_recovery_staging(staging: Path) -> None:
    """Require one real quiescent staging root before backend recovery."""

    require_recovery_directory(
        staging,
        context="self-contained recovery staging",
    )


def recovery_path_kind(path: Path, *, context: str) -> RecoveryPathKind:
    """Classify one recovery entry without following its final symlink."""

    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return "missing"
    except OSError as error:
        raise WDSBuildError(f"failed to inspect {context}: {path}") from error

    if stat.S_ISLNK(mode):
        raise WDSBuildError(f"{context} must not be a symlink: {path}")
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "directory"
    raise WDSBuildError(
        f"{context} must be a regular file or real directory: {path}"
    )


def require_recovery_directory(path: Path, *, context: str) -> None:
    """Require one existing real recovery directory."""

    kind = recovery_path_kind(path, context=context)
    if kind != "directory":
        raise WDSBuildError(
            f"{context} must be an existing real directory: {path}"
        )


def require_recovery_directory_if_present(path: Path, *, context: str) -> bool:
    """Validate an optional recovery directory and report its presence."""

    kind = recovery_path_kind(path, context=context)
    if kind == "missing":
        return False
    if kind != "directory":
        raise WDSBuildError(
            f"{context} must be a real directory: {path}"
        )
    return True


def require_recovery_file(path: Path, *, context: str) -> None:
    """Require one existing regular recovery file."""

    kind = recovery_path_kind(path, context=context)
    if kind != "file":
        raise WDSBuildError(
            f"{context} must be an existing regular file: {path}"
        )


def require_recovery_file_if_present(path: Path, *, context: str) -> bool:
    """Validate an optional recovery file and report its presence."""

    kind = recovery_path_kind(path, context=context)
    if kind == "missing":
        return False
    if kind != "file":
        raise WDSBuildError(f"{context} must be a regular file: {path}")
    return True
