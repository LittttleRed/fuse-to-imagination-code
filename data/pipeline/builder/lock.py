"""Process-scoped exclusion for local Project WDS builds."""

from __future__ import annotations

import errno
import fcntl
from pathlib import Path
from typing import BinaryIO


class BuildLockError(RuntimeError):
    """A local build lock cannot be opened or acquired."""


class BuildLock:
    """Hold one non-blocking POSIX advisory lock for a complete build session."""

    def __init__(self, path: Path, file: BinaryIO) -> None:
        """Bind an acquired lock file descriptor to its stable path."""

        self.path = path
        self._file: BinaryIO | None = file

    @classmethod
    def acquire(cls, path: Path) -> BuildLock:
        """Acquire one stable build lock or reject a concurrent process."""

        try:
            file = path.open("a+b")
        except OSError as error:
            raise BuildLockError(f"failed to open build lock {path}: {error}") from error

        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            file.close()
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise BuildLockError(f"build is already active: {path}") from error
            raise BuildLockError(
                f"failed to acquire build lock {path}: {error}"
            ) from error

        return cls(path, file)

    def close(self) -> None:
        """Release the advisory lock while retaining its stable path."""

        file = self._file
        if file is None:
            return
        self._file = None
        file.close()
