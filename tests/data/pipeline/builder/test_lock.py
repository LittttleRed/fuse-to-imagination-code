"""Reusable local dataset build-lock contracts."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from data.pipeline.builder.lock import BuildLock, BuildLockError


def test_build_lock_rejects_concurrent_holder_and_remains_reusable(
    tmp_path: Path,
) -> None:
    """Reject a second holder without deleting the stable lock inode."""

    path = tmp_path / "build.lock"
    lock = BuildLock.acquire(path)
    try:
        with pytest.raises(BuildLockError, match="already active"):
            BuildLock.acquire(path)
    finally:
        lock.close()

    assert lock.path.is_file()
    reacquired = BuildLock.acquire(path)
    reacquired.close()


def test_process_termination_releases_build_lock(tmp_path: Path) -> None:
    """Rely on process-owned file descriptors to release a killed build."""

    path = tmp_path / "build.lock"
    ready = tmp_path / "ready"
    script = "\n".join(
        (
            "import sys",
            "import time",
            "from pathlib import Path",
            "from data.pipeline.builder.lock import BuildLock",
            "lock = BuildLock.acquire(Path(sys.argv[1]))",
            "Path(sys.argv[2]).write_text('ready', encoding='utf-8')",
            "time.sleep(60)",
        )
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(path),
            str(ready),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.is_file() and time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail("lock-holder process exited before acquiring the lock")
            time.sleep(0.01)
        assert ready.is_file()

        with pytest.raises(BuildLockError, match="already active"):
            BuildLock.acquire(path)

        process.kill()
        process.wait(timeout=5)
        recovered = BuildLock.acquire(path)
        recovered.close()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
