"""Tests for metadata-aware text resource caching."""

from __future__ import annotations

import os
from pathlib import Path

from data.utils.text_resource import (
    _read_text_resource_cached,
    read_text_resource,
)


def test_read_text_resource_reuses_unchanged_revision(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Avoid reopening a prompt whose filesystem identity did not change."""

    prompt = tmp_path / "prompt.txt"
    prompt.write_text(" first \n", encoding="utf-8")
    original = Path.read_text
    reads = 0

    def tracked_read_text(path: Path, *args, **kwargs) -> str:
        nonlocal reads
        reads += 1
        return original(path, *args, **kwargs)

    _read_text_resource_cached.cache_clear()
    monkeypatch.setattr(Path, "read_text", tracked_read_text)

    assert read_text_resource(prompt, strip=True) == "first"
    assert read_text_resource(prompt, strip=True) == "first"
    assert reads == 1


def test_read_text_resource_invalidates_after_edit(tmp_path: Path) -> None:
    """Reload a prompt when its metadata identifies a new revision."""

    prompt = tmp_path / "prompt.txt"
    prompt.write_text("first", encoding="utf-8")
    first_stat = prompt.stat()
    _read_text_resource_cached.cache_clear()

    assert read_text_resource(prompt) == "first"
    prompt.write_text("second", encoding="utf-8")
    os.utime(prompt, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns + 1))

    assert read_text_resource(prompt) == "second"
