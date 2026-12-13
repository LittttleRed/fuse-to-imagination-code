"""Durable local filesystem helper contracts."""

import hashlib
from pathlib import Path

import pytest

import data.utils.fs as fs_utils


def test_copy_payload_reports_the_hash_computed_while_copying(
    tmp_path: Path,
) -> None:
    """Freeze payload bytes and return their identity in the same pass."""

    source = tmp_path / "source.bin"
    target = tmp_path / "target.bin"
    source.write_bytes(b"payload" * 1024)

    sha256, byte_size = fs_utils.copy_payload(source, target)

    assert target.read_bytes() == source.read_bytes()
    assert sha256 == hashlib.sha256(target.read_bytes()).hexdigest()
    assert byte_size == target.stat().st_size


def test_durable_mkdir_parents_flushes_each_created_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist every directory name created below the existing ancestor."""

    synchronized: list[Path] = []
    monkeypatch.setattr(fs_utils, "fsync_directory", synchronized.append)
    target = tmp_path / "collection" / "nested"

    resolved = fs_utils.durable_mkdir_parents(target)

    assert resolved == target
    assert target.is_dir()
    assert synchronized == [tmp_path, tmp_path / "collection"]


def test_durable_mkdir_parents_rejects_existing_file(tmp_path: Path) -> None:
    """Do not treat an existing non-directory output path as a collection root."""

    target = tmp_path / "output"
    target.write_bytes(b"not a directory")

    with pytest.raises(ValueError, match="must be a directory"):
        fs_utils.durable_mkdir_parents(target)
