"""Pinned Hugging Face selected-file source contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

import data.pipeline.source.huggingface.files as hf_files_module
from data.pipeline.error import SourceValidationError
from data.pipeline.source.huggingface.files import HfFileSetSource, HfFileSpec
from data.pipeline.source.input import HfSnapshotInput


_CONTENT: bytes = b"preview parquet"
_REVISION: str = "0123456789abcdef0123456789abcdef01234567"


def _source() -> HfFileSetSource:
    """Create one selected-file source for the synthetic payload."""

    return HfFileSetSource(
        repo_id="owner/dataset",
        revision=_REVISION,
        files=(
            HfFileSpec(
                path="preview.parquet",
                byte_size=len(_CONTENT),
                sha256=hashlib.sha256(_CONTENT).hexdigest(),
            ),
        ),
    )


def _write_source(root: Path) -> None:
    """Write the selected synthetic payload."""

    (root / "preview.parquet").write_bytes(_CONTENT)


def test_selected_file_source_validates_identity_and_content(tmp_path: Path) -> None:
    """Validate input binding, byte size, and strict content identity."""

    _write_source(tmp_path)
    source = _source()
    source.validate_input(
        HfSnapshotInput(
            repo_id=source.repo_id,
            revision=source.revision,
            mappings=({"selector": {"config": "preview"}},),
        )
    )
    source.validate(tmp_path, strict=True)


def test_selected_file_source_rejects_missing_or_changed_content(
    tmp_path: Path,
) -> None:
    """Reject absent files, wrong sizes, and same-size content changes."""

    source = _source()
    with pytest.raises(SourceValidationError, match="missing HF selected file"):
        source.validate(tmp_path)

    _write_source(tmp_path)
    (tmp_path / "preview.parquet").write_bytes(b"short")
    with pytest.raises(SourceValidationError, match="size mismatch"):
        source.validate(tmp_path)

    (tmp_path / "preview.parquet").write_bytes(b"x" * len(_CONTENT))
    source.validate(tmp_path, strict=False)
    with pytest.raises(SourceValidationError, match="SHA-256 mismatch"):
        source.validate(tmp_path, strict=True)


def test_selected_file_source_downloads_only_declared_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the immutable revision and exact allow-list to snapshot download."""

    _write_source(tmp_path)
    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(hf_files_module, "snapshot_download", download)

    resolved = _source().download(force=True)

    assert resolved == tmp_path.resolve()
    assert calls == [
        {
            "repo_id": "owner/dataset",
            "repo_type": "dataset",
            "revision": _REVISION,
            "allow_patterns": ["preview.parquet"],
            "force_download": True,
        }
    ]


@pytest.mark.parametrize("path", ["", "../preview.parquet", "/preview.parquet"])
def test_selected_file_spec_rejects_unsafe_paths(path: str) -> None:
    """Reject paths that cannot be safely resolved below a source root."""

    with pytest.raises(ValueError, match="path is unsafe"):
        HfFileSpec(
            path=path,
            byte_size=len(_CONTENT),
            sha256=hashlib.sha256(_CONTENT).hexdigest(),
        )
