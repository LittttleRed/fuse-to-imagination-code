"""Pinned Hugging Face snapshot resolution and integrity contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.hf_api import RepoFile

import data.pipeline.source.huggingface.snapshot as hf_snapshot_module
from data.pipeline.source.input import HfSnapshotInput
from data.pipeline.error import SourceValidationError
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource


_METADATA: bytes = b"dataset metadata\n"
_PARQUET: bytes = b"parquet bytes\x00\x01"
_REVISION: str = "0123456789abcdef0123456789abcdef01234567"


def _git_blob_id(content: bytes) -> str:
    """Compute the ordinary Git blob identity used by Hub metadata."""

    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {len(content)}\0".encode())
    digest.update(content)
    return digest.hexdigest()


def _repo_file(path: str, content: bytes, *, lfs: bool) -> RepoFile:
    """Create one synthetic Hub file entry."""

    lfs_metadata = None
    if lfs:
        lfs_metadata = {
            "size": len(content),
            "oid": hashlib.sha256(content).hexdigest(),
            "pointerSize": 128,
        }
    return RepoFile(
        path=path,
        size=len(content),
        oid=_git_blob_id(content),
        lfs=lfs_metadata,
    )


def _write_snapshot(root: Path) -> None:
    """Write the expected synthetic snapshot tree."""

    (root / "data").mkdir()
    (root / "README.md").write_bytes(_METADATA)
    (root / "data/train.parquet").write_bytes(_PARQUET)


class FakeHfApi:
    """Return deterministic remote tree metadata."""

    def __init__(self, files: list[RepoFile]) -> None:
        """Bind the remote file list."""

        self.files = files
        self.calls: list[dict[str, Any]] = []

    def list_repo_tree(self, repo_id: str, **kwargs: Any) -> list[RepoFile]:
        """Record and return one recursive repository listing."""

        self.calls.append({"repo_id": repo_id, **kwargs})
        return self.files


@pytest.fixture
def api() -> FakeHfApi:
    """Create the expected remote tree."""

    return FakeHfApi(
        [
            _repo_file("README.md", _METADATA, lfs=False),
            _repo_file("data/train.parquet", _PARQUET, lfs=True),
        ]
    )


@pytest.fixture
def source(api: FakeHfApi) -> HfSnapshotSource:
    """Create a source bound to the fake API."""

    return HfSnapshotSource(
        repo_id="owner/dataset",
        revision=_REVISION,
        _api=api,  # type: ignore[arg-type]
    )


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """Create a valid local snapshot."""

    _write_snapshot(tmp_path)
    return tmp_path


def test_requires_immutable_commit_revision(api: FakeHfApi) -> None:
    """Reject mutable branch and tag identities."""

    with pytest.raises(ValueError, match="40-character lowercase commit SHA"):
        HfSnapshotSource(
            repo_id="owner/dataset",
            revision="main",
            _api=api,  # type: ignore[arg-type]
        )


def test_source_input_binding_ignores_build_mappings(
    source: HfSnapshotSource,
) -> None:
    """Match live HF identity without treating build mappings as source fields."""

    source.validate_input(
        HfSnapshotInput(
            repo_id=source.repo_id,
            revision=source.revision,
            mappings=({"selector": {"split": "train"}},),
        )
    )


@pytest.mark.parametrize("repo_id", ["dataset", "/dataset", "owner/", "a/b/c"])
def test_requires_owner_repository_id(api: FakeHfApi, repo_id: str) -> None:
    """Keep source repository identity aligned with manifest provenance."""

    with pytest.raises(ValueError, match="owner/repository"):
        HfSnapshotSource(
            repo_id=repo_id,
            revision=_REVISION,
            _api=api,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("remote_path", ["../x", "/x"])
def test_expected_files_rejects_unsafe_remote_path(remote_path: str) -> None:
    """Reject traversal and absolute paths before local path construction."""

    api = FakeHfApi([_repo_file(remote_path, b"x", lfs=False)])
    source = HfSnapshotSource(
        repo_id="owner/dataset",
        revision=_REVISION,
        _api=api,  # type: ignore[arg-type]
    )

    with pytest.raises(SourceValidationError, match="unsafe path"):
        _ = source.expected_files


def test_download_uses_pinned_dataset_revision(
    source: HfSnapshotSource,
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Download only the configured immutable dataset revision."""

    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(hf_snapshot_module, "snapshot_download", download)

    assert source.download(force=True) == snapshot.resolve()
    assert calls == [
        {
            "repo_id": "owner/dataset",
            "repo_type": "dataset",
            "revision": _REVISION,
            "force_download": True,
        }
    ]


def test_resolve_uses_existing_cached_snapshot(
    source: HfSnapshotSource,
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer a validated cached snapshot."""

    calls: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(hf_snapshot_module, "snapshot_download", download)

    assert source.resolve() == snapshot.resolve()
    assert calls == [
        {
            "repo_id": "owner/dataset",
            "repo_type": "dataset",
            "revision": _REVISION,
            "local_files_only": True,
        }
    ]


def test_resolve_downloads_when_cache_is_missing(
    source: HfSnapshotSource,
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to a pinned download when the cache is absent."""

    responses: list[Exception | str] = [
        LocalEntryNotFoundError("not cached"),
        str(snapshot),
    ]

    def download(**kwargs: Any) -> str:
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(hf_snapshot_module, "snapshot_download", download)

    assert source.resolve() == snapshot.resolve()
    assert not responses


def test_non_strict_checks_presence_and_size(
    source: HfSnapshotSource,
    snapshot: Path,
    api: FakeHfApi,
) -> None:
    """Run the bounded remote-tree preflight."""

    source.validate(snapshot)

    assert api.calls == [
        {
            "repo_id": "owner/dataset",
            "repo_type": "dataset",
            "revision": _REVISION,
            "recursive": True,
            "expand": True,
        }
    ]


def test_non_strict_rejects_missing_file(
    source: HfSnapshotSource,
    tmp_path: Path,
) -> None:
    """Reject incomplete local snapshots."""

    (tmp_path / "README.md").write_bytes(_METADATA)

    with pytest.raises(SourceValidationError, match="missing snapshot file"):
        source.validate(tmp_path)


def test_non_strict_rejects_wrong_size(
    source: HfSnapshotSource,
    snapshot: Path,
) -> None:
    """Reject local files with an unexpected byte size."""

    (snapshot / "README.md").write_bytes(b"wrong size")

    with pytest.raises(SourceValidationError, match="snapshot size mismatch"):
        source.validate(snapshot)


def test_non_strict_allows_same_size_content_change(
    source: HfSnapshotSource,
    snapshot: Path,
) -> None:
    """Keep non-strict validation metadata-only."""

    (snapshot / "README.md").write_bytes(b"x" * len(_METADATA))
    source.validate(snapshot, strict=False)


def test_non_strict_allows_unexpected_file(
    source: HfSnapshotSource,
    snapshot: Path,
) -> None:
    """Keep exact-tree checks in strict mode."""

    (snapshot / "_SUCCESS").write_text("unexpected\n", encoding="utf-8")
    source.validate(snapshot, strict=False)


def test_strict_validates_git_blob_and_lfs_sha256(
    source: HfSnapshotSource,
    snapshot: Path,
) -> None:
    """Accept exact ordinary Git and LFS content identities."""

    source.validate(snapshot, strict=True)


@pytest.mark.parametrize(
    ("relative_path", "byte_size", "message"),
    [
        ("README.md", len(_METADATA), "Git blob SHA-1 mismatch"),
        ("data/train.parquet", len(_PARQUET), "SHA-256 mismatch"),
    ],
)
def test_strict_rejects_same_size_content_change(
    source: HfSnapshotSource,
    snapshot: Path,
    relative_path: str,
    byte_size: int,
    message: str,
) -> None:
    """Verify ordinary Git and LFS content identities under strict validation."""

    (snapshot / relative_path).write_bytes(b"x" * byte_size)

    with pytest.raises(SourceValidationError, match=message):
        source.validate(snapshot, strict=True)


def test_strict_rejects_unexpected_file(
    source: HfSnapshotSource,
    snapshot: Path,
) -> None:
    """Reject content absent from the remote tree."""

    (snapshot / "_SUCCESS").write_text("unexpected\n", encoding="utf-8")

    with pytest.raises(SourceValidationError, match="unexpected files"):
        source.validate(snapshot, strict=True)
