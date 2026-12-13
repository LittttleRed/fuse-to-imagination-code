"""Pinned Hugging Face snapshot resolution and integrity validation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.hf_api import RepoFile

from data.pipeline.source.input import HfSnapshotInput, SourceInput
from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.utils.digest import file_sha256, git_blob_sha1
from data.utils.json import canonical_json_text


_COMMIT_SHA_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class _HfSnapshotFile:
    """Validation metadata for one file in a pinned Hugging Face tree."""

    path: str
    size: int
    blob_id: str
    lfs_sha256: str | None

    @classmethod
    def from_repo_file(cls, file: RepoFile) -> _HfSnapshotFile:
        """Create safe local validation metadata from one Hub file entry."""

        relative_path = PurePosixPath(file.path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise SourceValidationError(f"unsafe path in remote snapshot: {file.path}")

        return cls(
            path=file.path,
            size=file.size,
            blob_id=file.blob_id,
            lfs_sha256=file.lfs.sha256 if file.lfs is not None else None,
        )


@dataclass(frozen=True)
class HfSnapshotSource(Source):
    """A dataset snapshot pinned to one Hugging Face repository revision.

    Non-strict validation requires every remote file to exist locally with the
    expected byte size. Strict validation additionally checks the exact local
    file tree and content IDs. LFS objects use their content SHA-256; ordinary
    Git files use the Git blob SHA-1 published by the Hub.
    """

    repo_id: str
    revision: str
    _api: HfApi = field(
        default_factory=HfApi,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Require an immutable full commit revision."""

        repo_parts = self.repo_id.split("/") if isinstance(self.repo_id, str) else ()
        if len(repo_parts) != 2 or any(not part for part in repo_parts):
            raise ValueError("repo_id must use the owner/repository form")
        if _COMMIT_SHA_PATTERN.fullmatch(self.revision) is None:
            raise ValueError(
                "revision must be an immutable 40-character lowercase commit SHA"
            )

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this live snapshot to one declarative HF source input."""

        if not isinstance(source_input, HfSnapshotInput):
            raise ValueError(
                "HfSnapshotSource requires HfSnapshotInput, got "
                f"{type(source_input).__name__}"
            )

        actual = {"repo_id": self.repo_id, "revision": self.revision}
        expected = {
            "repo_id": source_input.repo_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "Hugging Face source does not match the declared source input: "
                f"actual={canonical_json_text(actual)}, "
                f"expected={canonical_json_text(expected)}"
            )

    @cached_property
    def expected_files(self) -> Mapping[str, _HfSnapshotFile]:
        """Load and cache validation metadata for the pinned remote tree."""

        tree = self._api.list_repo_tree(
            self.repo_id,
            repo_type="dataset",
            revision=self.revision,
            recursive=True,
            expand=True,
        )

        files: dict[str, _HfSnapshotFile] = {}
        for item in tree:
            if not isinstance(item, RepoFile):
                continue
            metadata = _HfSnapshotFile.from_repo_file(item)
            files[metadata.path] = metadata

        if not files:
            raise SourceValidationError(
                f"remote repository contains no files: {self.repo_id}@{self.revision}"
            )
        return MappingProxyType(files)

    def download(self, force: bool = False) -> Path:
        """Download the pinned snapshot and run non-strict validation."""

        snapshot = Path(
            snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                revision=self.revision,
                force_download=force,
            )
        )
        self.validate(snapshot)
        return snapshot.expanduser().resolve()

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve an explicit or cached snapshot, downloading only when absent."""

        if source is not None:
            self.validate(source, strict=strict)
            return source.expanduser().resolve()

        try:
            snapshot = Path(
                snapshot_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    revision=self.revision,
                    local_files_only=True,
                )
            )
        except LocalEntryNotFoundError:
            snapshot = self.download()

        self.validate(snapshot, strict=strict)
        return snapshot.expanduser().resolve()

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate snapshot presence, sizes, and optionally the exact content tree."""

        snapshot = source.expanduser().resolve()
        if not snapshot.is_dir():
            raise SourceValidationError(
                f"snapshot directory does not exist: {snapshot}"
            )

        # Complete the cheap preflight for every file before reading any large
        # object for strict hashing.
        for metadata in self.expected_files.values():
            path = snapshot / metadata.path
            if not path.is_file():
                raise SourceValidationError(f"missing snapshot file: {path}")
            actual_size = path.stat().st_size
            if actual_size != metadata.size:
                raise SourceValidationError(
                    f"snapshot size mismatch for {metadata.path}: "
                    f"{actual_size} != {metadata.size}"
                )

        if not strict:
            return

        self._validate_exact_tree(snapshot)
        for metadata in self.expected_files.values():
            path = snapshot / metadata.path
            if metadata.lfs_sha256 is not None:
                actual = file_sha256(path)
                expected = metadata.lfs_sha256
                algorithm = "SHA-256"
            else:
                actual = git_blob_sha1(path, metadata.size)
                expected = metadata.blob_id
                algorithm = "Git blob SHA-1"

            if actual != expected:
                raise SourceValidationError(
                    f"snapshot {algorithm} mismatch for {metadata.path}: "
                    f"{actual} != {expected}"
                )

    def _validate_exact_tree(self, snapshot: Path) -> None:
        """Reject files or symlinks absent from the pinned remote tree."""

        actual_files = {
            path.relative_to(snapshot).as_posix()
            for path in snapshot.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        expected_files = set(self.expected_files)
        unexpected = tuple(sorted(actual_files - expected_files))
        if unexpected:
            raise SourceValidationError(
                f"snapshot contains unexpected files: {unexpected}"
            )
