"""Pinned selective-file sources for Hugging Face dataset repositories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import HfSnapshotInput, SourceInput
from data.utils.digest import file_sha256, validate_sha256_digest
from data.utils.json import canonical_json_text


_COMMIT_SHA_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class HfFileSpec:
    """One immutable file selected from a pinned Hugging Face revision."""

    path: str
    byte_size: int
    sha256: str

    def __post_init__(self) -> None:
        """Validate the portable path and immutable content identity."""

        portable = PurePosixPath(self.path)
        if (
            not self.path
            or portable.is_absolute()
            or ".." in portable.parts
            or not portable.name
            or "\\" in self.path
        ):
            raise ValueError(f"HF selected file path is unsafe: {self.path!r}")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ValueError("HF selected file byte_size must be non-negative")
        validate_sha256_digest(self.sha256, "HF selected file sha256")


@dataclass(frozen=True)
class HfFileSetSource(Source):
    """Resolve and validate selected files from one pinned HF dataset revision.

    Unlike :class:`HfSnapshotSource`, this source intentionally does not require
    every file in the upstream repository. It is suitable for an official
    preview or partition whose immutable selected files are known in advance.
    """

    repo_id: str
    revision: str
    files: tuple[HfFileSpec, ...]

    def __post_init__(self) -> None:
        """Require an immutable repository identity and unique selected files."""

        repo_parts = self.repo_id.split("/") if isinstance(self.repo_id, str) else ()
        if len(repo_parts) != 2 or any(not part for part in repo_parts):
            raise ValueError("repo_id must use the owner/repository form")
        if _COMMIT_SHA_PATTERN.fullmatch(self.revision) is None:
            raise ValueError(
                "revision must be an immutable 40-character lowercase commit SHA"
            )

        files = tuple(self.files)
        if not files:
            raise ValueError("HF selected file source must contain at least one file")
        paths = [file.path for file in files]
        if len(paths) != len(set(paths)):
            raise ValueError("HF selected file paths must be unique")
        object.__setattr__(self, "files", files)

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this selected source to one declarative HF snapshot input."""

        if not isinstance(source_input, HfSnapshotInput):
            raise ValueError(
                "HfFileSetSource requires HfSnapshotInput, got "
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

    def download(self, force: bool = False) -> Path:
        """Download only the selected files and validate their sizes."""

        snapshot = Path(
            snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                revision=self.revision,
                allow_patterns=[file.path for file in self.files],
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
        """Resolve an explicit root or the selected files in the HF cache."""

        if source is not None:
            self.validate(source, strict=strict)
            return source.expanduser().resolve()

        try:
            snapshot = Path(
                snapshot_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    revision=self.revision,
                    allow_patterns=[file.path for file in self.files],
                    local_files_only=True,
                )
            )
        except LocalEntryNotFoundError:
            snapshot = self.download()

        self.validate(snapshot, strict=strict)
        return snapshot.expanduser().resolve()

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate selected file presence, sizes, and optional SHA-256 hashes."""

        root = source.expanduser().resolve()
        if not root.is_dir():
            raise SourceValidationError(
                f"HF selected file source directory does not exist: {root}"
            )

        for expected in self.files:
            path = root / expected.path
            if not path.is_file():
                raise SourceValidationError(f"missing HF selected file: {path}")
            actual_size = path.stat().st_size
            if actual_size != expected.byte_size:
                raise SourceValidationError(
                    f"HF selected file size mismatch for {expected.path}: "
                    f"{actual_size} != {expected.byte_size}"
                )

        if not strict:
            return

        for expected in self.files:
            actual_sha256 = file_sha256(root / expected.path)
            if actual_sha256 != expected.sha256:
                raise SourceValidationError(
                    f"HF selected file SHA-256 mismatch for {expected.path}: "
                    f"{actual_sha256} != {expected.sha256}"
                )
