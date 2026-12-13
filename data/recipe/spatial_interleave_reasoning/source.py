"""Local JSONL source for spatial interleave reasoning records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import LocalJsonlInput, SourceInput
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.path import validate_path_segment


_DEFAULT_SOURCE_ID = "spatial_interleave_reasoning"
_DEFAULT_RECORDS_NAME = "records.jsonl"


@dataclass(frozen=True)
class SpatialInterleaveJsonlSource(Source):
    """A local JSONL manifest plus relative image payloads."""

    root: Path | None = None
    source_id: str = _DEFAULT_SOURCE_ID
    revision: str | None = None
    records_name: str = _DEFAULT_RECORDS_NAME

    def __post_init__(self) -> None:
        """Validate optional bound source identity."""

        validate_path_segment(self.source_id, "source_id")
        validate_path_segment(self.records_name, "records_name")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())

    @classmethod
    def from_path(cls, source: Path) -> SpatialInterleaveJsonlSource:
        """Bind a local source path and compute its content revision."""

        root, records_name = _normalize_source_path(source)
        revision = compute_source_revision(root, records_name)
        source_id = root.name or _DEFAULT_SOURCE_ID
        validate_path_segment(source_id, "source_id")
        return cls(
            root=root,
            source_id=source_id,
            revision=revision,
            records_name=records_name,
        )

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this live local source to one declarative source input."""

        if not isinstance(source_input, LocalJsonlInput):
            raise ValueError(
                "SpatialInterleaveJsonlSource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("local JSONL source revision has not been resolved")
        actual = {"source_id": self.source_id, "revision": self.revision}
        expected = {
            "source_id": source_input.source_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "local JSONL source does not match the declared source input: "
                f"actual={actual}, expected={expected}"
            )

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Validate and return the local source root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "--source is required for spatial_interleave_reasoning"
            )
        root, records_name, revision = _validated_identity(candidate)
        if self.root is not None and root != self.root:
            raise SourceValidationError("local JSONL source path changed after binding")
        if records_name != self.records_name:
            raise SourceValidationError("local JSONL records file changed after binding")
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError("local JSONL source revision changed after binding")
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate local source shape and optional bound identity."""

        root, records_name, revision = _validated_identity(source)
        if self.root is not None and root != self.root:
            raise SourceValidationError("local JSONL source path changed after binding")
        if records_name != self.records_name:
            raise SourceValidationError("local JSONL records file changed after binding")
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError("local JSONL source revision changed after binding")


def compute_source_revision(root: Path, records_name: str) -> str:
    """Compute a deterministic digest over JSONL bytes and referenced media."""

    records_path = root / records_name
    fields: list[bytes] = [b"spatial_interleave_jsonl/v1", records_name.encode()]
    try:
        records_bytes = records_path.read_bytes()
    except OSError as error:
        raise SourceValidationError(f"cannot read source records: {records_path}") from error
    fields.extend((b"records", records_bytes))

    for record_index, row in enumerate(_iter_jsonl(records_path), start=1):
        images = row.get("images")
        if not isinstance(images, list) or len(images) < 2:
            raise SourceValidationError(
                f"records.jsonl line {record_index} requires at least two images"
            )
        for image_index, image in enumerate(images):
            if not isinstance(image, dict):
                raise SourceValidationError(
                    f"records.jsonl line {record_index} images[{image_index}] must be an object"
                )
            path = _portable_media_path(image.get("path"))
            media_path = root.joinpath(*path.parts)
            if not media_path.is_file():
                raise SourceValidationError(f"missing image payload: {media_path}")
            fields.extend(
                (
                    f"image:{record_index}:{image_index}".encode(),
                    path.as_posix().encode(),
                    media_path.stat().st_size.to_bytes(8, "big"),
                    bytes.fromhex(file_sha256(media_path)),
                )
            )
    return framed_sha256(fields)


def _validated_identity(source: Path) -> tuple[Path, str, str]:
    """Return root, records filename, and computed revision for one source."""

    root, records_name = _normalize_source_path(source)
    return root, records_name, compute_source_revision(root, records_name)


def _normalize_source_path(source: Path) -> tuple[Path, str]:
    """Normalize a source directory or explicit JSONL file path."""

    path = source.expanduser()
    if path.is_file():
        root = path.parent.resolve()
        records_name = path.name
    else:
        root = path.resolve()
        records_name = _DEFAULT_RECORDS_NAME
    validate_path_segment(records_name, "records_name")
    records_path = root / records_name
    if not root.is_dir():
        raise SourceValidationError(f"source root does not exist: {root}")
    if not records_path.is_file():
        raise SourceValidationError(f"source records file does not exist: {records_path}")
    return root, records_name


def _iter_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    """Parse a JSONL file into validated object rows for source auditing."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise SourceValidationError(
                    f"invalid JSON on records.jsonl line {line_number}: {error}"
                ) from error
            if not isinstance(value, dict):
                raise SourceValidationError(
                    f"records.jsonl line {line_number} must be a JSON object"
                )
            rows.append(value)
    if not rows:
        raise SourceValidationError("records.jsonl must contain at least one record")
    return tuple(rows)


def _portable_media_path(value: object) -> PurePosixPath:
    """Validate one source-relative media path."""

    if not isinstance(value, str) or not value:
        raise SourceValidationError("image path must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise SourceValidationError(f"unsafe image path: {value}")
    return path
