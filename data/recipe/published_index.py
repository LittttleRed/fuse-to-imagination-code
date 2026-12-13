"""Validate content-bound, repository-published source selections."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Final

from data.pipeline.error import SourceValidationError


PUBLISHED_INDEX_FORMAT: Final[str] = "spatial_reasoning/published_selection/v1"


def published_manifest_file(dataset: str) -> str:
    """Return the source-root-relative path of one published manifest."""

    return f"processed/{dataset}.manifest.json"


def _json_bytes(value: object) -> bytes:
    """Encode a manifest in the release index's canonical JSON form."""

    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _relative_path(value: object, name: str) -> PurePosixPath:
    """Require a portable path contained within a dataset root."""

    if not isinstance(value, str) or not value:
        raise SourceValidationError(f"{name} must be a relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise SourceValidationError(f"{name} must be a safe relative path")
    return path


def _digest(path: Path) -> str:
    """Hash a file without buffering its full contents."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contract(value: object, name: str) -> tuple[PurePosixPath, int, str]:
    """Parse one published file size and digest contract."""

    if not isinstance(value, dict):
        raise SourceValidationError(f"{name} must be an object")
    path = _relative_path(value.get("path", value.get("file")), name)
    size = value.get("byte_size")
    digest = value.get("sha256")
    if type(size) is not int or size < 0:
        raise SourceValidationError(f"{name} has invalid byte_size")
    if not isinstance(digest, str) or len(digest) != 64:
        raise SourceValidationError(f"{name} has invalid sha256")
    try:
        bytes.fromhex(digest)
    except ValueError as error:
        raise SourceValidationError(f"{name} has invalid sha256") from error
    return path, size, digest


def _check_file(root: Path, value: object, name: str, *, digest: bool) -> None:
    """Validate one dataset-root-relative file against its release contract."""

    logical, size, expected = _contract(value, name)
    path = root.joinpath(*logical.parts)
    if not path.is_file() or path.stat().st_size != size:
        raise SourceValidationError(f"{name} is absent or has changed: {path}")
    if digest and _digest(path) != expected:
        raise SourceValidationError(f"{name} checksum changed: {path}")


def read_published_manifest(path: Path, dataset: str) -> dict[str, object]:
    """Validate one repository index manifest without requiring raw data."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError(f"invalid published manifest: {path}") from error
    if not isinstance(value, dict):
        raise SourceValidationError("published manifest must be an object")
    if value.get("format") != PUBLISHED_INDEX_FORMAT or value.get("dataset") != dataset:
        raise SourceValidationError(f"wrong published selection: {path}")
    revision = value.get("revision")
    unsigned = dict(value)
    unsigned.pop("revision", None)
    if revision != hashlib.sha256(_json_bytes(unsigned)).hexdigest():
        raise SourceValidationError(f"published manifest revision changed: {path}")
    index = value.get("index")
    if not isinstance(index, dict) or type(index.get("records")) is not int:
        raise SourceValidationError("published index contract is invalid")
    if index["records"] <= 0:
        raise SourceValidationError("published index must not be empty")
    return value


def validate_published_index_file(
    path: Path, manifest: dict[str, object], dataset: str
) -> None:
    """Check the installed index's filename, bytes, digest, and row count."""

    index = manifest["index"]
    assert isinstance(index, dict)
    if index.get("file") != f"processed/{dataset}.jsonl":
        raise SourceValidationError("published index path changed")
    logical, size, expected = _contract(index, "published index")
    if not path.is_file() or path.stat().st_size != size or _digest(path) != expected:
        raise SourceValidationError(f"published index bytes changed: {path}")
    with path.open("rb") as file:
        count = sum(1 for line in file if line.strip())
    if count != index["records"]:
        raise SourceValidationError("published index row count changed")
    if logical.as_posix() != f"processed/{dataset}.jsonl":
        raise SourceValidationError("published index path changed")


def validate_published_source(
    root: Path,
    manifest_file: str,
    dataset: str,
    *,
    strict: bool,
) -> tuple[str, str]:
    """Validate the installed selection and its downloaded source contracts."""

    if manifest_file != published_manifest_file(dataset):
        raise SourceValidationError("published manifest path changed")
    manifest = read_published_manifest(root / manifest_file, dataset)
    index_file = f"processed/{dataset}.jsonl"
    validate_published_index_file(root / index_file, manifest, dataset)
    for field in ("required_files", "media"):
        values = manifest.get(field)
        if not isinstance(values, list):
            raise SourceValidationError(f"published {field} must be a list")
        seen: set[PurePosixPath] = set()
        for number, contract in enumerate(values, start=1):
            logical, _, _ = _contract(contract, f"{field}[{number}]")
            if logical in seen:
                raise SourceValidationError(f"duplicate published {field}: {logical}")
            seen.add(logical)
            _check_file(root, contract, f"{field}[{number}]", digest=strict)
    return str(manifest["revision"]), index_file
