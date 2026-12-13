#!/usr/bin/env python3
"""Build an immutable source manifest for a prepared local CA-VQA subset."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE: Final[Path] = PROJECT_ROOT / "data/.cache/data/CA-VQA"
MANIFEST_RELATIVE: Final[Path] = Path("processed/CA_VQA_source.manifest.json")
FORMAT: Final[str] = "ca_vqa/local_selected_source/v1"


def _parser() -> argparse.ArgumentParser:
    """Create the source-manifest command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    return parser


def _file_sha256(path: Path) -> str:
    """Hash one file in bounded chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contract(path: Path, root: Path) -> dict[str, object]:
    """Return one source-relative immutable file contract."""

    return {
        "byte_size": path.stat().st_size,
        "file": path.relative_to(root).as_posix(),
        "sha256": _file_sha256(path),
    }


def _portable_path(value: object, name: str) -> PurePosixPath:
    """Require one safe source-relative path."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError(f"unsafe {name}: {value}")
    return path


def _rows(path: Path) -> tuple[dict[str, object], ...]:
    """Read and validate the prepared record index."""

    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} must be a JSON object")
            sample_id = value.get("id")
            images = value.get("images")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
                raise ValueError(f"{path}:{line_number} has an invalid id")
            if not isinstance(images, Sequence) or isinstance(images, str | bytes):
                raise TypeError(f"{path}:{line_number} images must be an array")
            if len(images) != value.get("image_count") or not 2 <= len(images) <= 5:
                raise ValueError(f"{path}:{line_number} image_count is invalid")
            for image in images:
                _portable_path(image, f"{path}:{line_number} image")
            seen_ids.add(sample_id)
            rows.append(value)
    if not rows:
        raise ValueError("CA-VQA records.jsonl must not be empty")
    return tuple(rows)


def _json_bytes(value: object) -> bytes:
    """Serialize deterministic UTF-8 JSON bytes."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    """Atomically publish one generated manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_manifest(root: Path) -> dict[str, object]:
    """Build a content-bound manifest for records and consumed RGB frames."""

    source_root = root.expanduser().resolve()
    records_path = source_root / "records.jsonl"
    state_path = source_root / "sampling-state.json"
    if not records_path.is_file() or not state_path.is_file():
        raise FileNotFoundError("CA-VQA requires records.jsonl and sampling-state.json")
    rows = _rows(records_path)
    image_paths = sorted(
        {
            _portable_path(image, "image path").as_posix()
            for row in rows
            for image in row["images"]
        }
    )
    media: list[dict[str, object]] = []
    for index, relative in enumerate(image_paths, start=1):
        path = source_root.joinpath(*PurePosixPath(relative).parts)
        if not path.is_file():
            raise FileNotFoundError(f"missing CA-VQA image: {path}")
        contract = _contract(path, source_root)
        contract["path"] = contract.pop("file")
        media.append(contract)
        if index % 5000 == 0:
            print(f"hashed {index:,}/{len(image_paths):,} images", flush=True)
    manifest: dict[str, object] = {
        "counts": {
            "records": len(rows),
            "unique_images": len(image_paths),
            "visual_groups": len({str(row["visual_group_id"]) for row in rows}),
        },
        "format": FORMAT,
        "media": media,
        "records": _contract(records_path, source_root),
        "sampling_state": _contract(state_path, source_root),
    }
    manifest["revision"] = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    return manifest


def main() -> None:
    """Build and publish the prepared CA-VQA source manifest."""

    arguments = _parser().parse_args()
    root = arguments.source.expanduser().resolve()
    manifest = build_manifest(root)
    destination = root / MANIFEST_RELATIVE
    _atomic_write(destination, _json_bytes(manifest))
    counts = manifest["counts"]
    assert isinstance(counts, Mapping)
    print(
        f"wrote {destination}: records={counts['records']:,}, "
        f"unique_images={counts['unique_images']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
