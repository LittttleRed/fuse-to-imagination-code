"""Atomic source-record checkpoints for resumable WDS transforms."""

from __future__ import annotations

import json
import shutil
from pathlib import Path, PurePosixPath
from typing import cast

from data.pipeline.builder.self_contained.recovery import (
    recovery_path_kind,
    require_recovery_directory,
    require_recovery_file,
)
from data.pipeline.error import WDSBuildError
from data.pipeline.record import (
    MediaInput,
    MediaRole,
    ProcessedRecord,
    RecordItem,
)
from data.utils.digest import file_sha256
from data.utils.fs import (
    copy_payload,
    fsync_directory,
    write_bytes,
)
from data.utils.json import canonical_json_bytes, normalize_json


def record_checkpoint_path(
    records_root: Path,
    ordinal: int,
) -> Path:
    """Return the canonical atomic-record directory for one source input."""

    if ordinal < 0:
        raise WDSBuildError("source record ordinal must not be negative")
    return records_root / f"{ordinal:012d}.record"


def write_record_checkpoint(
    path: Path,
    *,
    build_id: str,
    ordinal: int,
    record: ProcessedRecord,
) -> ProcessedRecord:
    """Atomically freeze and return one checkpoint-backed record."""

    if recovery_path_kind(path, context="record checkpoint") != "missing":
        raise WDSBuildError(f"record checkpoint already exists: {path}")
    temporary = path.with_name(f".{path.name}.tmp")
    temporary_kind = recovery_path_kind(
        temporary,
        context="temporary record checkpoint",
    )
    if temporary_kind == "directory":
        shutil.rmtree(temporary)
    elif temporary_kind != "missing":
        raise WDSBuildError(
            f"temporary record checkpoint must be a real directory: {temporary}"
        )
    media_root = temporary / "media"
    media_root.mkdir(parents=True)

    try:
        media_values: list[dict[str, object]] = []
        for media_index, media in enumerate(record.media):
            member = f"media/{media_index:03d}.{media.extension}"
            target = temporary / member
            sha256, byte_size = copy_payload(media.payload, target)
            media_values.append(
                {
                    "media_id": media.media_id,
                    "extension": media.extension,
                    "mime_type": media.mime_type,
                    "member": member,
                    "sha256": sha256,
                    "byte_size": byte_size,
                    "width": media.width,
                    "height": media.height,
                }
            )

        output = {
            "subset": record.subset,
            "split": record.split,
            "id": record.id,
            "media": media_values,
            "items": [item.to_dict() for item in record.items],
            "metadata": normalize_json(record.metadata),
        }
        value = {
            "format": "wds-record-checkpoint/v3",
            "build_id": build_id,
            "ordinal": ordinal,
            "output": output,
        }
        write_bytes(temporary / "record.json", canonical_json_bytes(value))
        fsync_directory(media_root)
        fsync_directory(temporary)
        temporary.rename(path)
        fsync_directory(path.parent)
        return _parse_output(path, output, verify_payload=False)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def read_record_checkpoint(
    path: Path,
    *,
    build_id: str,
    ordinal: int,
    verify_payload: bool = True,
) -> ProcessedRecord:
    """Read one frozen record, optionally auditing payload bytes."""

    try:
        require_recovery_directory(path, context="record checkpoint")
        record_path = path / "record.json"
        require_recovery_file(record_path, context="record checkpoint metadata")
        require_recovery_directory(
            path / "media",
            context="record checkpoint media directory",
        )
        value = _object(json.loads(record_path.read_text(encoding="utf-8")))
        expected_keys = {
            "format",
            "build_id",
            "ordinal",
            "output",
        }
        if set(value) != expected_keys:
            raise ValueError("checkpoint has unexpected or missing fields")
        if value["format"] != "wds-record-checkpoint/v3":
            raise ValueError("unsupported checkpoint format")
        if value["build_id"] != build_id:
            raise ValueError("checkpoint build identity mismatch")

        if _integer(value["ordinal"]) != ordinal:
            raise ValueError("checkpoint source identity mismatch")
        return _parse_output(
            path,
            value["output"],
            verify_payload=verify_payload,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise WDSBuildError(f"invalid record checkpoint: {path}") from error


def _parse_output(
    root: Path,
    value: object,
    *,
    verify_payload: bool,
) -> ProcessedRecord:
    """Parse one complete transform output from a record checkpoint."""

    output = _object(value)
    return ProcessedRecord(
        subset=_string(output["subset"]),
        split=_string(output["split"]),
        id=_string(output["id"]),
        media=tuple(
            _parse_media(root, item, verify_payload=verify_payload)
            for item in _list(output["media"])
        ),
        items=tuple(_parse_item(item) for item in _list(output["items"])),
        metadata=_object(output["metadata"]),
    )


def _parse_media(
    root: Path,
    value: object,
    *,
    verify_payload: bool,
) -> MediaInput:
    """Parse one frozen media payload, optionally auditing its bytes."""

    media = _object(value)
    member = PurePosixPath(_string(media["member"]))
    if (
        member.is_absolute()
        or len(member.parts) != 2
        or member.parts[0] != "media"
        or member.parts[1] in {"", ".", ".."}
    ):
        raise ValueError("checkpoint media path is unsafe")
    payload = root.joinpath(*member.parts)
    require_recovery_file(payload, context="record checkpoint media payload")

    byte_size = _integer(media["byte_size"])
    if payload.stat().st_size != byte_size:
        raise ValueError(f"checkpoint media size mismatch: {payload}")
    if verify_payload and file_sha256(payload) != _string(media["sha256"]):
        raise ValueError(f"checkpoint media SHA-256 mismatch: {payload}")

    return MediaInput(
        media_id=_string(media["media_id"]),
        extension=_string(media["extension"]),
        mime_type=_string(media["mime_type"]),
        payload=payload,
        width=_optional_integer(media["width"]),
        height=_optional_integer(media["height"]),
    )


def _parse_item(value: object) -> RecordItem:
    """Restore one logical item through its owning contract."""

    item = _object(value)
    return RecordItem(
        type=_string(item["type"]),
        role=_string(item["role"]),
        text=_optional_string(item.get("text")),
        media_id=_optional_string(item.get("media_id")),
        media_role=cast(MediaRole | None, _optional_string(item.get("media_role"))),
    )


def _object(value: object) -> dict[str, object]:
    """Require one JSON object without duplicating field-level semantics."""

    if not isinstance(value, dict):
        raise TypeError("checkpoint value must be an object")
    return value


def _list(value: object) -> list[object]:
    """Require one JSON list."""

    if not isinstance(value, list):
        raise TypeError("checkpoint value must be a list")
    return value


def _string(value: object) -> str:
    """Require one JSON string."""

    if not isinstance(value, str):
        raise TypeError("checkpoint value must be a string")
    return value


def _optional_string(value: object) -> str | None:
    """Require one nullable JSON string."""

    if value is None:
        return None
    return _string(value)


def _integer(value: object) -> int:
    """Require one JSON integer without accepting booleans."""

    if type(value) is not int:
        raise TypeError("checkpoint value must be an integer")
    return value


def _optional_integer(value: object) -> int | None:
    """Require one nullable JSON integer."""

    if value is None:
        return None
    return _integer(value)
