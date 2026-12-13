"""Validation and canonical serialization for portable JSON values."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType


def normalize_json(value: object) -> object:
    """Recursively validate and copy a value into portable JSON containers."""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON numbers must be finite")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            normalized[key] = normalize_json(item)
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray | str):
        return [normalize_json(item) for item in value]
    if isinstance(value, Path):
        raise TypeError("filesystem paths must not enter portable JSON metadata")
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")


def freeze_json(value: object) -> object:
    """Return a normalized JSON value with deeply immutable containers."""

    return _freeze_normalized_json(normalize_json(value))


def _freeze_normalized_json(value: object) -> object:
    """Deeply freeze one value already copied into JSON-compatible containers."""

    if isinstance(value, dict):
        return MappingProxyType(
            {key: _freeze_normalized_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_normalized_json(item) for item in value)
    return value


def canonical_json_bytes(value: object, *, trailing_newline: bool = True) -> bytes:
    """Serialize a portable value as deterministic UTF-8 JSON bytes."""

    normalized = normalize_json(value)
    text = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if trailing_newline:
        text += "\n"
    return text.encode("utf-8")


def canonical_json_text(value: object) -> str:
    """Serialize a portable value as deterministic JSON text without a newline."""

    return canonical_json_bytes(value, trailing_newline=False).decode("utf-8")
