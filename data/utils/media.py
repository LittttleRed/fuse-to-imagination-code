"""Deterministic helpers for portable media metadata."""

from typing import Final


_MIME_TYPES_BY_EXTENSION: Final[dict[str, str]] = {
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


def mime_type_from_extension(extension: str) -> str | None:
    """Return the canonical MIME type for a supported lowercase extension."""

    return _MIME_TYPES_BY_EXTENSION.get(extension)
