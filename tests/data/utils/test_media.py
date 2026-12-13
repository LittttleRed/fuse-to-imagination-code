"""Tests for deterministic portable media metadata helpers."""

import pytest

from data.utils.media import mime_type_from_extension


@pytest.mark.parametrize(
    ("extension", "expected"),
    [
        ("jpeg", "image/jpeg"),
        ("jpg", "image/jpeg"),
        ("png", "image/png"),
        ("webp", "image/webp"),
    ],
)
def test_mime_type_from_extension(extension: str, expected: str) -> None:
    """Map every supported extension to its canonical MIME type."""

    assert mime_type_from_extension(extension) == expected


def test_mime_type_from_extension_rejects_unknown_or_noncanonical_values() -> None:
    """Leave unsupported and noncanonical extensions unresolved."""

    assert mime_type_from_extension("gif") is None
    assert mime_type_from_extension(".png") is None
    assert mime_type_from_extension("PNG") is None
