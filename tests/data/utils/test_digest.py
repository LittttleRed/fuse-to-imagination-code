"""Content-digest validation contracts."""

import pytest

from data.utils.digest import (
    framed_sha256,
    is_sha256_digest,
    validate_sha256_digest,
)


def test_accepts_lowercase_sha256_digest() -> None:
    """Recognize and validate one canonical SHA-256 hexadecimal digest."""

    digest = "0123456789abcdef" * 4

    assert is_sha256_digest(digest)
    assert validate_sha256_digest(digest, "test digest") is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        "",
        "0" * 63,
        "0" * 65,
        "G" * 64,
        "A" * 64,
    ],
)
def test_rejects_noncanonical_sha256_digest(value: object) -> None:
    """Reject non-string, wrong-length, uppercase, and non-hex values."""

    assert not is_sha256_digest(value)
    with pytest.raises(
        ValueError,
        match="test digest must be a 64-character lowercase SHA-256 digest",
    ):
        validate_sha256_digest(value, "test digest")


def test_framed_sha256_preserves_field_boundaries() -> None:
    """Distinguish byte fields that have the same naive concatenation."""

    separated = framed_sha256((b"ab", b"c"))
    regrouped = framed_sha256((b"a", b"bc"))

    assert is_sha256_digest(separated)
    assert separated == framed_sha256((b"ab", b"c"))
    assert separated != regrouped
