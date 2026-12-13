"""Tests for portable path segment validation."""

import pytest

from data.utils.path import validate_path_segment


@pytest.mark.parametrize("value", ["", ".", "..", "nested/id", "nested\\id"])
def test_rejects_non_canonical_path_segments(value: str) -> None:
    """Reject empty, traversal, and nested path segment values."""

    with pytest.raises(ValueError, match="canonical path segment"):
        validate_path_segment(value, "identity")


@pytest.mark.parametrize("value", ["default", "train", "000001", "中文"])
def test_accepts_portable_single_path_segments(value: str) -> None:
    """Accept non-empty path segments without separators."""

    validate_path_segment(value, "identity")
