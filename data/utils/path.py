"""Validation helpers for portable path components."""


def validate_path_segment(value: str, name: str) -> None:
    """Require a non-empty value that occupies exactly one path segment."""

    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{name} must be a non-empty canonical path segment")
