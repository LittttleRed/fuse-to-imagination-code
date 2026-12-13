"""Primitive type validation for serialized WDS contract values."""

from __future__ import annotations


def require_string(value: object, name: str) -> str:
    """Return one string wire value without coercing another JSON type."""

    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def require_integer(value: object, name: str) -> int:
    """Return one integer wire value without accepting booleans or strings."""

    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value
