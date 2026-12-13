"""Tests for portable JSON validation and canonical serialization."""

import math
from typing import Any, cast

import pytest

from data.utils.json import freeze_json, normalize_json


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_normalize_json_rejects_non_finite_numbers(value: float) -> None:
    """Reject numbers that portable strict JSON cannot represent."""

    with pytest.raises(ValueError, match="JSON numbers must be finite"):
        normalize_json({"value": value})


def test_freeze_json_copies_and_deeply_freezes_containers() -> None:
    """Detach immutable JSON metadata from every caller-owned container."""

    original = {"nested": {"values": [1, 2]}}
    frozen = cast(Any, freeze_json(original))
    original["nested"]["values"].append(3)

    assert normalize_json(frozen) == {"nested": {"values": [1, 2]}}
    assert frozen["nested"]["values"] == (1, 2)
    with pytest.raises(TypeError):
        frozen["nested"]["new"] = True
