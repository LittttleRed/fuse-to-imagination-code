"""Contract tests for dataclass field reflection and Arrow schema derivation."""

from dataclasses import dataclass

import pytest

from data.utils.schema.dataclass import (
    dataclass_arrow_schema,
    dataclass_field_names,
    required_dataclass_field_names,
)


@dataclass(frozen=True)
class _ExampleSchema:
    """Test model with required and defaulted fields."""

    required: str
    optional: str = "default"


def test_derives_all_and_required_dataclass_field_names() -> None:
    """Distinguish complete wire keys from required dataclass inputs."""

    assert dataclass_field_names(_ExampleSchema) == {"required", "optional"}
    assert required_dataclass_field_names(_ExampleSchema) == {"required"}


def test_schema_derivation_rejects_ambiguous_integer_widths() -> None:
    """Require persisted integer fields to select an explicit Arrow width."""

    @dataclass(frozen=True)
    class AmbiguousInteger:
        """Test model with an intentionally ambiguous integer annotation."""

        value: int

    with pytest.raises(TypeError, match="ArrowInt32 or ArrowInt64"):
        dataclass_arrow_schema(AmbiguousInteger)
