"""Dataclass field reflection and Arrow schema derivation helpers."""

from __future__ import annotations

import types
from dataclasses import MISSING, Field, fields, is_dataclass
from typing import Annotated, Literal, TypeAlias, Union, get_args, get_origin
from typing import get_type_hints

import pyarrow as pa


ArrowInt32: TypeAlias = Annotated[int, pa.int32()]
ArrowInt64: TypeAlias = Annotated[int, pa.int64()]


def dataclass_field_names(model: type[object]) -> frozenset[str]:
    """Return every field name declared by a dataclass."""

    return frozenset(field.name for field in _model_fields(model))


def required_dataclass_field_names(model: type[object]) -> frozenset[str]:
    """Return dataclass field names without a default or default factory."""

    return frozenset(
        field.name
        for field in _model_fields(model)
        if field.default is MISSING and field.default_factory is MISSING
    )


def dataclass_arrow_schema(model: type[object]) -> pa.Schema:
    """Derive an Arrow schema from one typed dataclass."""

    return pa.schema(_arrow_struct_fields(model))


def _model_fields(model: type[object]) -> tuple[Field[object], ...]:
    """Return ordered fields after validating a dataclass model type."""

    if not is_dataclass(model):
        raise TypeError(f"expected a dataclass type, got {model!r}")
    return fields(model)


def _arrow_struct_fields(model: type[object]) -> list[pa.Field]:
    """Derive ordered Arrow struct fields from a dataclass definition."""

    annotations = get_type_hints(model, include_extras=True)
    return [
        _arrow_field(field.name, annotations[field.name])
        for field in _model_fields(model)
    ]


def _arrow_field(name: str, annotation: object) -> pa.Field:
    """Convert one annotated dataclass field into an Arrow field."""

    value_type, nullable = _unwrap_optional(annotation)
    return pa.field(name, _arrow_type(value_type), nullable=nullable)


def _unwrap_optional(annotation: object) -> tuple[object, bool]:
    """Remove a single None branch and return its Arrow nullability."""

    if get_origin(annotation) not in {types.UnionType, Union}:
        return annotation, False
    members = get_args(annotation)
    non_null_members = tuple(member for member in members if member is not type(None))
    if len(non_null_members) != 1 or len(non_null_members) == len(members):
        raise TypeError(f"unsupported Arrow union annotation: {annotation!r}")
    return non_null_members[0], True


def _arrow_type(annotation: object) -> pa.DataType:
    """Map a supported Python annotation to its Arrow physical type."""

    origin = get_origin(annotation)
    if origin is Annotated:
        base_type, *metadata = get_args(annotation)
        if base_type is not int or len(metadata) != 1:
            raise TypeError(f"invalid Arrow physical annotation: {annotation!r}")
        arrow_type = metadata[0]
        if not isinstance(arrow_type, pa.DataType):
            raise TypeError(
                f"Arrow annotation metadata must be a data type: {arrow_type!r}"
            )
        return arrow_type
    if annotation is str:
        return pa.string()
    if annotation is bool:
        return pa.bool_()
    if annotation is float:
        return pa.float64()
    if annotation is bytes:
        return pa.binary()
    if annotation is int:
        raise TypeError("integer fields must use ArrowInt32 or ArrowInt64")
    if origin is Literal:
        literal_values = get_args(annotation)
        if literal_values and all(isinstance(value, str) for value in literal_values):
            return pa.string()
        raise TypeError(f"only string Literal fields are supported: {annotation!r}")
    if origin is tuple:
        item_type, variadic = get_args(annotation)
        if variadic is not Ellipsis:
            raise TypeError(f"only variadic tuples are supported: {annotation!r}")
        return pa.list_(_arrow_type(item_type))
    if isinstance(annotation, type) and is_dataclass(annotation):
        return pa.struct(_arrow_struct_fields(annotation))
    raise TypeError(f"unsupported Arrow annotation: {annotation!r}")
