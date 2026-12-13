"""Argument definitions and transform declaration parsing for the data CLI."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from data.pipeline import Transform
from data.pipeline.artifact_retention import ARTIFACT_RETENTION_MODES
from data.recipe.contract import Recipe
from data.recipe.registry import recipe_names
from data.utils.json import normalize_json


_DEFAULT_BATCH_SIZE: Final[int] = 8
_DEFAULT_TARGET_BYTES: Final[int] = 4 * 1024**3
_BYTE_SIZE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<amount>[0-9]+)(?P<unit>[KMGT]?)",
    re.IGNORECASE,
)
_BYTE_MULTIPLIERS: Final[dict[str, int]] = {
    "": 1,
    "K": 1024,
    "M": 1024**2,
    "G": 1024**3,
    "T": 1024**4,
}


def parse_target_bytes(value: str) -> int:
    """Parse a positive byte count with an optional binary size suffix."""

    match = _BYTE_SIZE_PATTERN.fullmatch(value.strip())
    if match is None:
        raise argparse.ArgumentTypeError(
            "target bytes must be a positive integer with optional K, M, G, or T"
        )
    amount = int(match.group("amount"))
    if amount <= 0:
        raise argparse.ArgumentTypeError("target bytes must be positive")
    return amount * _BYTE_MULTIPLIERS[match.group("unit").upper()]


def positive_int(value: str) -> int:
    """Parse one positive decimal integer for an argparse option."""

    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def create_parser() -> argparse.ArgumentParser:
    """Create the unified recipe pipeline argument parser."""

    parser = argparse.ArgumentParser(
        prog="python -m data.cli",
        description="Resolve, validate, and transform reproducible datasets.",
    )
    parser.add_argument(
        "--recipe",
        choices=recipe_names(),
        required=True,
        help="Registered dataset recipe.",
    )
    parser.add_argument(
        "--transform",
        action="append",
        nargs="+",
        dest="transforms",
        metavar="VALUE",
        help=(
            "Ordered recipe transform as NAME [CONFIG_JSON]; repeat to compose "
            "multiple transforms."
        ),
    )
    parser.add_argument(
        "--source",
        type=Path,
        help=(
            "Explicit local HF snapshot or Project WDS root; otherwise resolve "
            "the recipe default."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Final local Project WDS dataset root; WDS transforms default to "
            "a source sibling when omitted."
        ),
    )
    parser.add_argument(
        "--target-bytes",
        type=parse_target_bytes,
        default=_DEFAULT_TARGET_BYTES,
        help="Target TAR size in bytes or binary K/M/G/T units (default: 4G).",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=_DEFAULT_BATCH_SIZE,
        help=(
            "Maximum source records decoded per batch and, for explicitly "
            "record-independent transforms, kept concurrently in flight "
            "(default: 8)."
        ),
    )
    parser.add_argument(
        "--max-in-flight",
        type=positive_int,
        help=(
            "Maximum complete record chains kept active for record-independent "
            "transforms; defaults to --batch-size. This is an execution setting "
            "and does not change WDS identity."
        ),
    )
    parser.add_argument(
        "--artifact-retention",
        choices=ARTIFACT_RETENTION_MODES,
        default="full",
        help=(
            "Post-publication side-artifact retention; raw recomputable VGGT "
            "bundles are transient for terminal chains in every mode "
            "(default: full)."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Run strict validation before any selected transforms.",
    )
    parser.add_argument(
        "--force-build-from-scratch",
        action="store_true",
        help=(
            "Replace the exact validated output and matching incomplete state, "
            "then rebuild from source."
        ),
    )
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help=(
            "Explicitly resume one existing build while ignoring code and transform "
            "implementation metadata; source, output format, shard target, and "
            "ordered transform names must still match."
        ),
    )
    return parser


def resolve_transforms(
    recipe: Recipe,
    declarations: Sequence[Sequence[str]],
    parser: argparse.ArgumentParser,
) -> tuple[Transform, ...]:
    """Resolve ordered transform occurrences and their optional JSON configs."""

    transforms: list[Transform] = []
    try:
        resolve_transform = recipe.resolve_transform
        create_resolver = getattr(recipe, "create_transform_resolver", None)
        if create_resolver is not None:
            if not callable(create_resolver):
                raise TypeError("recipe.create_transform_resolver must be callable")
            resolver = create_resolver()
            resolve_transform = getattr(resolver, "resolve_transform", None)
            if not callable(resolve_transform):
                raise TypeError(
                    "recipe transform resolver must expose resolve_transform"
                )
        for declaration in declarations:
            if len(declaration) not in {1, 2}:
                parser.error("--transform accepts NAME and optional CONFIG_JSON")

            name = declaration[0]
            config: dict[str, object] = {}
            if len(declaration) == 2:
                try:
                    parsed = normalize_json(json.loads(declaration[1]))
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    parser.error(f"invalid JSON config for transform {name!r}: {error}")
                if not isinstance(parsed, dict):
                    parser.error(f"transform {name!r} config must be a JSON object")
                config = parsed

            transforms.append(resolve_transform(name, config))
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    return tuple(transforms)
