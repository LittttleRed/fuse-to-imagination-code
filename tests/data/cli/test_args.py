"""Argument parsing contracts for the unified recipe pipeline command line."""

from __future__ import annotations

import argparse
from collections.abc import Mapping

import pytest

import data.cli.args as cli_args
from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.recipe import human_edit


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4G", 4 * 1024**3),
        ("4096M", 4 * 1024**3),
        ("4194304K", 4 * 1024**3),
        ("4294967296", 4 * 1024**3),
        ("4g", 4 * 1024**3),
    ],
)
def test_parse_target_bytes(value: str, expected: int) -> None:
    """Parse equivalent byte sizes with supported binary suffixes."""

    assert cli_args.parse_target_bytes(value) == expected


@pytest.mark.parametrize("value", ["0", "-1", "0G", "1.5G", "4GB", "value"])
def test_reject_invalid_target_bytes(value: str) -> None:
    """Reject non-positive, fractional, and unknown byte-size forms."""

    with pytest.raises(argparse.ArgumentTypeError):
        cli_args.parse_target_bytes(value)


def test_parser_groups_each_transform_with_its_optional_config() -> None:
    """Preserve ordered transform occurrences without cross-claiming configs."""

    arguments = cli_args.create_parser().parse_args(
        [
            "--recipe",
            "human_edit",
            "--transform",
            "sample",
            '{"count":1000,"seed":42}',
            "--transform",
            "normalize",
        ]
    )

    assert arguments.transforms == [
        ["sample", '{"count":1000,"seed":42}'],
        ["normalize"],
    ]
    assert arguments.artifact_retention == "full"


def test_parser_accepts_explicit_artifact_retention() -> None:
    """Expose the runtime-only artifact policy independently of transforms."""

    arguments = cli_args.create_parser().parse_args(
        [
            "--recipe",
            "human_edit",
            "--artifact-retention",
            "sampled",
        ]
    )

    assert arguments.artifact_retention == "sampled"


def test_parser_accepts_explicit_forced_resume() -> None:
    """Expose implementation-independent recovery as an explicit CLI switch."""

    arguments = cli_args.create_parser().parse_args(
        [
            "--recipe",
            "human_edit",
            "--force-resume",
        ]
    )

    assert arguments.force_resume is True


def test_parser_accepts_independent_max_in_flight() -> None:
    """Allow rolling record concurrency to exceed source decode batch size."""

    arguments = cli_args.create_parser().parse_args(
        [
            "--recipe",
            "human_edit",
            "--batch-size",
            "8",
            "--max-in-flight",
            "12",
        ]
    )

    assert arguments.batch_size == 8
    assert arguments.max_in_flight == 12


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_parser_rejects_invalid_max_in_flight(value: str) -> None:
    """Reject non-positive and non-numeric rolling concurrency limits."""

    with pytest.raises(SystemExit):
        cli_args.create_parser().parse_args(
            [
                "--recipe",
                "human_edit",
                "--max-in-flight",
                value,
            ]
        )


def test_resolve_transforms_passes_normalized_occurrence_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind each JSON object to its own ordered recipe factory invocation."""

    calls: list[tuple[str, Mapping[str, object]]] = []

    class ConfiguredIdentityTransform:
        """Minimal configured transform used to inspect CLI resolution."""

        def __init__(self, name: str, config: Mapping[str, object]) -> None:
            """Retain the transform name and normalized test configuration."""

            self.name = name
            self.config = config

        async def apply(
            self,
            records: tuple[ProcessedRecord, ...],
        ) -> tuple[ProcessedRecord, ...]:
            """Return canonical records unchanged."""

            return records

        def build_config(self) -> Mapping[str, object]:
            """Return the configured transform identity."""

            return {"name": self.name, **self.config}

    def resolve_transform(
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Capture one occurrence and return a configured transform."""

        calls.append((name, config))
        return ConfiguredIdentityTransform(name, config)

    monkeypatch.setattr(human_edit, "resolve_transform", resolve_transform)
    transforms = cli_args.resolve_transforms(
        human_edit,
        (
            ("sample", '{"seed":42,"nested":{"enabled":true}}'),
            ("normalize",),
        ),
        cli_args.create_parser(),
    )

    assert calls == [
        ("sample", {"seed": 42, "nested": {"enabled": True}}),
        ("normalize", {}),
    ]
    assert [transform.build_config() for transform in transforms] == [
        {"name": "sample", "seed": 42, "nested": {"enabled": True}},
        {"name": "normalize"},
    ]


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (("sample", "{}", "extra"), "accepts NAME and optional CONFIG_JSON"),
        (("sample", "{"), "invalid JSON config"),
        (("sample", "[]"), "config must be a JSON object"),
        (("sample", '{"ratio":NaN}'), "JSON numbers must be finite"),
    ],
)
def test_rejects_invalid_transform_occurrences(
    declaration: tuple[str, ...],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject malformed arity and non-portable transform configurations."""

    with pytest.raises(SystemExit):
        cli_args.resolve_transforms(
            human_edit,
            (declaration,),
            cli_args.create_parser(),
        )

    assert message in capsys.readouterr().err
