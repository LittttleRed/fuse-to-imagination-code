"""Contract tests for the unified recipe pipeline command line."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

import data.cli.entrypoint as data_cli
from data.pipeline import Transform
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import SourceReader
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.pipeline.source.wds import WDSSource, WDSReader
from data.recipe import human_edit
from data.wds.spec import WDSBuildSpec


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    ("explicit_source", "strict"),
    [(False, False), (True, True)],
)
def test_cli_without_transforms_resolves_and_validates_default_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    explicit_source: bool,
    strict: bool,
) -> None:
    """Resolve the default recipe source without reading or publishing data."""

    provided_source = tmp_path / "provided" if explicit_source else None
    resolved_source = tmp_path / "resolved"
    calls: list[tuple[str, str, Path | None, bool]] = []

    def resolve(
        source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Capture recipe source resolution without accessing Hub state."""

        calls.append((source.repo_id, source.revision, path, strict))
        return resolved_source

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve)
    arguments = ["--recipe", "human_edit"]
    if provided_source is not None:
        arguments.extend(("--source", str(provided_source)))
    if strict:
        arguments.append("--strict")

    assert data_cli.main(arguments) == 0
    assert calls == [
        (
            "BryanW/HumanEdit",
            "dbc60b9ba3c17adf59e1effd8a9d92bdf2f14041",
            provided_source,
            strict,
        )
    ]
    assert json.loads(capsys.readouterr().out) == {
        "recipe": "human_edit",
        "source": str(resolved_source),
        "strict": strict,
    }


def test_cli_builds_canonical_recipe_output_without_transforms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bind recipe I/O and a CLI-selected builder for the base publication."""

    output = tmp_path / "output"
    source = tmp_path / "source"
    published_root = output
    calls: list[object] = []

    class Pipeline:
        """Capture pipeline construction and run arguments."""

        def __init__(
            self,
            reader: SourceReader[ProcessedRecord],
            *,
            transforms: tuple[Transform, ...],
            builder: SelfContainedWDSBuilder | None,
            max_in_flight: int | None,
        ) -> None:
            """Record recipe reader, ordered transforms, and terminal builder."""

            assert max_in_flight is None
            calls.append(
                (
                    "pipeline",
                    reader.source,
                    reader.batch_size,
                    tuple(transform.name for transform in transforms),
                    builder,
                )
            )

        def run(
            self,
            *,
            source: Path | None = None,
            strict: bool = False,
            output: Path | None = None,
            spec: WDSBuildSpec | None = None,
            force_build_from_scratch: bool = False,
            force_resume: bool = False,
        ) -> PublishedDataset:
            """Capture normalized run options and return a publication."""

            assert spec is not None
            calls.append(
                (
                    "run",
                    source,
                    strict,
                    output,
                    spec.target_bytes,
                    spec.build_dict().get("transforms", []),
                    force_build_from_scratch,
                    force_resume,
                )
            )
            return PublishedDataset("human_edit", "a" * 64, published_root)

    monkeypatch.setattr(data_cli, "DatasetPipeline", Pipeline)
    monkeypatch.setattr(data_cli, "git_revision", lambda path: _CODE_REVISION)

    result = data_cli.main(
        [
            "--recipe",
            "human_edit",
            "--output",
            str(output),
            "--source",
            str(source),
            "--target-bytes",
            "4096M",
            "--batch-size",
            "16",
            "--strict",
            "--force-build-from-scratch",
        ]
    )

    assert result == 0
    assert not output.exists()
    assert calls[0][0] == "pipeline"
    assert isinstance(calls[0][1], HfSnapshotSource)
    assert calls[0][2:4] == (16, ())
    assert isinstance(calls[0][4], SelfContainedWDSBuilder)
    assert calls[1] == (
        "run",
        source,
        True,
        output,
        4 * 1024**3,
        [],
        True,
        False,
    )
    assert json.loads(capsys.readouterr().out) == {
        "dataset_id": "human_edit",
        "revision": "a" * 64,
        "root": str(published_root),
    }


@pytest.mark.parametrize("explicit_output", [False, True])
def test_cli_auto_detects_wds_source_and_selects_transform_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    self_contained_dataset: PublishedDataset,
    explicit_output: bool,
) -> None:
    """Derive a WDS sibling unless an explicit final output overrides it."""

    class IdentityTransform:
        """Minimal configured transform for WDS input selection."""

        name = "identity"

        async def apply(
            self,
            records: tuple[ProcessedRecord, ...],
        ) -> tuple[ProcessedRecord, ...]:
            """Return canonical records unchanged."""

            return records

        def build_config(self) -> Mapping[str, object]:
            """Return deterministic transform identity."""

            return {"name": self.name}

    calls: list[object] = []

    class Pipeline:
        """Capture WDS source and final output selection."""

        def __init__(
            self,
            reader: SourceReader[ProcessedRecord],
            *,
            transforms: tuple[Transform, ...],
            builder: SelfContainedWDSBuilder | None,
            max_in_flight: int | None,
        ) -> None:
            """Record the selected reader and transform chain."""

            assert max_in_flight is None
            calls.append((reader, transforms, builder))

        def run(
            self,
            *,
            source: Path | None = None,
            strict: bool = False,
            output: Path | None = None,
            spec: WDSBuildSpec | None = None,
            force_build_from_scratch: bool = False,
            force_resume: bool = False,
        ) -> PublishedDataset:
            """Return the selected final root without materializing test data."""

            assert output is not None
            assert spec is not None
            calls.append((source, output, spec))
            return PublishedDataset(spec.dataset_id, "a" * 64, output)

    monkeypatch.setattr(
        human_edit,
        "resolve_transform",
        lambda name, config: IdentityTransform(),
    )
    monkeypatch.setattr(data_cli, "DatasetPipeline", Pipeline)
    monkeypatch.setattr(data_cli, "git_revision", lambda path: _CODE_REVISION)
    override = tmp_path / "custom-output"
    arguments = [
        "--recipe",
        "human_edit",
        "--source",
        str(self_contained_dataset.root),
        "--transform",
        "identity",
    ]
    if explicit_output:
        arguments.extend(("--output", str(override)))

    assert data_cli.main(arguments) == 0

    reader, transforms, builder = calls[0]
    assert isinstance(reader, WDSReader)
    assert isinstance(reader.source, WDSSource)
    assert tuple(transform.name for transform in transforms) == ("identity",)
    assert isinstance(builder, SelfContainedWDSBuilder)
    source_path, output, spec = calls[1]
    expected_output = (
        override
        if explicit_output
        else self_contained_dataset.root.with_name("synthetic_identity")
    )
    assert source_path == self_contained_dataset.root
    assert output == expected_output
    assert spec.dataset_id == "synthetic_identity"
    assert spec.inputs[0].to_dict() == {
        "type": "wds",
        "dataset_id": "synthetic",
        "revision": self_contained_dataset.revision,
    }


def test_cli_requires_output_for_selected_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require an explicit output when transforming the default HF source."""

    class IdentityTransform:
        """Minimal pure transform used to exercise CLI composition."""

        name = "identity"

        async def apply(
            self,
            records: tuple[ProcessedRecord, ...],
        ) -> tuple[ProcessedRecord, ...]:
            """Return canonical records unchanged."""

            return records

        def build_config(self) -> Mapping[str, object]:
            """Return deterministic transform identity."""

            return {"name": self.name}

    monkeypatch.setattr(
        human_edit,
        "resolve_transform",
        lambda name, config: IdentityTransform(),
    )

    with pytest.raises(SystemExit):
        data_cli.main(
            [
                "--recipe",
                "human_edit",
                "--transform",
                "identity",
            ]
        )


def test_cli_requires_output_for_force_rebuild() -> None:
    """Reject a destructive rebuild option without a publication build."""

    with pytest.raises(SystemExit):
        data_cli.main(
            [
                "--recipe",
                "human_edit",
                "--force-build-from-scratch",
            ]
        )


def test_cli_requires_output_for_forced_resume() -> None:
    """Reject forced recovery without a publication target."""

    with pytest.raises(SystemExit):
        data_cli.main(
            [
                "--recipe",
                "human_edit",
                "--force-resume",
            ]
        )


def test_cli_rejects_force_resume_with_force_rebuild() -> None:
    """Keep destructive rebuilding mutually exclusive with checkpoint reuse."""

    with pytest.raises(SystemExit):
        data_cli.main(
            [
                "--recipe",
                "human_edit",
                "--output",
                "/tmp/output",
                "--force-resume",
                "--force-build-from-scratch",
            ]
        )


def test_cli_rejects_unknown_recipe_transform() -> None:
    """Report recipe-specific transform lookup errors through argparse."""

    with pytest.raises(SystemExit):
        data_cli.main(
            [
                "--recipe",
                "human_edit",
                "--transform",
                "missing",
                "--output",
                "/tmp/output",
            ]
        )
