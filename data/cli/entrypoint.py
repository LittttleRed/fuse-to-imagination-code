"""Compose recipe components and execute the data pipeline command line."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from data.cli.args import create_parser, resolve_transforms
from data.cli.progress import PipelineProgressReporter
from data.cli.resume import resolve_forced_resume_spec
from data.pipeline import DatasetPipeline, Transform
from data.pipeline.artifact_retention import (
    ArtifactRetentionConfig,
    ArtifactRetentionController,
    create_artifact_retention_controller,
)
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.error import SourceValidationError
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source
from data.pipeline.source.wds import WDSSource
from data.recipe import create_source_reader
from data.recipe.contract import Recipe
from data.recipe.registry import resolve_recipe
from data.utils.git import git_revision
from data.utils.json import canonical_json_text
from data.utils.provider_telemetry import runtime_event_console


def _derived_dataset_id(
    recipe: Recipe,
    source: Source,
    transforms: Sequence[Transform],
) -> str:
    """Derive one logical output identity from its source and transform names."""

    if isinstance(source, WDSSource):
        base = source.dataset_id
    else:
        base = recipe.dataset_id
    suffix = "_".join(transform.name for transform in transforms)
    return f"{base}_{suffix}" if suffix else base


def _select_output(
    explicit_output: Path | None,
    *,
    source_path: Path | None,
    source: Source,
    transforms: Sequence[Transform],
    dataset_id: str,
    parser: argparse.ArgumentParser,
) -> Path | None:
    """Select an explicit final root or a derived WDS-source sibling."""

    output = explicit_output
    if output is None and transforms:
        if source_path is None or not isinstance(source, WDSSource):
            parser.error(
                "--output is required when transforming the default or an HF source"
            )
        output = source_path.expanduser().absolute().with_name(dataset_id)
    if output is None:
        return None

    absolute = output.expanduser().absolute()
    if not absolute.name:
        parser.error("--output must name one final dataset directory")
    return absolute


def _print_result(
    recipe_name: str,
    result: Path | PublishedDataset,
    *,
    strict: bool,
) -> None:
    """Print one canonical source or publication result object."""

    if isinstance(result, Path):
        value: dict[str, object] = {
            "recipe": recipe_name,
            "source": str(result),
            "strict": strict,
        }
    else:
        value = {
            "dataset_id": result.dataset_id,
            "revision": result.revision,
            "root": str(result.root),
        }
    print(canonical_json_text(value))


def _print_retention_configuration(
    config: ArtifactRetentionConfig,
    controller: ArtifactRetentionController | None,
) -> None:
    """Emit runtime-only retention policy without changing result JSON."""

    print(
        canonical_json_text(
            {
                "event": "artifact_retention_configuration",
                "configuration": config.to_dict(),
                "terminal_cleanup_enabled": controller is not None,
            }
        ),
        file=sys.stderr,
    )


def _checkpoint_callback(
    progress: PipelineProgressReporter,
    retention: ArtifactRetentionController | None,
) -> Callable[[ProcessedRecord], None]:
    """Compose progress accounting with optional terminal artifact cleanup."""

    def record_checkpointed(record: ProcessedRecord) -> None:
        """Report the durable record before releasing transient artifacts."""

        progress.record_checkpointed(record)
        if retention is not None:
            retention.record_checkpointed(record)

    return record_checkpointed


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve the requested recipe source and optionally run its pipeline."""

    parser = create_parser()
    arguments = parser.parse_args(argv)
    if arguments.force_resume and arguments.force_build_from_scratch:
        parser.error(
            "--force-resume and --force-build-from-scratch are mutually exclusive"
        )
    recipe = resolve_recipe(arguments.recipe)
    retention_config = ArtifactRetentionConfig(mode=arguments.artifact_retention)
    transform_declarations = tuple(arguments.transforms or ())
    transforms = resolve_transforms(recipe, transform_declarations, parser)

    try:
        source, reader = create_source_reader(
            recipe,
            arguments.source,
            batch_size=arguments.batch_size,
        )
    except (SourceValidationError, TypeError, ValueError) as error:
        parser.error(str(error))
    dataset_id = _derived_dataset_id(recipe, source, transforms)
    output = _select_output(
        arguments.output,
        source_path=arguments.source,
        source=source,
        transforms=transforms,
        dataset_id=dataset_id,
        parser=parser,
    )

    spec = None
    builder = None
    retention_controller = None
    progress_reporter = None
    if output is None:
        if arguments.force_build_from_scratch:
            parser.error("--force-build-from-scratch requires --output")
        if arguments.force_resume:
            parser.error("--force-resume requires --output")
        if retention_config.mode != "full":
            parser.error("non-full artifact retention requires --output")
    else:
        code_revision = git_revision(Path(__file__).resolve().parents[2])
        forced_resume_event = None
        try:
            spec = recipe.build_spec(
                source,
                transforms,
                dataset_id=dataset_id,
                code_revision=code_revision,
                target_bytes=arguments.target_bytes,
            )
            if arguments.force_resume:
                spec, forced_resume_event = resolve_forced_resume_spec(
                    spec,
                    output,
                    storage="self_contained",
                )
            retention_controller = create_artifact_retention_controller(
                config=retention_config,
                transforms=transforms,
                output=output,
                code_revision=spec.code_revision,
                source=arguments.source,
            )
        except (TypeError, ValueError) as error:
            parser.error(str(error))
        progress_reporter = PipelineProgressReporter(
            recipe=arguments.recipe,
            dataset_id=dataset_id,
            output=output,
            batch_size=arguments.batch_size,
            max_in_flight=arguments.max_in_flight,
            transforms=tuple(transform.name for transform in transforms),
        )
        builder = SelfContainedWDSBuilder(
            record_checkpointed=_checkpoint_callback(
                progress_reporter,
                retention_controller,
            )
        )
        if forced_resume_event is not None:
            print(canonical_json_text(forced_resume_event), file=sys.stderr)

    _print_retention_configuration(retention_config, retention_controller)

    pipeline = DatasetPipeline(
        reader,
        transforms=transforms,
        builder=builder,
        max_in_flight=arguments.max_in_flight,
    )
    with runtime_event_console():
        if progress_reporter is not None:
            progress_reporter.start()
        try:
            result = pipeline.run(
                source=arguments.source,
                strict=arguments.strict,
                output=output,
                spec=spec,
                force_build_from_scratch=arguments.force_build_from_scratch,
                force_resume=arguments.force_resume,
            )
            if retention_controller is not None:
                if not isinstance(result, PublishedDataset):
                    raise TypeError(
                        "terminal artifact retention requires a publication"
                    )
                receipt = retention_controller.finalize(result)
                print(
                    canonical_json_text(
                        {
                            "event": "artifact_retention_completed",
                            "receipt": str(receipt),
                        }
                    ),
                    file=sys.stderr,
                )
        except BaseException as error:
            if progress_reporter is not None:
                progress_reporter.fail(error)
            raise
        if progress_reporter is not None:
            progress_reporter.complete()
    _print_result(arguments.recipe, result, strict=arguments.strict)
    return 0
