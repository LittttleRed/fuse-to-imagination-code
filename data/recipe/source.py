"""Shared source and canonical reader binding for recipe invocations."""

from __future__ import annotations

from pathlib import Path

from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.pipeline.source.wds import WDSSource, WDSReader
from data.recipe.contract import Recipe


def create_source_reader(
    recipe: Recipe,
    source_path: Path | None,
    *,
    batch_size: int,
) -> tuple[Source, SourceReader[ProcessedRecord]]:
    """Bind a Project WDS override or the recipe's default source and reader."""

    if source_path is not None:
        dataset_path = source_path.expanduser() / "dataset.json"
        if dataset_path.exists() or dataset_path.is_symlink():
            source = WDSSource.from_root(source_path)
            return source, WDSReader(source, batch_size=batch_size)

        create_source_from_path = getattr(recipe, "create_source_from_path", None)
        if create_source_from_path is not None:
            if not callable(create_source_from_path):
                raise TypeError("recipe.create_source_from_path must be callable")
            source = create_source_from_path(source_path)
            return source, recipe.create_reader(source, batch_size=batch_size)

    source = recipe.create_source()
    return source, recipe.create_reader(source, batch_size=batch_size)
