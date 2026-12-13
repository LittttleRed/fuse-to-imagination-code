"""Shared recipe source and canonical reader binding contracts."""

from data.pipeline.builder import PublishedDataset
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.pipeline.source.wds import WDSSource, WDSReader
from data.recipe import create_source_reader, human_edit
from data.recipe.human_edit.reader import HumanEditHFSnapshotReader


def test_create_source_reader_uses_recipe_default() -> None:
    """Bind the recipe-specific reader when no Project WDS override is present."""

    source, reader = create_source_reader(human_edit, None, batch_size=3)

    assert isinstance(source, HfSnapshotSource)
    assert isinstance(reader, HumanEditHFSnapshotReader)
    assert reader.source is source
    assert reader.batch_size == 3


def test_create_source_reader_uses_explicit_wds(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Use the generic canonical reader for an explicit Project WDS root."""

    source, reader = create_source_reader(
        human_edit,
        self_contained_dataset.root,
        batch_size=2,
    )

    assert isinstance(source, WDSSource)
    assert isinstance(reader, WDSReader)
    assert reader.source is source
    assert reader.batch_size == 2
