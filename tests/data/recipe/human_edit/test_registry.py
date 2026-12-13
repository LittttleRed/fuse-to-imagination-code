"""HumanEdit recipe registry contracts."""

import pytest

from data.recipe import human_edit
from data.recipe.contract import Recipe
from data.recipe.human_edit.reader import HumanEditHFSnapshotReader


def test_human_edit_recipe_binds_source_reader_without_base_transform() -> None:
    """Bind canonical source reading separately from optional transforms."""

    recipe: Recipe = human_edit
    source = recipe.create_source()
    reader = recipe.create_reader(source, batch_size=16)

    assert isinstance(reader, HumanEditHFSnapshotReader)
    assert reader.source is source
    assert reader.batch_size == 16
    assert human_edit.transform_names() == ()
    with pytest.raises(ValueError, match="unknown HumanEdit transform"):
        recipe.resolve_transform("process", {})
