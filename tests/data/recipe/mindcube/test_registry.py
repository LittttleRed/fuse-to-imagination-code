"""MindCube recipe registry and transform delegation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.recipe import create_source_reader, mindcube, spatial_interleave_reasoning
from data.recipe.mindcube.reader import MindCubeReader
from data.recipe.mindcube.source import MindCubeSource
from data.recipe.registry import recipe_names


def test_recipe_is_registered_and_binds_prepared_source(
    mindcube_source_root: Path,
) -> None:
    """Expose MindCube and bind its dedicated selected-row reader."""

    source, reader = create_source_reader(
        mindcube,
        mindcube_source_root,
        batch_size=4,
    )

    assert "mindcube" in recipe_names()
    assert isinstance(source, MindCubeSource)
    assert isinstance(reader, MindCubeReader)
    assert reader.batch_size == 4


def test_recipe_reuses_complete_spatial_transform_chain() -> None:
    """Keep algorithms shared while source mapping remains recipe-owned."""

    assert mindcube.transform_names() == spatial_interleave_reasoning.transform_names()
    with pytest.raises(ValueError, match="unknown MindCube transform"):
        mindcube.resolve_transform("exclude_mindcube_rotation", {})
