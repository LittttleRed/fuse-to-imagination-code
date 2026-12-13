"""MathCanvas-Instruct recipe registry contracts."""

import pytest

from data.recipe import math_canvas_instruct
from data.recipe.contract import Recipe
from data.recipe.math_canvas_instruct.reader import (
    MathCanvasInstructHFSnapshotReader,
)
from data.recipe.registry import recipe_names, resolve_recipe


def test_math_canvas_recipe_binds_reader_without_base_transform() -> None:
    """Resolve the canonical source reader separately from transforms."""

    recipe: Recipe = math_canvas_instruct
    source = recipe.create_source()
    reader = recipe.create_reader(source, batch_size=16)

    assert "math_canvas_instruct" in recipe_names()
    assert resolve_recipe("math_canvas_instruct") is math_canvas_instruct
    assert isinstance(reader, MathCanvasInstructHFSnapshotReader)
    assert reader.source is source
    assert reader.batch_size == 16
    assert math_canvas_instruct.transform_names() == ()
    with pytest.raises(
        ValueError,
        match="unknown MathCanvas-Instruct transform",
    ):
        recipe.resolve_transform("process", {})
