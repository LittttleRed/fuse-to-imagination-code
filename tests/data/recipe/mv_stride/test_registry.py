"""MV-STRIDE recipe registry and transform delegation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.recipe import create_source_reader, mv_stride, spatial_interleave_reasoning
from data.recipe.mv_stride.reader import MVStrideReader
from data.recipe.mv_stride.source import MVStrideSource
from data.recipe.registry import recipe_names


def test_recipe_is_registered_and_binds_prepared_source(
    mv_stride_source_root: Path,
) -> None:
    """Expose MV-STRIDE and bind its selected-row reader."""

    source, reader = create_source_reader(
        mv_stride,
        mv_stride_source_root,
        batch_size=8,
    )

    assert "mv_stride" in recipe_names()
    assert isinstance(source, MVStrideSource)
    assert isinstance(reader, MVStrideReader)
    assert reader.batch_size == 8


def test_recipe_reuses_complete_spatial_transform_chain() -> None:
    """Keep generation algorithms shared with the canonical spatial recipe."""

    assert mv_stride.transform_names() == spatial_interleave_reasoning.transform_names()
    with pytest.raises(ValueError, match="unknown MV-STRIDE transform"):
        mv_stride.resolve_transform("filter_mv_stride", {})
