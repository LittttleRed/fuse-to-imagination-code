"""Tests for SPAR recipe registration and transform delegation."""

from __future__ import annotations

from pathlib import Path

from data.recipe import spar_7m_rgbd, spatial_interleave_reasoning
from data.recipe.registry import recipe_names
from data.recipe.spar_7m_rgbd.reader import SPARReader


def test_recipe_is_registered_and_reuses_spatial_transforms(
    spar_source_root: Path,
) -> None:
    """Expose SPAR through the standard source-reader-transform composition."""

    source = spar_7m_rgbd.create_source_from_path(spar_source_root)
    reader = spar_7m_rgbd.create_reader(source, batch_size=3)

    assert "spar_7m_rgbd" in recipe_names()
    assert isinstance(reader, SPARReader)
    assert spar_7m_rgbd.transform_names() == (
        spatial_interleave_reasoning.transform_names()
    )

