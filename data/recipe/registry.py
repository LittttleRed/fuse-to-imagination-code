"""Explicit lookup of dataset recipe modules exposed by the data CLI."""

from __future__ import annotations

from typing import Final

from data.recipe import (
    ca_vqa,
    human_edit,
    math_canvas_instruct,
    mindcube,
    mv_stride,
    spar_7m_rgbd,
    spatialladder,
    spatial_interleave_reasoning,
)
from data.recipe.contract import Recipe


_RECIPES: Final[dict[str, Recipe]] = {
    "ca_vqa": ca_vqa,
    "human_edit": human_edit,
    "math_canvas_instruct": math_canvas_instruct,
    "mindcube": mindcube,
    "mv_stride": mv_stride,
    "spar_7m_rgbd": spar_7m_rgbd,
    "spatialladder": spatialladder,
    "spatial_interleave_reasoning": spatial_interleave_reasoning,
}


def recipe_names() -> tuple[str, ...]:
    """Return registered dataset recipe names in canonical order."""

    return tuple(sorted(_RECIPES))


def resolve_recipe(name: str) -> Recipe:
    """Resolve one registered dataset recipe module."""

    recipe = _RECIPES.get(name)
    if recipe is None:
        raise ValueError(f"unknown data recipe: {name}")
    return recipe
