"""Tests for deterministic simple-record routing in Combine-BEV."""

from __future__ import annotations

import pytest

from data.combine_bev.engine.routing import (
    direct_annotation_image_ids,
    direct_annotation_routing_config,
)


@pytest.mark.parametrize(
    "image_ids",
    (("1", "2"), ("1", "2", "3")),
)
def test_two_and_three_images_always_use_direct_annotation(
    image_ids: tuple[str, ...],
) -> None:
    """Simple records bypass planner and select every source image."""

    assert direct_annotation_image_ids(image_ids) == image_ids


def test_four_images_keep_planner_route() -> None:
    """The direct policy is intentionally limited to two or three sources."""

    assert direct_annotation_image_ids(("1", "2", "3", "4")) == ()


def test_duplicate_source_ids_are_rejected() -> None:
    """Reject malformed source catalogs before choosing a direct route."""

    with pytest.raises(ValueError, match="source_image_ids must be unique"):
        direct_annotation_image_ids(("1", "1"))


def test_routing_config_disables_three_image_overlap_branching() -> None:
    """Record that every three-image sample uses one all-source fusion."""

    assert direct_annotation_routing_config() == {
        "two_image": "single_stage_all_sources",
        "three_image": "single_stage_all_sources",
        "three_image_overlap_routing": "disabled",
    }
